"""Fixed-length forward inputs and explicit launch grids for the public JIT functions."""

import hashlib
import importlib
import itertools
import json
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "plan.json").read_text())
SOURCES = json.loads((ROOT / "sources.json").read_text())
BF = torch.bfloat16
FP = torch.float32


def kernel(op):
    record = SOURCES[op]
    path = ROOT / "generated" / f"{op}.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["jit_sha256"]
    return getattr(importlib.import_module("generated." + op), record["kernel"])


def configs(op, shape):
    if op in ("state", "scan"):
        return SOURCES[op]["configs"]
    if op == "delta":
        return list(itertools.product([16, 32, 64], [2, 4, 8], [2, 3, 4]))
    if op == "rope":
        return [
            (h, t, w, 3)
            for h, t in (
                (1, 8),
                (2, 4),
                (2, 8),
                (4, 4),
                (4, 8),
                (2, 16),
                (4, 16),
                (8, 4),
            )
            for w in (1, 2, 4, 8)
        ]
    if op in ("rms", "swiglu", "ln", "ln1"):
        return [(w, 3) for w in (1, 2, 4, 8, 16, 32)]
    from extra import more_configs

    return more_configs(op, shape, SOURCES[op])


class Case:
    def rand(self, *shape, scale=0.2):
        return torch.randn(*shape, device=self.device).mul_(scale).to(BF)

    def __init__(self, op, shape, seed, device="cuda"):
        self.device = device
        if seed is not None:
            torch.manual_seed(seed)
        self.op = op
        self.shape = shape
        self.outputs = []
        self.guards = []
        self.jit = kernel(op)
        if hasattr(self, op):
            getattr(self, op)()
        else:
            from extra import setup

            setup(self, self.rand)

    def output(self, *shape, dtype=BF):
        import math

        raw = torch.full(
            (math.prod(shape) + 512,), -83.0, device=self.device, dtype=dtype
        )
        self.guards.extend([raw[:256], raw[-256:]])
        y = raw[256:-256].view(*shape)
        self.outputs.append(y)
        return y

    def delta(self):
        b, t, h, k, v = self.shape
        n = triton.cdiv(t, 64)
        keys = self.rand(b, t, h, k, scale=0.06)
        values = self.rand(b, t, h, v)
        w = self.rand(b, t, h, k, scale=0.04)
        new = self.output(b, t, h, v)
        g = (
            -torch.rand(b, n, 64, h, device=self.device)
            .mul_(0.05)
            .cumsum(2)
            .view(b, n * 64, h)[:, :t]
            .contiguous()
        )
        states = self.output(b, n, h, k, v)

        def build(bv):
            return (b * h * triton.cdiv(v, bv), 1, 1), (
                keys,
                values,
                w,
                new,
                g,
                None,
                states,
                None,
                None,
                None,
                None,
                t,
                h,
                h,
                k,
                v,
                64,
                bv,
                True,
                False,
                False,
                False,
                True,
                False,
                False,
            )

        self.build = build

    def mamba(self, scan):
        b, t, h, groups, d, n, c = self.shape
        assert h % groups == 0
        chunks = triton.cdiv(t, c)
        x = self.rand(b, t, h, d)
        bc = self.rand(b, t, groups, n)
        dt = torch.rand(b, h, chunks, c, device=self.device).mul_(0.08)
        da = -dt.cumsum(-1)

        def strides(x):
            return x.stride(0), x.stride(2), x.stride(1), x.stride(3)

        if scan:
            cb = self.rand(b, chunks, groups, c, c)
            prev = self.rand(b, chunks, h, d, n)
            out = self.output(b, t, h, d)
            D = torch.rand(h, device=self.device)
            args = (
                cb,
                x,
                None,
                out,
                None,
                dt,
                da,
                None,
                bc,
                prev,
                D,
                c,
                d,
                n,
                b,
                t,
                h // groups,
                *cb.stride(),
                *x.stride(),
                0,
                0,
                0,
                0,
                *out.stride(),
                *strides(dt),
                *strides(da),
                0,
                0,
                *bc.stride(),
                *prev.stride(),
                D.stride(0),
                True,
                True,
                False,
                False,
                False,
            )
        else:
            states = self.output(b, chunks, h, d, n, dtype=FP)
            args = (
                x,
                bc,
                states,
                dt,
                da,
                None,
                d,
                n,
                c,
                b,
                t,
                h // groups,
                *x.stride(),
                *bc.stride(),
                *states.stride(),
                *strides(dt),
                *strides(da),
                0,
                0,
                False,
            )

        def build(bm, bn, bk):
            m, l = (c, d) if scan else (d, n)
            grid = (triton.cdiv(m, bm) * triton.cdiv(l, bn), b * chunks, h)
            tail = (max(triton.next_power_of_2(n), 16), True) if scan else ()
            return grid, (*args, bm, bn, bk, *tail)

        self.build = build

    def state(self):
        self.mamba(False)

    def scan(self):
        self.mamba(True)

    def rope(self):
        b, t, h, d = self.shape
        x = self.rand(b, t, h, d)
        phase = torch.rand(t, d // 2, device=self.device) * 6.28
        cos = phase.cos().to(BF)
        sin = phase.sin().to(BF)
        out = self.output(b, t, h, d)

        def build(bh, bm):
            return (triton.cdiv(h, bh), triton.cdiv(t, bm), b), (
                out,
                x,
                cos,
                sin,
                None,
                0,
                t,
                h,
                t,
                *out.stride(),
                *x.stride(),
                d,
                False,
                False,
                True,
                False,
                bh,
                bm,
            )

        self.build = build

    def ln(self):
        rows, n = self.shape
        x = self.rand(rows, n, scale=1.0)
        w = self.rand(n, scale=0.5)
        bias = self.rand(n)
        y = self.output(rows, n)
        mean = self.output(rows, dtype=FP)
        inv = self.output(rows, dtype=FP)
        block = triton.next_power_of_2(n)
        if self.op == "ln":
            args = (x, y, w, bias, mean, inv, n, n, 1.0e-5, block)
        else:
            args = (
                x,
                y,
                w,
                bias,
                *([None] * 10),
                mean,
                inv,
                n,
                n,
                0,
                0,
                0,
                0,
                rows,
                n,
                1.0e-5,
                0.0,
                False,
                False,
                block,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            )
        self.build = lambda: ((rows, 1, 1), args)

    ln1 = ln

    def rms(self):
        m, n = self.shape
        x = self.rand(m, n, scale=1.0)
        w = self.rand(n, scale=0.5)
        y = self.output(m, n)
        inv = self.output(m, dtype=FP)
        self.build = lambda: (
            (m, 1, 1),
            (
                y,
                n,
                x,
                n,
                w,
                1,
                inv,
                1,
                n,
                1.0e-5,
                0.0,
                0,
                True,
                triton.next_power_of_2(n),
            ),
        )

    def swiglu(self):
        m, n = self.shape
        a = self.rand(m, n, scale=1.0)
        b = self.rand(m, n, scale=1.0)
        y = self.output(m, n)
        self.build = lambda: (
            (m, 1, 1),
            (a, b, y, n, 1.0, n, triton.next_power_of_2(n)),
        )

    def compile(self, cfg):
        grid, args = self.build(*cfg[:-2])
        assert len(args) == len(self.jit.arg_names)
        base = self.jit.warmup(*args, grid=grid, num_warps=cfg[-2], num_stages=cfg[-1])
        return base, grid, args

    def validate(self, obj, grid, args, reference=None):
        for y in self.outputs:
            y.fill_(float("nan"))
        obj[grid](*args)
        assert all((g == -83.0).all().item() for g in self.guards), "guard"
        if reference is None:
            assert all(torch.isfinite(y).all().item() for y in self.outputs), (
                "nonfinite"
            )
            return [y.clone() for y in self.outputs]
        for y, ref in zip(self.outputs, reference, strict=True):
            assert torch.equal(y.view(torch.uint8), ref.view(torch.uint8)), (
                (y.float() - ref.float()).abs().max().item()
            )
