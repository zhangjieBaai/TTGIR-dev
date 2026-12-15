"""Standalone Gluon frontend control for the 128-column, 8-warp K3 subgraph."""

import json
import re
import sys
from pathlib import Path

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mma_v2,
    warpgroup_mma,
)

import bench
from async_check import build_async
from gluon_check import measure
from source import SM90

OUT = Path(__file__).resolve().parent / "gluon_async"
OUT.mkdir(exist_ok=True)


@gluon.jit
def pipelined_gluon(vn, ds, h, dh, state, dw, rh):
    inp: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    sop: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [8, 1], [1, 0])
    rop: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [8, 1], [1, 0])
    sm: gl.constexpr = gl.NVMMASharedLayout(128, 16)
    wide: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 2], [16, 64, 16])
    small: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [8, 1], [16, 8])
    lhs: gl.constexpr = gl.DotOperandLayout(0, small, 2)
    rhs: gl.constexpr = gl.DotOperandLayout(1, small, 2)

    head = gl.program_id(0)
    k = gl.arange(0, 128, layout=gl.SliceLayout(0, inp))
    i = gl.arange(0, 64, layout=gl.SliceLayout(1, inp))
    j = gl.arange(0, 128, layout=gl.SliceLayout(1, inp))
    p = head * 8192 + i[:, None] * 128 + k[None, :]
    q = head * 16384 + j[:, None] * 128 + k[None, :]
    zero = gl.full((64, 128), 0.0, gl.float32, layout=wide)
    vv = gl.allocate_shared_memory(gl.bfloat16, [64, 128], sm)
    gg = gl.allocate_shared_memory(gl.bfloat16, [128, 128], sm)
    hh = gl.allocate_shared_memory(gl.bfloat16, [128, 128], sm)
    dx = gl.allocate_shared_memory(gl.bfloat16, [64, 128], sm)
    async_copy.async_copy_global_to_shared(vv, vn + p)
    async_copy.commit_group()
    async_copy.async_copy_global_to_shared(gg, dh + q)
    async_copy.commit_group()
    async_copy.async_copy_global_to_shared(hh, h + q)
    async_copy.commit_group()
    async_copy.async_copy_global_to_shared(dx, ds + p)
    async_copy.commit_group()
    async_copy.wait_group(2)
    gl.thread_barrier()
    fence_async_shared()
    s = warpgroup_mma(vv, gg.permute([1, 0]), zero)
    a = gl.arange(0, 64, layout=gl.SliceLayout(1, sop))
    b = gl.arange(0, 128, layout=gl.SliceLayout(0, sop))
    gl.store(
        state + head * 8192 + a[:, None] * 128 + b[None, :], gl.convert_layout(s, sop)
    )

    async_copy.wait_group(0)
    gl.thread_barrier()
    fence_async_shared()
    w = warpgroup_mma(dx, hh.permute([1, 0]), zero)
    gl.store(dw + p, gl.convert_layout(w.to(gl.bfloat16), inp))

    r = gl.arange(0, 32, layout=gl.SliceLayout(1, rop))
    c = gl.arange(0, 32, layout=gl.SliceLayout(0, rop))
    for t in gl.static_range(4):
        x = hh.slice(t * 32, 32).load(lhs)
        y = gg.slice(t * 32, 32).permute([1, 0]).load(rhs)
        z = mma_v2(x, y, gl.full((32, 32), 0.0, gl.float32, layout=small))
        gl.store(
            rh + head * 4096 + t * 1024 + r[:, None] * 32 + c[None, :],
            gl.convert_layout(z, rop),
        )


def compile_gluon():
    src = GluonASTSource(
        pipelined_gluon,
        signature={
            k: "*fp32" if k in ("state", "rh") else "*bf16"
            for k in pipelined_gluon.arg_names
        },
        attrs={(i,): [["tt.divisibility", 16]] for i in range(7)},
    )
    return triton.compile(src, target=SM90, options=dict(num_warps=8, num_stages=1))


def dense(kernels):
    report = {}
    for seed in (90, 91):
        torch.manual_seed(seed)
        n = 24
        xs = [torch.randn((n, r, 128)).bfloat16().cuda() for r in (64, 64, 128, 128)]
        xs[2][1].zero_()
        xs[3][0].zero_()
        outs = [
            torch.empty_like(xs[0], dtype=torch.float32),
            torch.empty_like(xs[1]),
            torch.empty((n, 4, 32, 32), device="cuda", dtype=torch.float32),
        ]
        exact = {}
        for tag, (kernel, tail) in kernels.items():
            for y in outs:
                y.fill_(float("nan"))
            kernel[(n, 1, 1)](*xs, *outs, *tail)
            if tag == "k3":
                ref = [y.clone() for y in outs]
            exact[tag] = [
                torch.equal(y.view(torch.uint8), z.view(torch.uint8))
                for y, z in zip(outs, ref)
            ]
            assert all(exact[tag]), (tag, seed, exact)
        report[seed] = exact
    return report


def run(seeds):
    g = compile_gluon()
    ir, ptx = g.asm["ttgir"], g.asm["ptx"]
    assert ir.count("ttg.memdesc_subslice") == 8
    assert ir.count("ttg.async_copy_global_to_local") == 4
    assert re.findall(r"cp.async.wait_group\s+(\d+)", ptx) == ["2", "0"]
    (OUT / "gluon.ttgir").write_text(ir)
    print("verified Gluon async groups, waits and views", g.metadata.shared, flush=True)
    if not seeds:
        return
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    ks = {name.split("_")[0]: (k, tail) for name, (k, _, tail) in build_async().items()}
    ks["gluon"] = (g, ())
    tests = dense(ks)
    bench.ART = OUT
    meta = {name: bench.meta(name, k) for name, (k, _) in ks.items()}
    assert meta["k3"] == meta["replay"]
    for seed in seeds:
        data = dict(
            seed=seed,
            version=triton.__version__,
            device=bench.snapshot(),
            meta=meta,
            dense=tests,
        )
        data["points"] = {n: measure(n, seed, ks, 16) for n in (512, 1536)}
        data["device_end"] = bench.snapshot()
        (OUT / f"run_{seed}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run([int(s) for s in sys.argv[1:]])
