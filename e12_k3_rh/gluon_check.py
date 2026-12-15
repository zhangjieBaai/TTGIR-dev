"""Standalone Gluon frontend control for the 128-column, 8-warp K3 subgraph."""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mma_v2,
    warpgroup_mma,
)

from source import SM90, compile_source

OUT = Path(__file__).resolve().parent / "gluon"
OUT.mkdir(exist_ok=True)


@gluon.jit
def products_gluon(vn, ds, h, dh, state, dw, rh):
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
    vv = gl.allocate_shared_memory(gl.bfloat16, [64, 128], sm, gl.load(vn + p))
    gg = gl.allocate_shared_memory(gl.bfloat16, [128, 128], sm, gl.load(dh + q))
    fence_async_shared()
    s = warpgroup_mma(vv, gg.permute([1, 0]), zero)
    a = gl.arange(0, 64, layout=gl.SliceLayout(1, sop))
    b = gl.arange(0, 128, layout=gl.SliceLayout(0, sop))
    gl.store(
        state + head * 8192 + a[:, None] * 128 + b[None, :], gl.convert_layout(s, sop)
    )

    hh = gl.allocate_shared_memory(gl.bfloat16, [128, 128], sm, gl.load(h + q))
    dx = gl.allocate_shared_memory(gl.bfloat16, [64, 128], sm, gl.load(ds + p))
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
        products_gluon,
        signature={
            k: "*fp32" if k in ("state", "rh") else "*bf16"
            for k in products_gluon.arg_names
        },
        attrs={(i,): [["tt.divisibility", 16]] for i in range(7)},
    )
    return triton.compile(src, target=SM90, options=dict(num_warps=8, num_stages=1))


def offline():
    k = compile_gluon()
    for ext in ("ttgir", "ptx"):
        (OUT / ("products." + ext)).write_text(k.asm[ext])
    path = OUT / "products.cubin"
    path.write_bytes(k.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    (OUT / "products.sass").write_text(sass)
    ir = k.asm["ttgir"]
    expected = {
        "ttg.memdesc_subslice": 8,
        "ttg.local_alloc": 4,
        "ttng.warp_group_dot": 2,
        "tt.dot ": 4,
        "tt.load ": 4,
        "arith.truncf": 1,
    }
    counts = {op: ir.count(op) for op in expected}
    assert counts == expected, counts
    for row in (0, 32, 64, 96):
        for parent in ("hh", "gg"):
            assert (
                len(re.findall(rf"ttg.memdesc_subslice %{parent}_\d+\[{row}, 0\]", ir))
                == 1
            )
    record = dict(
        triton=triton.__version__,
        shared=k.metadata.shared,
        counts=counts,
        ops={
            op: len(re.findall(r"\b" + op + r"\b", sass))
            for op in ["LDG", "STG", "BAR", "LDSM", "HGMMA", "HMMA"]
        },
    )
    print(record, flush=True)
    (OUT / "offline.json").write_text(json.dumps(record, indent=2) + "\n")
    return k


def measure(n, seed, kernels, duration):
    import torch

    import bench

    args, refs, guards = bench.inputs(n, seed + n)
    graphs = {}
    for tag, (kernel, tail) in kernels.items():
        fn = kernel[(n, 1, 1)]
        for out in args[4:]:
            out.fill_(float("nan"))
        fn(*args, *tail)
        for idx, (got, ref, buf) in enumerate(zip(args[4:], refs, guards)):
            assert torch.equal(got, ref), (
                tag,
                n,
                idx,
                (got.float() - ref.float()).abs().max().item(),
            )
            assert (buf[0] == -10000).all() and (buf[-1] == -10000).all()
        graphs[tag] = bench.new_graph(fn, args + tail)
    raw = bench.sample(graphs, seed + n, False, duration)
    med = {tag: statistics.median(r[tag] for r in raw["us"]) for tag in graphs}
    print(n, seed, med, flush=True)
    return dict(
        raw=raw,
        med=med,
        reference="bench.inputs, CPU FP64 on scaled integers, torch.equal + guards",
        checked=list(graphs),
    )


def run(k, seeds, duration):
    import torch

    import bench

    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.cuda.set_per_process_memory_fraction(0.009)
    torch.cuda.set_stream(torch.cuda.Stream())
    paths = OUT.parent / "artifacts"
    base = compile_source(128, 8, False)
    assert (
        base.asm["ttgir"]
        == (paths / "k3_128_8_0.ttgir").read_text()
        == (paths / "replay_128_8_0.ttgir").read_text()
    )
    kernels = {"parent": (base, (128, False, False))}
    for tag in ("replay", "both"):
        kernels[tag] = (
            triton.compile(
                str(paths / (tag + "_128_8_0.ttgir")),
                target=SM90,
                options=dict(num_warps=8, num_stages=1),
            ),
            (),
        )
    kernels["gluon"] = (k, ())
    for kernel, _ in kernels.values():
        kernel[(512, 1, 1)]
    # Redirect bench.meta's output so that the reference artifacts stay intact.
    bench.ART = OUT
    meta = {
        tag: bench.meta(tag if tag != "gluon" else "products", kernel)
        for tag, (kernel, _) in kernels.items()
    }
    assert meta["parent"] == meta["replay"]
    print(meta, flush=True)
    for seed in seeds:
        record = dict(
            seed=seed,
            target_ms=duration,
            version=triton.__version__,
            device=bench.snapshot(),
            meta=meta,
            points={},
        )
        for n in (512, 1536):
            record["points"][n] = measure(n, seed, kernels, duration)
        record.update(
            peak=torch.cuda.max_memory_reserved(), device_end=bench.snapshot()
        )
        (OUT / f"run_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", nargs="+", type=int, metavar="SEED")
    ap.add_argument("--duration", type=float, default=2.5)
    args = ap.parse_args()
    if args.measure:
        assert os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit()
    k = offline()
    if args.measure:
        run(k, args.measure, args.duration)
