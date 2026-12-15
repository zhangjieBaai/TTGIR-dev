"""Reproduce the two-K-tile direct MMA epilogue using public Gluon primitives."""

import json
import random
import sys

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from run import ROOT, capture, describe, sample, snapshot, timed


@gluon.jit
def mm(a, b, c):
    la: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [2, 1], [1, 0])
    lb: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [2, 1], [1, 0])
    sa: gl.constexpr = gl.SwizzledSharedLayout(8, 2, 4, [1, 0])
    sb: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
    mma: gl.constexpr = gl.NVMMADistributedLayout([2, 0], [1, 2], [16, 8])
    da: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    db: gl.constexpr = gl.DotOperandLayout(1, mma, 2)
    i = gl.program_id(0) * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, la))
    j = gl.program_id(1) * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, lb))
    u = gl.arange(0, 32, layout=gl.SliceLayout(0, la))
    v = gl.arange(0, 32, layout=gl.SliceLayout(1, lb))
    aa = gl.allocate_shared_memory(gl.float16, [2, 64, 32], sa)
    bb = gl.allocate_shared_memory(gl.float16, [2, 32, 64], sb)
    for p in gl.static_range(2):
        async_copy.async_copy_global_to_shared(
            aa.index(p), a + i[:, None] * 64 + (p * 32 + u)[None, :]
        )
        async_copy.commit_group()
        async_copy.async_copy_global_to_shared(
            bb.index(p), b + (p * 32 + v)[:, None] * 1024 + j[None, :]
        )
        async_copy.commit_group()
    async_copy.wait_group(0)
    z = gl.full((64, 64), 0.0, gl.float32, layout=mma)
    for p in gl.static_range(2):
        x = aa.index(p).load(da)
        y = bb.index(p).load(db)
        z = mma_v2(x, y, z)
    r = gl.program_id(0) * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, mma))
    s = gl.program_id(1) * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, mma))
    gl.store(c + r[:, None] * 1024 + s[None, :], z)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    folder = ROOT / "m1024k64"
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    src = GluonASTSource(
        mm,
        signature=dict(a="*fp16", b="*fp16", c="*fp32"),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    opts = dict(num_stages=3, num_warps=2)
    g = triton.compile(src, options=opts)
    (folder / "gluon.ttgir").write_text(g.asm["ttgir"])
    direct = triton.compile(str(folder / "direct_64_64_32_2_3.ttgir"), options=opts)
    torch.manual_seed(seed)
    a, b = torch.randn((1024, 64)).half(), torch.randn((64, 1024)).half()
    ref = a.double() @ b.double()
    args = (
        a.cuda(),
        b.cuda(),
        torch.empty_like(ref, dtype=torch.float32, device="cuda"),
    )
    graphs = {}
    g[(16, 16, 1)]
    record = dict(
        seed=seed, device=snapshot(), meta=describe("m1024k64/gluon", g), errors={}
    )
    for name, k in [("gluon", g), ("direct", direct), ("repeat", direct)]:
        args[-1].fill_(float("nan"))
        launch = k[(16, 16, 1)]
        launch(*args)
        got = args[-1].cpu().double()
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
        record["errors"][name] = (got - ref).abs().max().item()
        graphs[name] = capture(launch, args)
        timed(graphs[name], 500)
    record["raw"] = sample(graphs, list(graphs), 15, 30, random.Random(seed))
    print(record["meta"], record["raw"]["us"][0])
    (folder / f"gluon_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
