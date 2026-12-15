"""Specialized FP16 GEMM with a FP32 output. All dimensions exact multiples."""

import re
from pathlib import Path

import triton
import triton.language as tl
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parent


@triton.jit
def gemm(
    a,
    b,
    c,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for p in range(K // BK):
        x = tl.load(a + i[:, None] * K + (p * BK + k)[None, :])
        y = tl.load(b + (p * BK + k)[:, None] * N + j[None, :])
        acc = tl.dot(x, y, acc)
    tl.store(c + i[:, None] * N + j[None, :], acc)


def source(shape, config):
    bm, bn, bk, warps, stages = config
    m, n, k = shape
    assert m % bm == 0 and n % bn == 0 and k % bk == 0
    const = dict(M=m, N=n, K=k, BM=bm, BN=bn, BK=bk)
    sig = dict(a="*fp16", b="*fp16", c="*fp32")
    sig.update({key: "constexpr" for key in const})
    src = ASTSource(
        gemm,
        signature=sig,
        constexprs=const,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    return triton.compile(src, options=dict(num_warps=warps, num_stages=stages))


def direct(ir):
    lines = ir.splitlines(True)
    conv = [
        item
        for item in lines
        if "ttg.convert_layout" in item
        and "xf32, #mma>" in item
        and "xf32, #blocked" in item
    ]
    assert len(conv) == 1
    line = conv[0]
    dest, _, _, src = line.split()[:4]
    layout = re.search(r"xf32, (#blocked\d*)>", line)[1]
    assert not any(
        layout + ">" in item and ("tt.load " in item or "async_copy" in item)
        for item in lines
    )
    ir = ir.replace(line, "").replace(", " + dest + " :", ", " + src + " :")
    ir = ir.replace(layout + ">", "#mma>").replace(layout + "}", "#mma}")
    return ir
