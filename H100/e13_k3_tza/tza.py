"""SM90 port of the full-row TZA -> DAK fragment, not K3 dispatch."""

from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parent
TARGET = GPUTarget("cuda", 90, 32)


@triton.jit
def tza(a, zb, tmp, dak, FUSED: tl.constexpr, PAIR: tl.constexpr, TRANS: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0, 64)
    offset = i[:, None] * 64 + i[None, :]
    off = pid * (4096 * PAIR) + offset
    mat = tl.load(a + off)
    z = tl.load(zb + off)
    if TRANS:
        mid = tl.trans(tl.dot(mat, tl.trans(z), allow_tf32=False)).to(tl.bfloat16)
    else:
        mid = tl.dot(z, tl.trans(mat), allow_tf32=False).to(tl.bfloat16)
    if PAIR == 2:
        other = tl.load(a + off + 4096)
        z1 = tl.load(zb + off + 4096)
        if TRANS:
            mid1 = tl.trans(tl.dot(other, tl.trans(z1), allow_tf32=False)).to(
                tl.bfloat16
            )
        else:
            mid1 = tl.dot(z1, tl.trans(other), allow_tf32=False).to(tl.bfloat16)
    if not FUSED:
        tl.store(tmp + off, mid)
        if PAIR == 2:
            tl.store(tmp + off + 4096, mid1)
        tl.debug_barrier()
        mid = tl.load(tmp + off)
        if PAIR == 2:
            mid1 = tl.load(tmp + off + 4096)
    d = tl.dot(tl.trans(mat), mid, allow_tf32=False)
    if PAIR == 2:
        d1 = tl.dot(tl.trans(other), mid1, allow_tf32=False)
    tl.store(dak + off, d)
    if PAIR == 2:
        tl.store(dak + off + 4096, d1)


def compile_kernel(warps, pair, trans, fused):
    spec = ASTSource(
        tza,
        signature=dict(
            a="*bf16",
            zb="*bf16",
            tmp="*bf16",
            dak="*fp32",
            FUSED="constexpr",
            PAIR="constexpr",
            TRANS="constexpr",
        ),
        constexprs=dict(FUSED=fused, PAIR=pair, TRANS=trans),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},
    )
    return triton.compile(
        spec, target=TARGET, options=dict(num_warps=warps, num_stages=3)
    )
