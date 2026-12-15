"""16-D FP16 query and keys. Count every score within 4 of the largest."""

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def score_block(x, qv, start, B: tl.constexpr):
    i = start + tl.arange(0, B)
    j = tl.arange(0, 16)
    v = tl.load(x + i[:, None] * 16 + j[None, :])
    return tl.sum(v.to(tl.float32) * qv[None, :], 1)


@triton.jit
def scan(x, q, y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    qv = tl.load(q + row * 16 + tl.arange(0, 16)).to(tl.float32)
    best = tl.full((B,), -float("inf"), tl.float32)
    for tile in range(N // B):
        score = score_block(x, qv, row * N + tile * B, B)
        best = tl.maximum(best, score)
    cutoff = tl.max(best, 0) - 4.0
    counts = tl.full((B,), 0, tl.int32)
    for tile in range(N // B):
        again = score_block(x, qv, row * N + tile * B, B)
        counts += (again >= cutoff).to(tl.int32)
    tl.store(y + row, tl.sum(counts, 0))


@triton.jit
def workspace(x, q, y, buf, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    qv = tl.load(q + row * 16 + tl.arange(0, 16)).to(tl.float32)
    best = tl.full((B,), -float("inf"), tl.float32)
    for tile in range(N // B):
        score = score_block(x, qv, row * N + tile * B, B)
        tl.store(buf + row * N + tile * B + tl.arange(0, B), score)
        best = tl.maximum(best, score)
    cutoff = tl.max(best, 0) - 4.0
    tl.debug_barrier()
    counts = tl.full((B,), 0, tl.int32)
    for tile in range(N // B):
        again = tl.load(buf + row * N + tile * B + tl.arange(0, B))
        counts += (again >= cutoff).to(tl.int32)
    tl.store(y + row, tl.sum(counts, 0))


target = GPUTarget("cuda", 90, 32)


def source(fn, n, b, w, st):
    sig = dict(x="*fp16", q="*fp16", y="*i32")
    if fn is workspace:
        sig["buf"] = "*fp32"
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(sig))}
    ast = ASTSource(
        fn,
        signature=dict(**sig, N="constexpr", B="constexpr"),
        constexprs=dict(N=n, B=b),
        attrs=attrs,
    )
    return triton.compile(ast, target=target, options=dict(num_warps=w, num_stages=st))
