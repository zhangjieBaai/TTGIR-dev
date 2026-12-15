"""SM90 FP16 matmul negative control on asynchronous copy wait depth."""

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def mm(a, b, c):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 32)
    acc = tl.full((64, 64), 0.0, tl.float32)
    for s in range(32):
        x = tl.load(a + i[:, None] * 1024 + (s * 32 + k)[None, :])
        y = tl.load(b + (s * 32 + k)[:, None] * 1024 + j[None, :])
        acc = tl.dot(x, y, acc)
    tl.store(c + i[:, None] * 1024 + j[None, :], acc)


target = GPUTarget("cuda", 90, 32)


def source(stages):
    src = ASTSource(
        mm,
        signature={"a": "*fp16", "b": "*fp16", "c": "*fp32"},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    return triton.compile(
        src, target=target, options=dict(num_warps=2, num_stages=stages)
    )
