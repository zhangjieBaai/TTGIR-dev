"""FP32 residual addition with split-half rotary embedding, H=256."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def exchange(x, skip, cos, sin, residual, out, VOL: tl.constexpr, KIND: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, 256)
    idx = row * 256 + i
    r = tl.load(x + idx) + tl.load(skip + idx)
    tl.store(residual + idx, r)
    if KIND == 0:
        tle.distributed_barrier()
    elif KIND == 1:
        tle.distributed_barrier(barrier_kind="arrive")
    j = row * 128 + (i & 127)
    c = tl.load(cos + j, volatile=VOL)
    s = tl.load(sin + j, volatile=VOL)
    if KIND == 2:
        tle.distributed_barrier()
    if KIND == 1:
        tle.distributed_barrier(barrier_kind="wait")
    # Only use the other half after a cluster synchronization.
    other = tl.load(residual + row * 256 + (i ^ 128), volatile=True)
    tl.store(out + idx, r * c + tl.where(i < 128, -other, other) * s)


@triton.jit
def paired(x, skip, cos, sin, residual, out, ROWS: tl.constexpr):
    i = tl.program_id(0) * (128 * ROWS) + tl.arange(0, 128 * ROWS)
    left = (i // 128) * 256 + i % 128
    right = left + 128
    a = tl.load(x + left) + tl.load(skip + left)
    b = tl.load(x + right) + tl.load(skip + right)
    c = tl.load(cos + i)
    s = tl.load(sin + i)
    tl.store(residual + left, a)
    tl.store(residual + right, b)
    tl.store(out + left, a * c - b * s)
    tl.store(out + right, b * c + a * s)
