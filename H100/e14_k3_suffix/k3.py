"""H100 specialization of K3 _cube_rh_suffix for populated 64-row chunks.

Adapted from Tianjin University, BSD-3-Clause. See LICENSE_FLA_NPU.
"""

from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

TARGET = GPUTarget("cuda", 90, 32)
ROOT = Path(__file__).resolve().parent


@triton.jit
def suffix(
    K, G, RH, STATE, Y, DIRECT: tl.constexpr, WIDTH: tl.constexpr, UNROLL: tl.constexpr
):
    slot = tl.program_id(0)
    d = tl.arange(0, WIDTH)
    if WIDTH < 128:
        d += tl.program_id(1) * WIDTH
    base = slot * 8192
    last = tl.load(G + base + 63 * 128 + d)
    diagonal = d // 32 * 1024 + (d % 32) * 33
    if DIRECT:
        v = tl.load(RH + base + diagonal)
    else:
        # Retain the source's 128 x 32 read, reshape and gather.
        row = tl.arange(0, 128)
        col = tl.arange(0, 32)
        rh = tl.load(RH + base + row[:, None] * 32 + col[None, :])
        v = tl.gather(rh.reshape((4096,)), diagonal, axis=0)
    acc = v * tl.exp(last * 0.6931471805599453)
    for tile in tl.range(4, loop_unroll_factor=UNROLL):
        offset = base + (tile * 16 + tl.arange(0, 16))[:, None] * 128 + d[None, :]
        gate = tl.load(G + offset)
        k = tl.load(K + offset).to(tl.float32)
        state = tl.load(STATE + offset)
        ks = state * tl.exp((last[None, :] - gate) * 0.6931471805599453)
        tl.store(STATE + offset, ks)
        acc += tl.sum(k * ks, axis=0)
    tl.store(Y + slot * 128 + d, acc)


def source(warps=4, unroll=1, stages=1, direct=False, width=128):
    spec = ASTSource(
        suffix,
        signature=dict(
            K="*bf16",
            G="*fp32",
            RH="*fp32",
            STATE="*fp32",
            Y="*fp32",
            DIRECT="constexpr",
            WIDTH="constexpr",
            UNROLL="constexpr",
        ),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(5)},
        constexprs=dict(DIRECT=direct, WIDTH=width, UNROLL=unroll),
    )
    return triton.compile(
        spec, target=TARGET, options=dict(num_warps=warps, num_stages=stages)
    )
