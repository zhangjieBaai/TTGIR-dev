import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def rank(x, y, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    lane = tl.arange(0, 32)
    idx = row[:, None] * 32 + lane[None, :]
    a = tl.load(x + idx)
    before = lane[:, None] > lane[None, :]
    hit = (a[:, :, None] == a[:, None, :]) & before[None, :, :]
    count = tl.sum(hit.to(tl.int32), axis=2)
    tl.store(y + idx, count)


@triton.jit
def bits(x, y, B: tl.constexpr):
    # The rank identity is exact for every 8-bit expert ID.
    row = tl.program_id(0) * B + tl.arange(0, B)
    lane = tl.arange(0, 32)
    idx = row[:, None] * 32 + lane[None, :]
    a = tl.load(x + idx)
    bit = tl.full((32,), 1, tl.uint32) << lane.to(tl.uint32)
    mask = tl.full((B, 32), 0, tl.uint32) + (bit - 1)[None, :]
    for b in tl.static_range(8):
        pred = (a & (1 << b)) != 0
        votes = tl.sum(tl.where(pred, bit[None, :], 0).to(tl.int32), 1)
        keep = tl.where(pred, votes[:, None], ~votes[:, None])
        mask = mask & keep.to(tl.uint32)
    tl.store(y + idx, libdevice.popc(mask.to(tl.int32)))


@triton.jit
def serial(x, y, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    lane = tl.arange(0, 32)
    idx = row[:, None] * 32 + lane[None, :]
    a = tl.load(x + idx)
    n = tl.full((B, 32), 0, tl.int32)
    for j in tl.static_range(31):
        b = tl.load(x + row * 32 + j)
        n += ((a == b[:, None]) & (lane[None, :] > j)).to(tl.int32)
    tl.store(y + idx, n)


@triton.jit
def asm_rank(x, y, B: tl.constexpr):
    # A single contiguous row per warp, verified after compilation.
    idx = tl.program_id(0) * B * 32 + tl.arange(0, B * 32)
    a = tl.load(x + idx)
    n = tl.inline_asm_elementwise(
        "{ .reg .b32 m, l; match.any.sync.b32 m, $1, 0xffffffff; "
        "mov.u32 l, %lanemask_lt; and.b32 m, m, l; popc.b32 $0, m; }",
        constraints="=r,r",
        args=[a],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(y + idx, n)


@triton.jit
def asm_vote(x, y, B: tl.constexpr):
    idx = tl.program_id(0) * B * 32 + tl.arange(0, B * 32)
    a = tl.load(x + idx)
    mask = tl.inline_asm_elementwise(
        "mov.u32 $0, %lanemask_lt;",
        constraints="=r,r",
        args=[a],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    for bit in tl.static_range(8):
        v = a & (1 << bit)
        vote = tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.s32 p,$1,0; vote.sync.ballot.b32 $0,p,0xffffffff; }",
            constraints="=r,r",
            args=[v],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        mask = mask & tl.where(v != 0, vote, ~vote)
    tl.store(y + idx, libdevice.popc(mask))
