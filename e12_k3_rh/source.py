"""CUDA version of the full-chunk K3 STATE, DW and four RH products."""

from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parent
SM90 = GPUTarget("cuda", 90, 32)


@triton.jit
def select_block(x, BN: tl.constexpr, block: tl.constexpr):
    if BN == 128:
        low, high = tl.split(tl.permute(tl.reshape(x, (2, 64, 128)), (1, 2, 0)))
        half = low if block < 2 else high
        a, b = tl.split(tl.permute(tl.reshape(half, (2, 32, 128)), (1, 2, 0)))
        return a if block % 2 == 0 else b
    elif BN == 64:
        a, b = tl.split(tl.permute(tl.reshape(x, (2, 32, 128)), (1, 2, 0)))
        return a if block == 0 else b
    else:
        return x


@triton.jit
def products(
    vn,
    ds,
    h,
    dh,
    state,
    dw,
    rh,
    BN: tl.constexpr,
    EARLY: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # The first two products see BN columns. Each RH product sees 32 rows.
    head = tl.program_id(0)
    sub = tl.program_id(1)
    r = tl.arange(0, 64)
    c = tl.arange(0, BN) + sub * BN
    d = tl.arange(0, 128)
    p = head * 8192 + r[:, None] * 128 + d[None, :]
    out = head * 8192 + r[:, None] * 128 + c[None, :]
    parent = head * 16384 + c[:, None] * 128 + d[None, :]
    vv = tl.load(vn + p)
    gg = tl.load(dh + parent)
    if EARLY:
        hh = tl.load(h + parent)
        dx = tl.load(ds + p)
    s = tl.dot(vv, tl.trans(gg))
    tl.store(state + out, s)
    if not EARLY:
        hh = tl.load(h + parent)
        dx = tl.load(ds + p)
    w = tl.dot(dx, tl.trans(hh))
    tl.store(dw + out, w.to(tl.bfloat16))
    u = tl.arange(0, 32)
    for t in tl.static_range(BN // 32):
        start = head * 128 + sub * BN + t * 32
        ix = (start + u[:, None]) * 128 + d[None, :]
        if SPLIT:
            lhs = select_block(hh, BN, t)
            rhs = select_block(gg, BN, t)
        else:
            lhs = tl.load(h + ix)
            rhs = tl.load(dh + ix)
        prod = tl.dot(lhs, tl.trans(rhs))
        tl.store(rh + (start + u[:, None]) * 32 + u[None, :], prod)


def compile_source(bn, w, early, st=1, split=False):
    sig = {
        k: ("*fp32" if k in ("state", "rh") else "*bf16")
        for k in products.arg_names[:7]
    }
    ast = ASTSource(
        products,
        signature=dict(**sig, BN="constexpr", EARLY="constexpr", SPLIT="constexpr"),
        constexprs=dict(BN=bn, EARLY=early, SPLIT=split),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(7)},
    )
    return triton.compile(ast, target=SM90, options=dict(num_warps=w, num_stages=st))


def candidates():
    for bn, warps in [(32, (1, 2, 4, 8)), (64, (2, 4, 8)), (128, (2, 4, 8, 16))]:
        for w in warps:
            for early in (False, True):
                for split in (False, True):
                    name = "split" if split else "k3"
                    yield f"{name}_{bn}_{w}_{int(early)}", (bn, w, early, split)
