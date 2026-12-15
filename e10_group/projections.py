"""Two independent projections with a multiplicative gate."""

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def gate(
    a,
    b,
    c,
    d,
    y,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    p = tl.full((BM, BN), 0.0, tl.float32)
    q = tl.full((BM, BN), 0.0, tl.float32)
    for t in range(K // BK):
        i = m[:, None] * K + (k + t * BK)[None, :]
        j = (k + t * BK)[:, None] * N + n[None, :]
        u = tl.load(a + i)
        v = tl.load(b + j)
        r = tl.load(c + i)
        s = tl.load(d + j)
        p = tl.dot(u, v, p)
        q = tl.dot(r, s, q)
    tl.store(y + m[:, None] * N + n[None, :], p * q)


target = GPUTarget("cuda", 90, 32)


def source(n, k, config):
    bm, bn, bk, w, st = config
    const = dict(N=n, K=k, BM=bm, BN=bn, BK=bk)
    types = {p: "*fp16" for p in ("a", "b", "c", "d", "y")}
    ast = ASTSource(
        gate,
        signature={**types, **dict.fromkeys(const, "constexpr")},
        constexprs=const,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(5)},
    )
    return triton.compile(ast, target=target, options=dict(num_warps=w, num_stages=st))


def grouped(ir, merge):
    """Match only the two independent single-K-tile projections above."""
    lines = ir.splitlines()
    fences = [i for i, l in enumerate(lines) if "tle.wgmma_shared_operand_fence" in l]
    dots = [i for i, l in enumerate(lines) if " = ttng.warp_group_dot " in l]
    assert len(dots) == len(fences) == 2 and "scf." not in ir
    start = fences[0]
    assert [*fences, *dots] == [start, start + 2, start + 1, start + 3]
    assert "arith.mulf %p, %q :" in ir and "warp_group_dot_wait" not in ir
    ops = [lines[i] for i in dots]
    assert ops[0].strip().startswith("%p =") and ops[1].strip().startswith("%q =")
    handles = [
        v
        for i in fences
        for v in lines[i].split(" {")[0].split("fence ")[1].split(", ")
    ]
    assert len(set(handles)) == 4
    types = []
    for i, line in enumerate(ops):
        assert " {inputPrecision = 0 : i32}" in line
        assert "dot " + ", ".join(handles[2 * i : 2 * i + 2]) + ", %cst" in line
        args, ty = line.split("} : ")[1].split(" loc(")[0].split(" -> ")
        types.extend(args.split(" * "))
        if i == 0:
            acc = ty
        assert ty == acc
    assert all(t.startswith("!ttg.memdesc<") for t in types)
    # Keep all four immutable shared-memory operands live through wait(0).
    block = [lines[i] for i in fences]
    for i, op in enumerate(ops):
        block.append(
            op.replace(
                "0 : i32}", "0 : i32, isAsync = true, tle.explicit_wgmma_commit}"
            )
        )
        if not merge or i == 1:
            block.append("    ttng.warp_group_dot_commit")
    block.append(
        "    %done:6 = ttng.warp_group_dot_wait %p, %q, "
        + ", ".join(handles)
        + " {pendings = 0 : i32} : "
        + ", ".join([acc, acc, *types])
    )
    lines[start : start + 4] = block
    return ("\n".join(lines) + "\n").replace(
        "arith.mulf %p, %q :", "arith.mulf %done#0, %done#1 :"
    )
