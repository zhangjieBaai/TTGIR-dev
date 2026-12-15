from pathlib import Path

import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma


@triton.jit
def add_blocks(X, Z, N, M: tl.constexpr, MODE: tl.constexpr):
    row = tl.program_id(0) * M
    a = tl.make_tensor_descriptor(X, [N * 2, 64], [64, 1], [M, 64])
    if MODE == 0:
        b = tl.make_tensor_descriptor(X, [N * 2, 64], [64, 1], [M, 64])
    elif MODE == 1:
        b = tl.make_tensor_descriptor(X + N * 64, [N, 64], [64, 1], [M, 64])
    else:
        b = a
    x = a.load([row, 0])
    y = b.load([row if MODE == 1 else row + N, 0])
    out = (row + tl.arange(0, M))[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(Z + out, x + y)


def source(mode=0, m=32, nw=4):
    src = ASTSource(
        add_blocks,
        signature=dict(X="*fp16", Z="*fp16", N="i32", M="constexpr", MODE="constexpr"),
        constexprs=dict(M=m, MODE=mode),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    return triton.compile(src, options=dict(num_warps=nw))


@triton.jit
def direct(X, Z, N, M: tl.constexpr):
    offs = tl.program_id(0) * (M * 64) + tl.arange(0, M * 64)
    a = tl.load(X + offs)
    b = tl.load(X + (N * 64) + offs)
    tl.store(Z + offs, a + b)


@gluon.jit
def together(X, Z, N, M: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    S: gl.constexpr = gl.NVMMASharedLayout(128, 16)
    row = gl.program_id(0) * M
    desc = tma.make_tensor_descriptor(X, [N * 2, 64], [64, 1], [M, 64], S)
    x = gl.allocate_shared_memory(gl.float16, [M, 64], S)
    y = gl.allocate_shared_memory(gl.float16, [M, 64], S)
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, 1)
    mbarrier.expect(bar, M * 64 * 2 * 2)
    tma.async_copy_global_to_shared(desc, [row, 0], bar, x)
    tma.async_copy_global_to_shared(desc, [row + N, 0], bar, y)
    mbarrier.wait(bar, 0, deps=(x, y))
    mbarrier.invalidate(bar)
    v = x.load(L) + y.load(L)
    i = gl.arange(0, M, layout=gl.SliceLayout(1, L))
    j = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    out = (row + i)[:, None] * 64 + j[None, :]
    gl.store(Z + out, v)


ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"


def single(ir):
    # Only for this fixed pair of [2*N,64] and [N,64] windows.
    lines = ir.splitlines()
    assert (
        ir.count("ttng.tensormap_create") == 2
        and ir.count("ttg.global_scratch_alloc") == 2
    )
    assert "%a = arith.muli %N, %c2_i32" in ir and "%b = arith.muli %N, %c64_i32" in ir
    assert "tt.addptr %X, %b " in ir
    desc = [line for line in lines if "ttng.tensormap_create" in line]
    assert "%X, [%c64_i32, %c32_i32], [%c64_i32, %a]" in desc[0]
    assert "%b_3, [%c64_i32, %c32_i32], [%c64_i32, %N]" in desc[1]
    assert (
        desc[0].split("[%c128_i64]")[1].split(" loc(")[0]
        == desc[1].split("[%c128_i64]")[1].split(" loc(")[0]
    )
    start = next(i for i, line in enumerate(lines) if "%b = arith.muli" in line)
    assert "%b_5 = ttng.reinterpret_tensor_descriptor" in lines[start + 5]
    lines[slice(start, start + 6)] = ["    %second_row = arith.addi %row_0, %N : i32"]
    text = "\n".join(lines) + "\n"
    old = "ttng.async_tma_copy_global_to_local %b_5[%row_0,"
    assert text.count(old) == 1
    return text.replace(old, "ttng.async_tma_copy_global_to_local %a_2[%second_row,")


def combined(ir):
    # Reuse a single transaction counter. Keep the two data buffers disjoint
    # and live until both transactions have completed.
    lines = ir.splitlines()
    ids = [
        i
        for i, line in enumerate(lines)
        if "ttng.async_tma_copy_global_to_local" in line
    ]
    assert len(ids) == 2
    i, j = ids
    assert j == i + 8
    a, b = lines[i], lines[j]
    assert "%x, %x_6, %true" in a and "%y, %y_8, %true" in b
    assert "ttng.barrier_expect %x_6, 4096," in lines[i - 1]
    assert "ttng.barrier_expect %y_8, 4096," in lines[j - 1]
    for pos in (i, j):
        assert (
            "ttng.wait_barrier" in lines[pos + 1]
            and "ttng.inval_barrier" in lines[pos + 2]
        )
        assert "ttg.local_load" in lines[pos + 3] and "32x64xf16" in lines[pos]
    assert "%y = ttg.local_alloc" in lines[i + 4]
    lines[i - 1] = lines[i - 1].replace("4096,", "8192,")
    lines[slice(i, j + 4)] = [
        lines[i + 4],
        a,
        b.replace("%y_8", "%x_6"),
        *lines[slice(i + 1, i + 4)],
        lines[j + 3],
    ]
    return "\n".join(lines) + "\n"


def compile_file(key, text):
    p = ART / f"{key}.ttgir"
    p.write_text(text)
    return triton.compile(str(p))


def alternative(fn, m, nw):
    ast = GluonASTSource if fn == together else ASTSource
    return triton.compile(
        ast(
            fn,
            signature=dict(X="*fp16", Z="*fp16", N="i32", M="constexpr"),
            constexprs=dict(M=m),
            attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
        ),
        options=dict(num_warps=nw),
    )


def build():
    ART.mkdir(exist_ok=True)
    ks = dict(base=source(1), cse=source(0), manual=source(2))
    text = ks["base"].asm["ttgir"]
    ks["replay"] = compile_file("replay", text)
    ks["single"] = compile_file("single", single(text))
    ks["overlap"] = compile_file("overlap", combined(text))
    ks["both"] = compile_file("both", combined(single(text)))
    ks["gluon"] = alternative(together, 32, 4)
    for m, nw in ((16, 2), (32, 2), (64, 4), (64, 8), (128, 4)):
        ks[f"tma_m{m}_w{nw}"] = source(2, m, nw)
        ks[f"direct_m{m}_w{nw}"] = alternative(direct, m, nw)
    return ks


if __name__ == "__main__":
    for name, k in build().items():
        print(name, k.metadata.global_scratch_size, k.metadata.shared)
