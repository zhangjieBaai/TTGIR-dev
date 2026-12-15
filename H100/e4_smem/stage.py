import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon._runtime import GluonASTSource


@gluon.jit
def staged_add(x, y, z, KEEP: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    S: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    off = gl.program_id(0) * 4096 + gl.arange(0, 4096, layout=L)
    a = gl.allocate_shared_memory(gl.float32, [4096], S)
    a.store(gl.load(x + off))
    u = a.load(L)
    b = gl.allocate_shared_memory(gl.float32, [4096], S)
    b.store(gl.load(y + off))
    v = b.load(L)
    if KEEP:
        a._keep_alive()
        b._keep_alive()
    gl.store(z + off, u + v)


def source(keep):
    src = GluonASTSource(
        staged_add,
        signature=dict(x="*fp32", y="*fp32", z="*fp32", KEEP="constexpr"),
        constexprs=dict(KEEP=keep),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    return triton.compile(src, options=dict(num_warps=4))


@gluon.jit
def plain(x, y, z):
    L: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    off = gl.program_id(0) * 4096 + gl.arange(0, 4096, layout=L)
    gl.store(z + off, gl.load(x + off) + gl.load(y + off))


def build(root):
    src = source(True)
    original = src.asm["ttgir"]
    lines = original.splitlines()
    dealloc = next(i for i, s in enumerate(lines) if "ttg.local_dealloc %a " in s)
    alloc = next(i for i, s in enumerate(lines) if "%b = ttg.local_alloc" in s)
    assert "ttg.local_load %a " in lines[alloc - 1]
    assert alloc < dealloc and not any(
        "%a " in s for i, s in enumerate(lines) if i >= alloc and i != dealloc
    )
    lines.insert(alloc, lines.pop(dealloc))
    short = "\n".join(lines) + "\n"
    aligned = original.replace(
        "ttg.local_alloc :", "ttg.local_alloc {alignment = 128 : i32} :"
    )
    assert aligned.count("alignment = 128") == 2
    ks = {"source": src, "natural": source(False)}
    for name, ir in [("replay", original), ("short", short), ("align128", aligned)]:
        p = root / f"{name}.ttgir"
        p.write_text(ir)
        ks[name] = triton.compile(str(p))
    ks["plain"] = triton.compile(
        GluonASTSource(
            plain,
            signature=dict(x="*fp32", y="*fp32", z="*fp32"),
            attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
        ),
        options=dict(num_warps=4),
    )
    return ks
