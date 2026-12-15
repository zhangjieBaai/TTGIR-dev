"""Compile the original FLA JITFunction, keeping the upstream options explicit."""

import hashlib
import itertools
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parent
SM90 = GPUTarget("cuda", 90, 32)
COMMIT = "dba85e970e6cc7da117a3375f0b029f481754531"
UP = ROOT / "upstream" / "fla-src"
sys.path.insert(0, str(UP))
from fla.ops.kda import chunk_fwd_h as impl  # noqa: E402

assert Path(impl.__file__).resolve() == UP / "fla/ops/kda/chunk_fwd_h.py"
assert (
    hashlib.sha256(Path(impl.__file__).read_bytes()).hexdigest()
    == "928e671b13b737b2c39640fe62efd7db5b5b3af42c3d3de8ef548ddb69cdce1a"
)
assert Path(triton.__file__).is_relative_to(ROOT / ".venv")
wrapper = impl.chunk_kda_fwd_kernel_h_o
jit = wrapper
while not isinstance(jit, triton.runtime.JITFunction):
    jit = jit.fn


def configs(v):
    return [
        (bv, w, s)
        for bv, w, s in itertools.product((16, 32, 64), (2, 4), (2, 3, 4))
        if bv <= v
    ]


def constants(heads, k, v, bv):
    return dict(
        HV=heads,
        K=k,
        V=v,
        BT=64,
        BV=bv,
        USE_GK_LAST=False,
        USE_INITIAL_STATE=False,
        STORE_FINAL_STATE=False,
        STATE_V_FIRST=False,
        IS_VARLEN=False,
    )


def original(heads, k, v, config):
    bv, w, s = config
    c = dict(
        gk_last=None,
        h0=None,
        ht=None,
        cu_seqlens=None,
        chunk_offsets=None,
        **constants(heads, k, v, bv),
    )
    types = {"gk": "*fp32", "scale": "fp32", "T": "i32"}
    sig = {n: "constexpr" if n in c else types.get(n, "*bf16") for n in jit.arg_names}
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, x in enumerate(sig.values())
        if x.startswith("*")
    }
    return triton.compile(
        ASTSource(jit, signature=sig, constexprs=c, attrs=attrs),
        target=SM90,
        options={"num_warps": w, "num_stages": s},
    )


def recompile(path, config):
    _, w, s = config
    return triton.compile(
        str(path), target=SM90, options={"num_warps": w, "num_stages": s}
    )


if __name__ == "__main__":
    print("FLA", impl.__file__, "JIT", jit.__name__, flush=True)
    out = ROOT / "offline"
    out.mkdir(exist_ok=True)
    for k, bv, w, s in [
        (64, 32, 2, 2),
        (64, 64, 4, 3),
        (128, 32, 4, 2),
        (128, 64, 4, 3),
        (128, 16, 2, 2),
    ]:
        o = original(8, k, 128, (bv, w, s))
        ir = o.asm["ttgir"]
        name = f"k{k}_bv{bv}_w{w}_s{s}"
        (out / (name + ".ttgir")).write_text(ir)
        print(
            name,
            o.metadata.shared,
            {
                op: ir.count(op)
                for op in (
                    "tt.load ",
                    "async_copy",
                    "ttg.convert_layout",
                    "tt.dot ",
                    "ttng.warp_group_dot ",
                    "ttg.local_alloc ",
                )
            },
            flush=True,
        )
