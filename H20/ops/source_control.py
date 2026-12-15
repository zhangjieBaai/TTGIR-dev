"""Source-level constant specialization control, same grid/tile/warps/stages."""

import triton
from triton.compiler import ASTSource


def source_control(base, args, cfg, op):
    src = base.src
    constants = dict(src.constants)
    sig = dict(src.signature)
    attrs = dict(src.attrs)
    for i, (key, ty) in enumerate(src.signature.items()):
        if ty == "i32" or (op == "rms" and key == "offset"):
            sig[key] = "constexpr"
            constants[(i,)] = args[i]
            attrs.pop((i,), None)
    spec = ASTSource(src.fn, sig, constants, attrs)
    return triton.compile(spec, options={"num_warps": cfg[-2], "num_stages": cfg[-1]})
