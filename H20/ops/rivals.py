"""Generate independent Triton-level controls, never substitute these for the baseline."""

import ast
import importlib

import triton
from triton.compiler import ASTSource

from cases import ROOT, SOURCES


def source_patch(base, op, cfg, shape, key):
    # Fix the same scalar arguments as the selected TTGIR rewrite, but
    # express the optimization before lowering through TTIR and TTGIR.
    src = base.src
    code = (ROOT / "generated" / f"{op}.py").read_text()
    if op == "rms":
        assert key == "combo"
        expr = "Y_row = X_row * (offset + W_row)"
        assert code.count(expr) == 1
        code = code.replace(
            expr, "Y_row = X_row * (tl.full((BLOCK_SIZE,), 0., tl.bfloat16) + W_row)"
        )
    elif op == "passing":
        assert key in ("look8", "look4", "look2")
        width = int(key[-1])
        assert shape[1] % width == 0 and not any(
            src.constants.get((src.fn.arg_names.index(k),))
            for k in ("HAS_SEQ_IDX", "HAS_INITSTATES", "IS_CONT_BATCHED")
        )
        # nchunks is known for this fixed-trip-count control. Generate a fully
        # unrolled loop with the same read grouping and recurrence order.
        code = (
            code.split("    for c in range(nchunks):")[0]
            + f"""
    for start in tl.static_range(0, nchunks, {width}):
        vals = ()
        logs = ()
        for j in tl.static_range({width}):
            vals += (tl.load(states_ptrs + (start + j) * stride_states_chunk, mask=offs_m < dim, other=0.0),)
            logs += (tl.load(dA_cs_ptr + (start + j) * stride_dA_cs_chunk),)
        for j in tl.static_range({width}):
            states = tl.exp(logs[j]) * states + vals[j]
            if start + j < nchunks - 1:
                tl.store(out_ptrs + (start + j) * stride_out_chunk, states, mask=offs_m < dim)
            else:
                tl.store(final_states_ptrs, states, mask=offs_m < dim)
"""
        )
    elif op in ("state", "bmm"):
        assert key in ("combined", "dense_loop")
        bm, bn, bk = cfg[:3]
        m, n, k = shape[-3:] if op == "state" else [shape[-1], shape[-1], shape[-2]]
        assert shape[1] % shape[-1] == m % bm == n % bn == k % bk == 0
        assert not src.constants[(src.fn.arg_names.index("HAS_SEQ_IDX"),)]
        # Full tiles only. Express a mask-free static loop in the Triton frontend.
        tree = ast.parse(code)
        loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)]
        (loop,) = loops
        assert ast.unparse(loop.target) == "k"
        if key == "combined":
            loop.iter.func = ast.parse("tl.static_range", mode="eval").body
        if op == "state":
            assert ast.unparse(loop.iter.args[1]) == "chunk_size_limit"
            loop.iter.args[1] = ast.Name(id="chunk_size", ctx=ast.Load())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in (
                "tl.load",
                "tl.store",
            ):
                node.keywords = [
                    kw for kw in node.keywords if kw.arg not in ("mask", "other")
                ]
        code = ast.unparse(tree) + "\n"
    else:
        raise ValueError(op)
    module = f"rival_{op}_{key}"
    path = ROOT / "generated" / f"{module}.py"
    if not path.exists() or path.read_text() != code:
        path.write_text(code)
    fn = getattr(importlib.import_module("generated." + module), SOURCES[op]["kernel"])
    alt = ASTSource(fn, dict(src.signature), dict(src.constants), dict(src.attrs))
    return triton.compile(alt, options={"num_warps": cfg[-2], "num_stages": cfg[-1]})
