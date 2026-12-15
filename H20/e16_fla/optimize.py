"""Local scheduling changes for the frozen Hopper H/O kernel."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "H100/e16_fla"))
import rewrite


def e16(ir):
    return rewrite.variants(ir)["both"]


def early_gate(ir):
    # The inputs and output are disjoint. Move both slices of the same
    # read-only gk row ahead of the copy wait, leaving exp2 at its use.
    lines = ir.splitlines()
    loads = [x for x in lines if x.strip().startswith(("%p_gk_last", "%b_gk_last"))]
    assert sum(" = tt.load " in x for x in loads) in (1, 2)
    assert all(
        re.search(r" = (arith\.(muli|addi)|tt\.(load|splat|addptr)) ", x) for x in loads
    )
    lines = [x for x in lines if x not in loads]
    (pos,) = [i for i, x in enumerate(lines) if " = ttg.async_wait %" in x]
    assert "%last_idx" in lines[pos - 1]
    lines[pos:pos] = loads
    return "\n".join(lines) + "\n"


def pair(ir):
    # W@H and Q@H share the same H allocation, with disjoint accumulators.
    # Issue Q before waiting on W. Preserve the Q wait before H can be reused.
    lines = ir.splitlines()
    pairs = [i for i, x in enumerate(lines) if " = ttng.warp_group_dot %b_w_" in x]
    assert len(pairs) in (1, 2)
    for i in pairs:
        w, wait, sub, fence, q, drain = lines[i : i + 6]
        assert " = ttng.warp_group_dot %b_q_" in q and w.split()[4] == q.split()[4]
        assert "ttng.fence_async_shared" in fence and "arith.subf" in sub
        assert "isAsync = true" in w and "isAsync = true" in q
        for dot, sync in [(w, wait), (q, drain)]:
            assert (
                "ttng.warp_group_dot_wait " + dot.split()[0] + "," in sync
                and "pendings = 0" in sync
            )
        lines[i : i + 6] = [
            w,
            fence,
            q,
            wait.replace("pendings = 0", "pendings = 1"),
            sub,
            drain,
        ]
    return "\n".join(lines) + "\n"


def bits(ir):
    # Use all-one/all-zero halfwords. This preserves NaNs and signed zero
    # on retained elements and forces +0 above the diagonal.
    lines = ir.splitlines()
    (i,) = [i for i, x in enumerate(lines) if "arith.select %tri_keep," in x]
    dst, _, _, _, src = lines[i].split()[:5]
    ty = lines[i].split(">, tensor<")[-1]
    bf = "tensor<" + ty
    assert bf.startswith("tensor<64x64xbf16, #ttg.dot_op")
    it = bf.replace("bf16", "i16")
    lines[i : i + 1] = [
        f"      %aq_bits = tt.bitcast {src[:-1]} : {bf} -> {it}",
        f"      %masked = arith.andi %aq_bits, %tri_bits : {it}",
        f"      {dst} = tt.bitcast %masked : {it} -> {bf}",
    ]
    (loop,) = [i for i, x in enumerate(lines) if "scf.for " in x]
    lines.insert(
        loop,
        f"    %tri_bits = arith.extsi %tri_keep : {it.replace('i16,', 'i1,')} to {it}",
    )
    return "\n".join(lines) + "\n"


def direct_store(ir, heads, v, bv):
    """Rebuild pointers in the accumulator layout, retaining the T guard."""
    assert v % bv == 0 and ir.count("tt.store ") == 1
    assert f"dense<{heads * v}> : tensor<64x1xi64, #blocked1>" in ir
    assert re.search(rf"%o_v = arith.muli %\w+, %c{bv}_i64", ir)
    (base,) = re.findall(r"(%o_\d+) = tt.addptr %o,", ir)
    (step,) = re.findall(r"scf.for (%\w+) = %c0_i64 to %\w+ step %c1_i64", ir)
    (length,) = re.findall(r"(%T_\d+) = arith.extsi %T : i32 to i64", ir)
    lines = ir.splitlines()
    (i,) = [i for i, x in enumerate(lines) if "tt.store " in x]
    conv = lines[i - 1].split()
    assert conv[2] == "ttg.convert_layout" and conv[0] + "," == lines[i].split()[2]
    assert f"tensor<64x{bv}xbf16, #mma>" in lines[i - 1]
    row = "tensor<64xi32, #ttg.slice<{dim = 1, parent = #mma}>>"
    col = f"tensor<{bv}xi32, #ttg.slice<{{dim = 0, parent = #mma}}>>"
    ri = "tensor<64x1xi32, #mma>"
    ci = f"tensor<1x{bv}xi32, #mma>"
    tile = f"tensor<64x{bv}xi32, #mma>"
    ptr = tile.replace("i32", "!tt.ptr<bf16>")
    assert 64 * heads * v < 2**31
    setup = f"""    %wr_i = tt.make_range {{end = 64 : i32, start = 0 : i32}} : {row}
    %wr_j = tt.make_range {{end = {bv} : i32, start = 0 : i32}} : {col}
    %wr_stride = arith.constant dense<{heads * v}> : {row}
    %wr_offset = arith.muli %wr_i, %wr_stride : {row}
    %wr_r = tt.expand_dims %wr_offset {{axis = 1 : i32}} : {row} -> {ri}
    %wr_c = tt.expand_dims %wr_j {{axis = 0 : i32}} : {col} -> {ci}
    %wr_rows = tt.broadcast %wr_r : {ri} -> {tile}
    %wr_cols = tt.broadcast %wr_c : {ci} -> {tile}
    %wr_delta = arith.addi %wr_rows, %wr_cols : {tile}
    %wr_jump = arith.constant {64 * heads * v} : i64
    %wr_start = tt.addptr {base}, %o_v : !tt.ptr<bf16>, i64"""
    store = f"""      %wr_idx = arith.muli {step}, %wr_jump : i64
      %wr_block = tt.addptr %wr_start, %wr_idx : !tt.ptr<bf16>, i64
      %wr_base = tt.splat %wr_block : !tt.ptr<bf16> -> {ptr}
      %wr_addr = tt.addptr %wr_base, %wr_delta : {ptr}, {tile}
      %wr_t = arith.muli {step}, %c64_i64 : i64
      %wr_left = arith.subi {length}, %wr_t : i64
      %wr_n = arith.trunci %wr_left : i64 to i32
      %wr_limit = tt.splat %wr_n : i32 -> {row}
      %wr_valid = arith.cmpi slt, %wr_i, %wr_limit : {row}
      %wr_m = tt.expand_dims %wr_valid {{axis = 1 : i32}} : {row.replace("i32", "i1")} -> {ri.replace("i32", "i1")}
      %wr_mask = tt.broadcast %wr_m : {ri.replace("i32", "i1")} -> {tile.replace("i32", "i1")}
      tt.store %wr_addr, {conv[3]}, %wr_mask : {ptr}"""
    lines[i - 1 : i + 1] = [store]
    lines.insert(next(j for j, x in enumerate(lines) if "scf.for " in x), setup)
    return "\n".join(lines) + "\n"
