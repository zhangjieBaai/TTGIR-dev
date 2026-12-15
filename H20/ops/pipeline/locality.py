"""Feed successive CTAs from heads sharing the same B before advancing the chunk."""

from .reorder import only, schedule


def interleave(ir, shape, width):
    b, t, h, g, _, _, chunk = shape
    assert t % chunk == 0 and h % g == 0 and h % width == 0
    y = b * (t // chunk)
    assert 0 < y * h < 2**31
    # Within a stripe of width heads, transpose (head, batch_chunk).
    # This mapping is bijective for any Y, including non-powers of two.
    lines = ir.splitlines()
    first, last = [
        only(
            i
            for i, x in enumerate(lines)
            if f"%{name} = tt.get_program_id {axis} " in x
        )
        for name, axis in (("pid_bc", "y"), ("pid_h", "z"))
    ]
    assert first < last
    del lines[last]
    lines[first] = f"""    %physical_bc = tt.get_program_id y : i32
    %physical_h = tt.get_program_id z : i32
    %stripe = arith.constant {width} : i32
    %y_size = arith.constant {y} : i32
    %head_offset = arith.remui %physical_h, %stripe : i32
    %head_start = arith.subi %physical_h, %head_offset : i32
    %prefix = arith.muli %head_offset, %y_size : i32
    %flat = arith.addi %prefix, %physical_bc : i32
    %pid_bc = arith.divui %flat, %stripe : i32
    %local_h = arith.remui %flat, %stripe : i32
    %pid_h = arith.addi %head_start, %local_h : i32"""
    return "\n".join(lines) + "\n"


def variants(ir, shape):
    group = shape[2] // shape[3]
    full = shape[2]
    return {
        "heads2": interleave(ir, shape, 2),
        "group": interleave(ir, shape, group),
        "heads": interleave(ir, shape, full),
        "group3": interleave(schedule(ir, 3), shape, group),
        "heads3": interleave(schedule(ir, 3), shape, full),
        "group_late": interleave(schedule(ir, 2, True), shape, group),
    }
