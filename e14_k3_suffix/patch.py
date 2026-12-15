"""Narrow the RH read in frozen, compiler-generated TTGIR. Operates only on this K3 pattern."""

import re


def fold(text):
    lines = text.splitlines()
    [base] = [i for i, s in enumerate(lines) if "= tt.addptr %RH," in s]
    [end] = [i for i, s in enumerate(lines) if " = tt.gather " in s]
    start, stop = base + 1, end + 1
    chunk = lines[start:end]
    assert len([op for op in chunk if " = tt.load " in op]) == 1
    assert "128x32x!tt.ptr<f32>" in chunk[-2]
    assert " = tt.reshape " in chunk[-1] and "4096xf32" in chunk[-1]
    assert re.fullmatch(
        r"    %rh = tt.addptr %RH, %base : !tt.ptr<f32>, i32 .*", lines[base]
    )
    match = re.fullmatch(
        r"    (%\w+) = tt.gather (%\w+)\[(%diagonal_\d+)\] \{axis = 0 : i32\} .*"
        r" -> tensor<128xf32, (.+)> (loc\(#loc\d+\))",
        lines[end],
    )
    assert match
    dest, src, diag, layout, loc = match.groups()
    assert src == chunk[-1].split()[0]
    assert chunk[-2].split()[0] == chunk[-1].split()[3]
    # Drop only the old RH producer and its now-unused operands. Retain reused ranges.
    kept = []
    used = set(re.findall(r"%\w+", "\n".join(lines[stop:]))) | {diag}
    for op in reversed(chunk):
        lhs = op.split()[0]
        assert lhs.startswith("%") and op.split()[1] == "="
        assert op.split()[2] in {
            "tt.make_range",
            "tt.expand_dims",
            "tt.splat",
            "tt.broadcast",
            "tt.addptr",
            "tt.load",
            "tt.reshape",
            "arith.muli",
            "ttg.convert_layout",
        }
        if lhs in used:
            kept.append(op)
            used.update(re.findall(r"%\w+", op))
    assert not any("tt.load " in op for op in kept)
    ptr = f"tensor<128x!tt.ptr<f32>, {layout}>"
    idx = f"tensor<128xi32, {layout}>"
    lines[start:stop] = list(reversed(kept)) + [
        f"    %diag_ptr = tt.splat %rh : !tt.ptr<f32> -> {ptr} {loc}",
        f"    %diag_addr = tt.addptr %diag_ptr, {diag} : {ptr}, {idx} {loc}",
        f"    {dest} = tt.load %diag_addr : {ptr} {loc}",
    ]
    return "\n".join(lines) + "\n"
