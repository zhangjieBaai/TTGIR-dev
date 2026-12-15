"""Bypass the shared ring for the two FP32 vectors in Mamba-2 chunk state."""

import re

from drain import reductions
from transforms import one


def bypass(ir, steps, mode):
    lines = ir.splitlines()
    assert "scf.for" not in ir
    ptrs = []
    for name in ("dA_cumsum", "dt"):
        row = one(x for x in lines if f"%{name}_ptrs = tt.splat " in x)
        ptrs.append(row.split()[3])
        offset = one(x for x in lines if f"tt.addptr %{name}_ptrs, " in x).split()[4]
        assert offset + " = tt.make_range {end = 32 : i32, start = 0 : i32}" in ir
    loads = [
        x
        for x in lines
        if "ttg.local_load" in x and "32xf32," in x and "-> tensor<32xf32," in x
    ]
    assert len(loads) == 2 * steps
    target = loads[0].split(" -> ")[1].split(" loc(")[0]
    assert "#ttg.slice" in target
    indices = target.replace("32xf32", "32xi32")
    vector = target.replace("32xf32", "32x!tt.ptr<f32>")
    issue = []
    for j in range(steps):
        code = [
            f"    %idx_{j} = tt.make_range {{end = {(j + 1) * 32} : i32, start = {j * 32} : i32}} : {indices}"
        ]
        for k, ptr in enumerate(ptrs):
            row = loads[2 * j + k]
            dst = row.split()[0]
            name = ("dA_cs_k", "dt_k")[k]
            assert dst.startswith(f"%step{j}_{name}_") and target in row
            code.extend(
                [
                    f"    %s{j}_{k} = tt.splat {ptr} : !tt.ptr<f32> -> {vector}",
                    f"    %p{j}_{k} = tt.addptr %s{j}_{k}, %idx_{j} : {vector}, {indices}",
                    f"    {dst} = tt.load %p{j}_{k} : {vector}",
                ]
            )
        issue.append(code)
    scales = [x for x in lines if re.match(r" +%step\d+_scale_\d+ = ", x)]
    assert len(scales) == 4 * steps
    out = []
    copies = []
    group = 0
    for line in lines:
        if line in loads or (
            "!ttg.memdesc<" in line and "x32xf32," in line and "mutable>" in line
        ):
            continue
        if "ttg.async_copy_global_to_local" in line and "32x!tt.ptr<f32>" in line:
            copies.append(line.split()[0])
            continue
        if "ttg.async_commit_group" in line:
            assert len(copies) == 2
            part = ", " + ", ".join(copies)
            assert part in line
            line = line.replace(part, "")
            copies.clear()
            if mode == "pipeline":
                out.extend(issue[group])
            elif group == 0:
                out.extend(x for block in issue for x in block)
            group += 1
        if mode == "hoist" and line in scales:
            continue
        out.append(line)
        if mode == "hoist" and group == 1 and "ttg.async_commit_group" in line:
            out.extend(scales)
    assert not copies and group == steps
    return "\n".join(out) + "\n"


def variants(ir, sig, args, shape, cfg):
    assert cfg[2] == 32
    values = dict(zip(sig, args, strict=True))
    assert values["stride_dt_csize"] == values["stride_dA_cs_csize"] == 1
    combined = reductions("state", ir, sig, args, shape, cfg)["combined"]
    steps = shape[-1] // 32
    return {
        "combined": combined,
        **{key: bypass(combined, steps, key) for key in ("pipeline", "first", "hoist")},
    }
