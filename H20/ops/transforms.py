"""Local transformations over frozen TTGIR from Triton 3.7.1."""

import re


def one(seq):
    (val,) = seq
    return val


def grouped(ir, part=1):
    """Merge consecutive independent async copies submitted for one loop tile."""
    lines = ir.splitlines()
    wait = one(x for x in lines if " = ttg.async_wait %" in x)
    width = wait.split("{")[0].count(",") + 1
    assert ir.count("ttg.async_wait ") == 2 and width > 1
    commits = [i for i, x in enumerate(lines) if " = ttg.async_commit_group " in x]
    assert len(commits) % width == 0 and len(commits) == ir.count(
        "ttg.async_copy_global_to_local "
    )
    assert part in (1, 2) and part <= width
    names = {}
    for start in range(0, len(commits), width):
        tile = commits[start : start + width]
        assert not any(
            "scf." in x or "ttg.async_wait" in x for x in lines[tile[0] : tile[-1]]
        )
        assert all("ttg.async_copy_global_to_local" in lines[j - 1] for j in tile)
        for g in range(part):
            ids = tile[g * width // part : (g + 1) * width // part]
            vals = [lines[i].split()[0] for i in ids]
            tokens = [lines[i].split()[4] for i in ids]
            for i, val in zip(ids[:-1], vals[:-1], strict=True):
                names[val] = vals[-1]
                lines[i] = ""
            lines[ids[-1]] = lines[ids[-1]].replace(tokens[-1], ", ".join(tokens))

    def resize(m):
        n = int(m[2])
        assert n % width == 0
        return m[1] + str(n // width * part)

    body = "\n".join(x for x in lines if x) + "\n"
    body = re.sub(r"(ttg\.async_wait [^\n]*?num = )(\d+)", resize, body)
    return re.sub(r"%\w+", lambda m: names.get(m[0], m[0]), body)


def share_state(ir):
    # The state has already been deposited as the RHS for W@H. Reload that
    # exact allocation into the store layout instead of converting via scratch.
    lines = ir.splitlines()
    count = 0
    for i, x in enumerate(lines):
        if " = ttg.convert_layout " not in x or "tt.store %p_h" not in lines[i + 1]:
            continue
        dst, _, _, src = x.split()[:4]
        alloc = one(y for y in lines[:i] if " = ttg.local_alloc " + src + " :" in y)
        mem = alloc.split(" -> ")[1].split(" loc(")[0]
        assert "#smem>" in mem and "mutable" not in mem
        assert dst + "," in lines[i + 1] and x.split(" -> ")[1].startswith("tensor<64x")
        lines[i] = (
            f"      {dst} = ttg.local_load {alloc.split()[0]} : {mem} -> "
            + x.split(" -> ")[1]
        )
        count += 1
    assert count == ir.count("tt.store %p_h") > 0
    return "\n".join(lines) + "\n"


def early_delta(ir):
    lines = ir.splitlines()
    start = one(i for i, x in enumerate(lines) if " = ttg.async_wait %" in x)
    stop = next(
        i
        for i in range(start, len(lines))
        if " = ttg.async_copy_global_to_local " in lines[i]
    )
    g = [
        x
        for x in lines[start:stop]
        if re.match(
            r" +%b_g(?:_last)?_\d+ = (ttg.memdesc_index|ttg.local_load|tt.unsplat) ", x
        )
    ]
    assert len(g) == 5 and sum("ttg.local_load" in x for x in g) == 2
    lines = [x for x in lines if x not in g]
    lines[start + 1 : start + 1] = g
    return "\n".join(lines) + "\n"


def specialize(ir, signature, args, only=None):
    """Bind signed i32 shape/stride parameters in the body, preserving the ABI.
    The caller must reject all other shapes, strides and offsets.
    """
    lines = ir.splitlines()
    i = one(j for j, x in enumerate(lines) if "tt.func public @" in x)
    names = {}
    defs = []
    for (key, ty), v in zip(signature.items(), args, strict=True):
        if ty != "i32" or (only is not None and key not in only):
            continue
        assert type(v) is int and 0 <= v < 2**31
        assert "%" + key + ": i32" in lines[i], key
        dst = f"%spec_{key}"
        names["%" + key] = dst
        defs.append(f"    {dst} = arith.constant {v} : i32")
    assert defs
    body = re.sub(r"%\w+", lambda m: names.get(m[0], m[0]), "\n".join(lines[i + 1 :]))
    return "\n".join(lines[: i + 1] + defs + [body]) + "\n"


def swizzle(ir):
    # Both copies and local loads share the same encoding.
    a = "#ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>"
    assert a in ir
    b = "#ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>"
    return ir.replace(a, b)


def variants(op, ir, signature, args, shape, cfg):
    if op in ("qk", "passing", "bmm", "wy", "merge"):
        from schedule import patches

        return patches(op, ir, signature, args, shape, cfg)
    spec = specialize(ir, signature, args)
    if op == "delta":
        reuse = share_state(ir)
        both = grouped(reuse)
        return {
            "reuse": reuse,
            "early": early_delta(ir),
            "group": grouped(ir),
            "two": grouped(ir, 2),
            "reuse_group": both,
            "combined": early_delta(both),
            "fixed": spec,
            "fixed_combined": early_delta(grouped(share_state(spec))),
        }
    if op in ("state", "scan"):
        group = grouped(ir)
        return {
            "group": group,
            "two": grouped(ir, 2),
            "swizzle": swizzle(ir),
            "grouped_swizzle": swizzle(group),
            "fixed": spec,
            "fixed_group": grouped(spec),
            "fixed_swizzle": swizzle(spec),
            "combined": swizzle(grouped(spec)),
        }
    return elementwise(op, ir, signature, args, shape, cfg)


def rotary_masks(ir, shape, cfg):
    # Every CTA is complete in token and head dimensions. D=96 still has
    # padding in both the angle and activation tiles, so keep those predicates.
    _, t, h, d = shape
    bh, bm = cfg[:2]
    assert t % bm == 0 and h % bh == 0 and d % 2 == 0
    lines = ir.splitlines()
    guard = one(i for i, x in enumerate(lines) if "cf.cond_br" in x)
    assert "^bb1, ^bb2" in lines[guard] and "^bb2:" in lines[guard + 3]
    del lines[guard : guard + 4]
    changed = 0
    for i, x in enumerate(lines):
        if " = arith.cmpi slt," in x and "%mask" in x and ", %cst" not in x:
            ty = x.split(" : ")[1].split(" loc(")[0].replace("xi32,", "xi1,")
            lines[i] = f"    {x.split()[0]} = arith.constant dense<true> : {ty}"
            changed += 1
    assert changed == 3
    return "\n".join(lines) + "\n"


def x_first(ir):
    lines = ir.splitlines()
    start = one(i for i, x in enumerate(lines) if " %cos = tt.load " in x)
    stop = one(i for i, x in enumerate(lines) if " %x = tt.load " in x)
    assert all(x.strip().startswith(("%cos", "%sin")) for x in lines[start : start + 6])
    lines[start : stop + 1] = lines[start + 6 : stop + 1] + lines[start : start + 6]
    return "\n".join(lines) + "\n"


def reciprocal(ir):
    # Approximate mode only: subnormal reciprocals can differ from div.full.
    lines = ir.splitlines()
    i = one(i for i, x in enumerate(lines) if " = arith.divf " in x)
    dst, _, _, num, den = lines[i].split()[:5]
    ty = lines[i].split(" : ")[1].split(" loc(")[0]
    assert num[:-1] + " = arith.constant dense<1.000000e+00>" in ir
    lines[i] = (
        f'    {dst} = tt.elementwise_inline_asm "rcp.approx.f32 $0, $1;" {{constraints = "=f,f", packed_element = 1 : i32, pure = true}} {den} : {ty} -> {ty}'
    )
    return "\n".join(lines) + "\n"


def unit_multiplier(ir):
    lines = ir.splitlines()
    i = one(i for i, x in enumerate(lines) if "tt.splat %gate_multiplier" in x)
    op = lines[i + 1].split()
    assert op[2] == "arith.mulf" and op[4] == lines[i].split()[0]
    return re.sub(
        r"(?<!\w)" + op[0] + r"\b",
        op[3][:-1],
        "\n".join(lines[:i] + lines[i + 2 :]) + "\n",
    )


def rms_weight(ir):
    # In Llama mode after rounding X to BF16 and with offset=0.
    lines = ir.splitlines()
    i = one(i for i, x in enumerate(lines) if "%Y_row = arith.extf %W_row" in x)
    w = lines[i].split()[3]
    assert "tt.splat %offset" in lines[i + 1] and "arith.addf" in lines[i + 2]
    x = lines[i + 3].split()[3]
    assert "arith.extf %X_row" in lines[i + 3] and "arith.mulf" in lines[i + 4]
    j = one(
        j
        for j, y in enumerate(lines)
        if "arith.truncf " + lines[i + 4].split()[0] + " :" in y
    )
    ty = lines[j].split(" to ")[1].split(" loc(")[0]
    lines[j] = f"    {lines[j].split()[0]} = arith.mulf {x}, {w} : {ty}"
    del lines[i : i + 5]
    return "\n".join(lines) + "\n"


def elementwise(op, ir, signature, args, shape, cfg):
    spec = specialize(ir, signature, args)
    inputs = dict(zip(signature, args, strict=True))
    if op == "rope":
        assert inputs["SEQLEN_OFFSETS"] == 0 and inputs["seqlen_ro"] == shape[1]
        masks = rotary_masks(ir, shape, cfg)
        full = rotary_masks(spec, shape, cfg)
        return {
            "x_first": x_first(ir),
            "masks": masks,
            "fixed": spec,
            "combined": full,
            "combined_x": x_first(full),
        }
    if op == "swiglu":
        assert inputs["gate_multiplier"] == 1.0
        return {
            "fixed": spec,
            "unit": unit_multiplier(ir),
            "rcp": reciprocal(ir),
            "combined": unit_multiplier(spec),
            "combined_rcp": reciprocal(unit_multiplier(spec)),
        }
    assert op == "rms" and inputs["offset"] == 0.0 and inputs["casting_mode"] == 0
    return {
        "cols": specialize(ir, signature, args, {"n_cols"}),
        "fixed": spec,
        "weight": rms_weight(ir),
        "combined": rms_weight(spec),
    }
