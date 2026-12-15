"""Predeclared follow-up tests for promising operators."""

from transforms import early_delta, grouped, one, rms_weight, share_state, specialize


def residual(ir, mode):
    """The scalar skip weight and the residual tile do not depend on the scan loop."""
    lines = ir.splitlines()
    loop = one(i for i, x in enumerate(lines) if " = scf.for " in x)
    addr = one(i for i, x in enumerate(lines) if "%D = tt.addptr %D_ptr" in x)
    last = one(i for i, x in enumerate(lines) if " = tt.load %x_residual" in x)
    assert loop < addr < last and "tt.load %D " in lines[addr + 1]
    begin = addr if mode != "x" else addr + 2
    end = last + 1 if mode != "d" else addr + 2
    block = lines[begin:end]
    assert all("tt.store" not in x and "scf." not in x and "#0" not in x for x in block)
    del lines[begin:end]
    lines[loop:loop] = block
    return "\n".join(lines) + "\n"


def balanced_rms(ir):
    """Canonicalize negative zero with BF16 addition before multiplying."""
    narrow = rms_weight(ir)
    lines = narrow.splitlines()
    i = one(i for i, x in enumerate(lines) if "arith.mulf" in x and "%W_row" in x)
    w = lines[i].split()[4]
    ty = lines[i].split(" : ")[1]
    lines[i : i + 1] = [
        f"    %zero_w = arith.constant dense<0.000000e+00> : {ty}",
        f"    %positive_w = arith.addf %zero_w, {w} : {ty}",
        lines[i].replace(w, "%positive_w"),
    ]
    return "\n".join(lines) + "\n"


def scalar_rms(ir):
    # Replace the offset by a constant, leaving the full FP32 path intact.
    lines = ir.splitlines()
    i = one(i for i, x in enumerate(lines) if "tt.splat %offset " in x)
    ty = lines[i].split(" -> ")[1].split(" loc(")[0]
    lines[i] = f"    {lines[i].split()[0]} = arith.constant dense<0.000000e+00> : {ty}"
    return "\n".join(lines) + "\n"


def candidates(suite, op, ir, sig, args, shape, cfg):
    if suite == "scales":
        from scales import variants

        assert op == "state"
        return variants(ir, sig, args, shape, cfg)
    if suite == "norm":
        from norm import norms

        return norms(op, ir, sig, args, shape)
    if suite == "remainder":
        from schedule import passing_unroll
        from stripmine import tiled

        assert op == "passing"
        block, warps, _ = cfg
        n = shape[1]
        use = block <= 128 * warps and n >= 8
        return {
            "look8": passing_unroll(ir, n, 8),
            "look4": passing_unroll(ir, n, 4),
            "look2": passing_unroll(ir, n, 2),
            "pair": tiled(ir, 2),
            "guarded_pair": tiled(ir, 2) if use else ir,
            "guarded_static": passing_unroll(ir, n, 8) if use else ir,
        }
    if suite == "policy":
        from stripmine import versions

        assert op == "passing"
        patches = versions(ir)
        block, warps, _ = cfg
        # Limit the grouped reads to at most 4 FP32 elements per lane per step.
        # For the other shapes, measure an actual replay in the same set of graphs.
        patches["dispatch"] = (
            patches["tile8"] if block <= 128 * warps and shape[1] >= 8 else ir
        )
        return patches
    if suite == "dynamic":
        from stripmine import versions

        assert op == "passing"
        return versions(ir)
    if suite == "tail":
        from drain import partial_reductions

        return partial_reductions(op, ir, sig, args, shape, cfg)
    if suite == "drain":
        from drain import reductions

        return reductions(op, ir, sig, args, shape, cfg)
    assert suite == "control"
    fixed = specialize(ir, sig, args)
    if op == "scan":
        return {
            "d": residual(ir, "d"),
            "x": residual(ir, "x"),
            "prefetch": residual(ir, "all"),
            "group_prefetch": grouped(residual(ir, "all")),
            "fixed": fixed,
            "fixed_group": grouped(fixed),
            "fixed_prefetch": residual(fixed, "all"),
            "combo": grouped(residual(fixed, "all")),
        }
    if op == "delta":
        reuse = share_state(ir)
        return {
            "reuse": reuse,
            "fixed": fixed,
            "fixed_reuse": share_state(fixed),
            "fixed_early": early_delta(fixed),
            "fixed_group": grouped(fixed),
            "fixed_reuse_group": grouped(share_state(fixed)),
            "combo": early_delta(grouped(share_state(fixed))),
        }
    if op == "state":
        return {"group": grouped(ir), "fixed": fixed, "combo": grouped(fixed)}
    assert op == "rms" and args[10] == 0.0
    return {
        "offset": scalar_rms(ir),
        "fixed": fixed,
        "weight": rms_weight(ir),
        "signed": balanced_rms(ir),
        "fixed_offset": scalar_rms(fixed),
        "combo": balanced_rms(fixed),
        "narrow": rms_weight(fixed),
    }
