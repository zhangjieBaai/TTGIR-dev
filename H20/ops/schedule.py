"""Second batch TTGIR scheduling experiments."""

import re

from transforms import grouped, one, specialize


def transpose_grid(ir, x, y):
    """Linearize the physical grid with x fastest, reinterpret it with y fastest."""
    assert 0 < x * y < 2**31
    lines = ir.splitlines()
    a, b = [
        one(i for i, l in enumerate(lines) if f"tt.get_program_id {axis} " in l)
        for axis in "xy"
    ]
    first = lines[a].split()[0]
    second = lines[b].split()[0]
    del lines[max(a, b)]
    lines[min(a, b)] = f"""    %physical_x = tt.get_program_id x : i32
    %physical_y = tt.get_program_id y : i32
    %grid_x = arith.constant {x} : i32
    %grid_y = arith.constant {y} : i32
    %prefix = arith.muli %physical_y, %grid_x : i32
    %flat_id = arith.addi %prefix, %physical_x : i32
    {first} = arith.divui %flat_id, %grid_y : i32
    {second} = arith.remui %flat_id, %grid_y : i32"""
    return "\n".join(lines) + "\n"


def move_inputs(ir, targets, before):
    """Lift a read-only dependency slice. Do not cross a surrounding loop."""
    lines = ir.splitlines()
    loc = one(i for i, l in enumerate(lines) if before in l)
    defs = {}
    lifted = set()
    for i, x in enumerate(lines):
        m = re.match(r" +(%\w+) = ", x)
        if m:
            defs[m[1]] = i

    def visit(i):
        if i < loc or i in lifted:
            return
        assert not re.search(
            r"tt\.store |scf\.|ttg\.async|ttg\.local_|ttng\.", lines[i]
        ), lines[i]
        lifted.add(i)
        for name in re.findall(r"%\w+", lines[i].split(" = ", 1)[1]):
            if name in defs:
                visit(defs[name])

    for name in targets:
        idx = one(i for i, x in enumerate(lines) if " = tt.load " + name in x)
        visit(idx)
    assert lifted and min(lifted) > loc
    assert not any("scf.for " in x for x in lines[loc : max(lifted)])
    lines[loc:] = [lines[i] for i in sorted(lifted)] + [
        x for i, x in enumerate(lines[loc:], loc) if i not in lifted
    ]
    return "\n".join(lines) + "\n"


def dense_read(ir, which):
    # Intermediate buffers for merge always contain S physically allocated
    # slots. Select the original fill after the read, including for NaNs.
    lines = ir.splitlines()
    count = 0
    for i, x in enumerate(lines):
        if not any(" = tt.load %" + k + "_" in x for k in which):
            continue
        dst, _, _, ptr, mask, other = x.split()[:6]
        pty = x.split(" : ")[1].split(" loc(")[0]
        ty = pty.replace("!tt.ptr<f32>", "f32")
        assert pty != ty
        pred = ty.replace("xf32,", "xi1,")
        lines[i] = f"""    %dense{count} = tt.load {ptr[:-1]} : {pty}
    {dst} = arith.select {mask} %dense{count}, {other} : {pred}, {ty}"""
        count += 1
    assert count > 0
    return "\n".join(lines) + "\n"


def passing_unroll(ir, steps, group):
    """Expand the known trip count, preserving FP32 recurrence and final store."""
    lines = ir.splitlines()
    loop = one(i for i, l in enumerate(lines) if " = scf.for " in l)
    end = one(i for i, l in enumerate(lines) if "scf.yield" in l)
    init = lines[loop].split("iter_args(")[1].split(") ->")[0]
    carry = dict(x.split(" = ") for x in init.split(", "))
    values = lines[end].split("scf.yield ")[1].split(" : ")[0].split(", ")
    assert len(carry) == len(values) == 4
    body = lines[loop + 1 : end]
    ifpos = one(i for i, l in enumerate(body) if "scf.if" in l)
    alt = body.index("      } else {")
    assert ifpos == 7 and all("tt.addptr" in x for x in body[-3:])
    assert (
        "arith.cmpi slt" in body[ifpos - 1]
        and "tt.store %final_states" in body[alt + 1]
    )
    assert group in (1, 2, 4, 8) and 1 <= steps <= 64
    code = []
    for start in range(0, steps, group):
        delayed = []
        for j in range(start, min(start + group, steps)):
            names = carry.copy()
            for x in body:
                m = re.match(r" +(%\w+) = ", x)
                if m:
                    names[m[1]] = f"%iter{j}_{m[1][1:]}"

            def emit(seq, names=names):
                return [
                    "    "
                    + re.sub(
                        r"%\w+", lambda token: names.get(token[0], token[0]), x.strip()
                    )
                    for x in seq
                ]

            assert "tt.load" in body[0] and "tt.load" in body[1]
            code += emit(body[:2])
            if j != steps - 1:
                code += emit(body[-3:])
            delayed += emit(body[2 : ifpos - 1])
            delayed += emit(
                body[ifpos + 1 : alt] if j != steps - 1 else body[alt + 1 : alt + 2]
            )
            carry = {k: names[v] for k, v in zip(carry, values, strict=True)}
        code += delayed
    assert "tt.return" in lines[end + 2]
    return "\n".join(lines[:loop] + code + lines[end + 2 :]) + "\n"


def patches(op, ir, signature, args, shape, cfg):
    fixed = specialize(ir, signature, args)
    if op == "qk":
        t, h, hk, _d, _r = shape

        def order(x):
            return transpose_grid(x, t, h + hk)

        def pos(x):
            return move_inputs(x, ["%pos "], " = tt.get_program_id y ")

        def early(x):
            return move_inputs(x, ["%cos_", "%sin_"], " = tt.load %x_")

        return {
            "order": order(ir),
            "position": pos(ir),
            "early": early(ir),
            "ordered_early": order(early(ir)),
            "fixed": fixed,
            "combined": order(early(fixed)),
        }
    if op == "merge":
        b, h, _s, _d = shape
        assert cfg[0] == 1 and args[0].is_contiguous() and args[1].is_contiguous()

        def order(x):
            return transpose_grid(x, b, h)

        def dense(x):
            return dense_read(x, ["tvs", "tlogics"])

        return {
            "order": order(ir),
            "dense": dense(ir),
            "values": dense_read(ir, ["tvs"]),
            "fixed": fixed,
            "fixed_order": order(fixed),
            "fixed_dense": dense(fixed),
            "combined": order(dense(fixed)),
        }
    if op == "passing":
        n = shape[1]
        return {
            "fixed": fixed,
            "unroll": passing_unroll(ir, n, 1),
            "look2": passing_unroll(ir, n, 2),
            "look4": passing_unroll(ir, n, 4),
            "look8": passing_unroll(ir, n, 8),
            "fixed_unroll": passing_unroll(fixed, n, 1),
            "combined": passing_unroll(fixed, n, 4),
        }
    if op == "bmm":
        return {"group": grouped(ir), "fixed": fixed, "combined": grouped(fixed)}
    assert op == "wy"
    return wy(ir, fixed, shape)


def wy(ir, fixed, shape):
    b, t, h, _k, _v = shape
    assert t % 64 == 0

    def order(x):
        return transpose_grid(x, t // 64, b * h)

    def align(x):
        masks = 0
        lines = x.splitlines()
        for i, l in enumerate(lines):
            if re.match(r" +%m_t_\d+ = arith.cmpi slt, %o_t_", l):
                ty = l.split(" : ")[1].split(" loc(")[0].replace("xi64,", "xi1,")
                assert "64xi1," in ty
                lines[i] = f"    {l.split()[0]} = arith.constant dense<true> : {ty}"
                masks += 1
        assert masks
        return "\n".join(lines) + "\n"

    def prefetch(x):
        if "scf.for " in x:
            anchor = one(l for l in x.splitlines() if "ttg.async_wait %b_k_" in l)
        else:
            anchor = "%b_u = ttng.warp_group_dot"
        return move_inputs(x, ["%b_gn_"], anchor)

    return {
        "order": order(ir),
        "early": prefetch(ir),
        "masks": align(ir),
        "fixed": fixed,
        "fixed_masks": align(fixed),
        "combined": prefetch(align(fixed)),
        "ordered": order(prefetch(align(fixed))),
    }
