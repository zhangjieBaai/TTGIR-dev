"""Software-pipeline independent input reads, retaining the scalar recurrence tail."""

import re

from transforms import one


def replace(text, env):
    return re.sub(r"%\w+", lambda token: env.get(token[0], token[0]), text)


def tiled(ir, group, lookahead=True):
    """Process group chunks per iteration. Keep the original loop for n % group."""
    lines = ir.splitlines()
    begin = one(i for i, x in enumerate(lines) if " = scf.for " in x)
    end = one(i for i, x in enumerate(lines) if "scf.yield " in x)
    head = lines[begin]
    assert " = %c0_i32 to %nchunks step %c1_i32 iter_args(" in head
    iv = head.split("scf.for ")[1].split()[0]
    bindings = head.split("iter_args(")[1].split(") ->")[0]
    init = dict(x.split(" = ") for x in bindings.split(", "))
    yielded = lines[end].split("scf.yield ")[1].split(" : ")[0].split(", ")
    assert len(init) == len(yielded) == 4 and group in (2, 4, 8)
    body = lines[begin + 1 : end]
    branch = one(i for i, x in enumerate(body) if "scf.if " in x)
    other = one(i for i, x in enumerate(body) if "} else {" in x)
    assert branch == 7 and "arith.cmpi slt, " + iv in body[6]
    assert "tt.store %final_states" in body[other + 1]
    assert all("tt.addptr " in l for l in body[-3:])
    assert "tt.load " in body[0] and "tt.load " in body[1]
    prefix = lines[:begin]
    prefix.extend(
        [
            f"    %width = arith.constant {group} : i32",
            "    %count = arith.divui %nchunks, %width : i32",
            "    %bound = arith.muli %count, %width : i32",
            f"    %last_in_tile = arith.constant {group - 1} : i32",
        ]
    )
    prefix.append(
        "    %bulk:4 = scf.for %tile = %c0_i32 to %bound step %width iter_args("
        + head.split("iter_args(")[1]
    )
    prefix.append("      %last_id = arith.addi %tile, %last_in_tile : i32")
    carry = {v: v for v in init}
    issue = []
    use = []
    for j in range(group):
        env = carry.copy()
        env[iv] = "%last_id"
        for l in body:
            lhs = re.match(r" +(%\w+) = ", l)
            if lhs:
                env[lhs[1]] = f"%chunk{j}_{lhs[1][1:]}"
        # Advance only the read pointers in the prefetch block. The output
        # pointer increment is independent of the old accumulator as well.
        for l in body[:2] + body[-3:]:
            issue.append(replace(l, env))
        inner = body[2:-3] if j == group - 1 else body[2:6] + body[branch + 1 : other]
        use.extend(replace(l, env) for l in inner)
        if not lookahead:
            issue.extend(use)
            use.clear()
        carry = {k: env[v] for k, v in zip(init, yielded, strict=True)}
    bulk = prefix + issue + use + [replace(lines[end], env), lines[end + 1]]
    new_bindings = ", ".join(f"{k} = %bulk#{i}" for i, k in enumerate(init))
    # Rename loop-local values for the main loop. SSA names in the original
    # loop may be numeric and referenced by location metadata.
    bulk[len(prefix) - 2 :] = [
        replace(x, {k: f"%carried_{i}" for i, k in enumerate(init)})
        for x in bulk[len(prefix) - 2 :]
    ]
    tail = head.replace(bindings, new_bindings).replace(" = %c0_i32 to", " = %bound to")
    return "\n".join(bulk + [tail] + lines[begin + 1 :]) + "\n"


def versions(ir):
    return {
        "serial4": tiled(ir, 4, False),
        "tile2": tiled(ir, 2),
        "tile4": tiled(ir, 4),
        "tile8": tiled(ir, 8),
    }
