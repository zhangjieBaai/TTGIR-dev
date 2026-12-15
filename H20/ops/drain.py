"""Strip useless pipeline fill/drain instructions on fully tiled short reductions."""

import re

from transforms import grouped, one, specialize


def expand(ir, steps, stride, trim, full, predicate=None):
    # One commit per logical tile. At iteration i, the number of committed
    # tiles newer than i is min(depth-1, steps-1-i) after dropping dead copies.
    lines = grouped(ir).splitlines()
    begin = one(i for i, x in enumerate(lines) if " = scf.for " in x)
    stop = one(i for i, x in enumerate(lines) if "scf.yield " in x)
    head = lines[begin]
    assert " = %c0_i32 to " in head and f" step %c{stride}_i32 iter_args(" in head
    var = head.split("scf.for ")[1].split()[0]
    result = head.split(":")[0].strip()
    initial = head.split("iter_args(")[1].split(") ->")[0]
    carry = dict(x.split(" = ") for x in initial.split(", "))
    values = lines[stop].split("scf.yield ")[1].split(" : ")[0].split(", ")
    assert len(values) == len(carry)
    body = lines[begin + 1 : stop]
    assert sum("ttg.async_commit_group" in l for l in body) == 1
    assert not any("scf." in x for x in body)
    prologue = lines[:begin]
    depth = sum("ttg.async_commit_group" in l for l in prologue)
    assert 1 <= depth <= 4
    wait = one(l for l in body if "ttg.async_wait %" in l)
    assert f"num = {depth - 1} : i32" in wait

    def emit_tile(sub, extra, start):
        count = 0
        filtered = []
        for x in sub:
            if "ttg.async_copy_global_to_local" in x:
                if trim and count >= extra:
                    continue
                if full or (predicate is not None and predicate(start + count, x)):
                    assert trim
                    x, n = re.subn(r" mask %\w+ other %\w+", "", x)
                    assert n == 1
            if "ttg.async_commit_group" in x:
                count += 1
                if trim and count > extra:
                    continue
            filtered.append(x)
        return filtered

    code = emit_tile(prologue, steps, 0)
    for j in range(steps):
        names = carry.copy()
        names[var] = f"%counter_{j}"
        code.append(f"    %counter_{j} = arith.constant {j * stride} : i32")
        for l in body:
            m = re.match(r" +(%\w+)(?::\d+)? = ", l)
            assert m or "ttng.fence_async_shared" in l, l
            if m:
                names[m[1]] = f"%step{j}_{m[1][1:]}"

        def subst(line, names=names):
            return re.sub(r"%\w+", lambda token: names.get(token[0], token[0]), line)

        for x in emit_tile(body, int(j + depth < steps), j + depth):
            x = subst(x)
            if trim and "ttg.async_wait %" in x:
                x = re.sub(r"num = \d+", f"num = {min(depth - 1, steps - 1 - j)}", x)
            code.append(x)
        carry = {k: subst(v) for k, v in zip(carry, values, strict=True)}
    final = next(iter(carry.values()))
    tail = "\n".join(lines[stop + 2 :]).replace(result + "#0", final)
    assert result + "#" not in tail
    code.append(tail)
    new = "\n".join(code) + "\n"
    if trim:
        assert new.count("ttg.async_commit_group ") == steps
    return new


def reductions(op, ir, sig, args, shape, cfg):
    bm, bn, bk = cfg[:3]
    if op == "bmm":
        _b, t, _g, k, c = shape
        m = n = c
        stride = 1
    else:
        assert op == "state"
        _b, t, _h, _g, m, n, c = shape
        k = c
        stride = bk
    assert t % c == m % bm == n % bn == k % bk == 0
    steps = k // bk
    assert steps in (2, 4, 8)
    spec = specialize(ir, sig, args)

    def transform(x, trim=True, full=False):
        return expand(x, steps, stride, trim, full)

    return {
        "group": grouped(ir),
        "unroll": transform(ir, False),
        "drain": transform(ir),
        "dense": transform(ir, True, True),
        "fixed_group": grouped(spec),
        "fixed_drain": transform(spec),
        "combined": transform(spec, True, True),
    }


def partial_reductions(op, ir, sig, args, shape, cfg):
    """Allow odd trip counts and incomplete M/N/K tiles, still requiring whole chunks."""
    bm, bn, bk = cfg[:3]
    if op == "bmm":
        _b, t, _g, k, c = shape
        m = n = c
        stride = 1
        axes = {"a": m % bm == 0, "b": n % bn == 0}
    else:
        assert op == "state"
        _b, t, _h, _g, m, n, c = shape
        k = c
        stride = bk
        axes = {"x": m % bm == 0, "b": n % bn == 0, "dt_k": True, "dA_cs_k": True}
    assert t % c == 0
    steps = (k + bk - 1) // bk
    assert 1 <= steps <= 8

    def safe(index, line):
        # Index is the issuing tile's logical K index, including prologue copies.
        name = re.fullmatch(r"%(.+)_\d+", line.split()[0])[1]
        assert name in axes and 0 <= index < steps
        return (index + 1) * bk <= k and axes[name]

    def rewrite(code, partial):
        return expand(code, steps, stride, True, False, safe if partial else None)

    fixed = specialize(ir, sig, args)
    return {
        "drain": rewrite(ir, False),
        "interior": rewrite(ir, True),
        "fixed_drain": rewrite(fixed, False),
        "fixed_interior": rewrite(fixed, True),
    }
