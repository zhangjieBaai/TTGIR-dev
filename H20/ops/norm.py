"""Exploit single-tile rows and schedule independent affine parameters early."""

import re

from transforms import one, specialize


def fuse(ir, n):
    # Each of the three loops executes once. Keep the first masked load and
    # the order of both reductions, including their initial +0 accumulators.
    assert n > 0 and not n & (n - 1)
    lines = ir.splitlines()
    loops = [i for i, x in enumerate(lines) if "scf.for " in x]
    assert len(loops) == 3
    first, second, third = loops
    assert all(f" = %c0_i32 to %N step %c{n}_i32 " in lines[i] for i in loops)
    a, b, c = [
        next(j for j in range(i + 1, len(lines)) if lines[j].startswith("    }"))
        for i in loops
    ]
    assert (a - first, b - second, c - third) == (9, 12, 20), (
        a - first,
        b - second,
        c - third,
    )
    assert "tt.splat %N " in lines[first - 2]
    assert "tt.load " in lines[first + 5] and "arith.extf " in lines[first + 6]
    mask = lines[first + 3].split()[0]
    value = lines[first + 6].split()[0]
    new = lines[:first] + [
        lines[first + 3].replace(lines[first + 2].split()[0] + ",", "%cols,"),
        lines[first + 4].replace(lines[first + 2].split()[0], " %cols"),
        *lines[first + 5 : first + 7],
    ]

    def accumulate(head, stop):
        initial = lines[head].split("iter_args(")[1].split(")")[0].split(" = ")
        line = lines[stop - 2]
        assert "arith.addf" in line and lines[stop - 1].split()[1] == line.split()[0]
        return line.replace(initial[0] + ",", initial[1] + ",").replace(
            line.split()[0], lines[head].split()[0]
        )

    new += [accumulate(first, a), *lines[a + 1 : second]]
    assert "arith.subf " in lines[second + 7]
    centered = lines[second + 7].split()[0]
    new += [
        lines[second + 7].replace(lines[second + 6].split()[0] + ",", value + ","),
        lines[second + 8].replace(lines[second + 3].split()[0] + ",", mask + ","),
        lines[second + 9],
        accumulate(second, b),
        *lines[b + 1 : third],
    ]
    # X, W, B, Y, Mean and Rstd are separate buffers. Reuse the centered X
    # from the variance loop. Drop the normalized loop's redundant X load.
    assert "arith.subf " in lines[third + 11] and "arith.mulf" in lines[third + 12]
    env = {
        lines[third + 2].split()[0]: "%cols",
        "%mask": mask,
        lines[third + 11].split()[0]: centered,
    }
    for line in lines[third + 4 : third + 8] + lines[third + 12 : c]:
        new.append(re.sub(r"%\w+", lambda m: env.get(m[0], m[0]), line))
    new += lines[c + 1 :]
    return "\n".join(new) + "\n"


def prefetch(ir):
    lines = ir.splitlines()
    anchor = one(i for i, x in enumerate(lines) if '%mean = "tt.reduce"' in x)
    lifted = []
    for name in ("w", "b"):
        defs = [
            i
            for i, x in enumerate(lines)
            if re.match(rf" +%{name}(?:_\d+)? = (?:tt.splat |tt.addptr |tt.load )", x)
        ]
        assert len(defs) == 3 and min(defs) > anchor
        lifted += defs
    return (
        "\n".join(
            lines[:anchor]
            + [lines[i] for i in lifted]
            + [x for i, x in enumerate(lines[anchor:], anchor) if i not in lifted]
        )
        + "\n"
    )


def norms(op, ir, sig, args, shape):
    assert op in ("ln", "ln1")
    values = dict(zip(sig, args, strict=True))
    n = values["BLOCK_SIZE" if op == "ln" else "BLOCK_N"]
    assert 0 < values["N"] == shape[1] <= n
    main = fuse(ir, n) if op == "ln" else ir
    fixed = specialize(main, sig, args)
    return {
        "fixed": specialize(ir, sig, args),
        "early": prefetch(main),
        "combined": prefetch(fixed),
        **({"fuse": main, "fixed_fuse": fixed} if op == "ln" else {}),
    }
