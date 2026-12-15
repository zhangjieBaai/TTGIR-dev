"""Schedule the unrolled, mask-preserving Chunk State pipeline from state_pass."""

import re


def only(seq):
    (v,) = seq
    return v


def rename(line, mapping):
    return re.sub(r"%\w+", lambda m: mapping.get(m[0], m[0]), line)


def parse(ir):
    # Each logical K tile has exactly four copies (X, B, dA, dt), one
    # commit and one consumer. A wait must name the same tile's commit.
    lines = ir.splitlines()
    begin = next(i for i, x in enumerate(lines) if " = ttg.local_alloc : ()" in x)
    last = only(i for i, x in enumerate(lines) if " = ttg.async_wait {" in x)
    assert all("ttg.local_dealloc " in x for x in lines[last + 1 : last + 5])
    assert "scf." not in ir and "num = 0 " in lines[last]
    warp = "ttng.warp_group_dot " in ir
    prefix = lines[:begin]
    suffix = lines[last + 5 :]
    rings = []
    views = {}
    batches = []
    consumers = []
    pending = []
    inside = False
    for line in lines[begin:last]:
        words = line.split()
        if " = ttg.local_alloc : ()" in line:
            rings.append(words[0])
        elif " = ttg.memdesc_index " in line:
            root = words[3].split("[")[0]
            views[words[0]] = (root, line.split(" -> ")[1].split(" loc(")[0])
        elif " = ttg.async_copy_global_to_local " in line:
            assert not inside
            pending.append(line)
        elif " = ttg.async_commit_group " in line:
            assert len(pending) == 4 and not inside
            assert [x.split()[0] for x in pending] == line.split("tokens ")[1].split(
                " loc("
            )[0].split(", ")
            assert [views[x.split()[4]][0] for x in pending] == rings
            batches.append(pending + [line])
            pending = []
        elif " = ttg.async_wait %" in line:
            assert not inside
            consumers.append([line])
            inside = True
        elif inside:
            consumers[-1].append(line)
            if (" = ttng.warp_group_dot_wait " if warp else " = tt.dot ") in line:
                inside = False
        else:
            # Move only pure address / predicate calculations before all copies.
            assert re.match(
                r" +%\w+ = (arith\.|tt\.(addptr|splat|broadcast|expand_dims) )", line
            ), line
            prefix.append(line)
    assert len(rings) == 4 and not inside and not pending
    assert 1 <= len(batches) == len(consumers) <= 8
    return prefix, suffix, batches, consumers, views, warp


def schedule(ir, depth, delay=False, pack=1):
    """Split ring views into disjoint SSA allocations, each live through last use."""
    out, tail, batches, consumers, views, warp = parse(ir)
    steps = len(batches)
    depth = min(depth, steps)
    assert 1 <= pack <= depth <= 8
    slots = []
    for i, (batch, body) in enumerate(zip(batches, consumers, strict=True)):
        names = {}
        alloc = []
        for j, x in enumerate(batch[:-1]):
            ptr = x.split()[4]
            root, ty = views[ptr]
            var = f"%buf_{i}_{j}"
            alloc.append(f"    {var} = ttg.local_alloc : () -> {ty}")
            names[ptr] = var
            uses = {
                v
                for line in body
                for v in re.findall(r"%\w+", line)
                if v in views and views[v][0] == root
            }
            read = only(uses)
            assert views[read][1] == ty
            names[read] = var
        token = batch[-1].split()[0]
        assert set(body[0].split("ttg.async_wait ")[1].split(" {")[0].split(", ")) == {
            token
        }
        slots.append((alloc + [rename(x, names) for x in batch[:-1]], token))
        consumers[i] = [rename(x, names) for x in body]

    issued = 0
    previous = None
    for i, body in enumerate(consumers):
        if i % pack == 0:
            # A group contains one or more complete tiles. The group at
            # the end may be shorter. Never reuse storage before the
            # matching wait and all local consumers (including async MMA).
            limit = min(steps, i + depth)
            while issued < limit:
                end = min(issued + pack, steps)
                copies = []
                for stage, _ in slots[issued:end]:
                    out.extend(stage)
                    copies.extend(x.split()[0] for x in stage if "async_copy" in x)
                out.append(
                    f"    %commit_{issued} = ttg.async_commit_group tokens "
                    + ", ".join(copies)
                )
                issued = end
            remaining = (issued - i - 1) // pack
            out.append(
                f"    %ready_{i} = ttg.async_wait %commit_{i} {{num = {remaining} : i32}}"
            )
        group = i - i % pack
        ready = {body[0].split()[0]: f"%ready_{group}"}
        compute = [rename(x, ready) for x in body[1:]]
        if delay and warp:
            assert (
                "ttng.warp_group_dot_wait " in compute[-1]
                and "ttng.warp_group_dot " in compute[-2]
                and "ttng.fence_async_shared" in compute[-3]
            )
            # Keep both input memdescs live through warp_group_dot_wait.
            # Finish the previous MMA before issuing the next dependent dot.
            out.extend(compute[:-3])
            if previous:
                out.append(previous)
            out.extend(compute[-3:-1])
            previous = compute[-1]
        else:
            out.extend(compute)
    if previous:
        out.append(previous)
    assert issued == steps
    return "\n".join(out + tail) + "\n"


def choices(ir):
    return {
        "single": schedule(ir, 1),
        "two": schedule(ir, 2),
        "three": schedule(ir, 3),
        "four": schedule(ir, 4),
        "all": schedule(ir, 8),
        "late2": schedule(ir, 2, True),
        "late3": schedule(ir, 3, True),
        "pair": schedule(ir, 4, pack=2),
    }
