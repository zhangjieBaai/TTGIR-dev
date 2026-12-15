"""Move copy issue or MMA waits without replacing the original ring storage."""

import re

from .reorder import only


def shift(ir, point):
    lines = ir.splitlines()
    steps = [i for i, x in enumerate(lines) if re.match(r"    %counter_\d+ = ", x)]
    last = only(i for i, x in enumerate(lines) if "ttg.async_wait {" in x)
    warp = "ttng.warp_group_dot_wait" in ir
    depth = sum("ttg.async_commit_group" in x for x in lines[: steps[0]])
    alloc = [
        int(re.search(r"memdesc<(\d+)x", x)[1])
        for x in lines
        if "ttg.local_alloc : ()" in x
    ]
    # The extra X slot allows issue of tile i+depth while tile i is in
    # flight. The other operands have already been read into registers.
    assert len(alloc) == 4 and alloc[0] >= depth + int(warp) and min(alloc[1:]) >= depth
    out = lines[: steps[0]]
    wait = None
    for j, (start, end) in enumerate(zip(steps, [*steps[1:], last], strict=True)):
        tile = lines[start:end]
        scale = only(i for i, x in enumerate(tile) if " = arith.subf %scale," in x)
        store = only(i for i, x in enumerate(tile) if " = ttg.local_alloc %" in x)
        reads = [x for x in tile[:scale] if "ttg.local_load" in x]
        assert len(reads) == (3 if warp else 4)
        dot = only(
            i
            for i, x in enumerate(tile)
            if (" = ttng.warp_group_dot " if warp else " = tt.dot ") in x
        )
        stop = dot + 1 + int(warp)
        if point == "issue":
            # Start refilling immediately after the current tile's final
            # register load. Finish the dot before the next iteration.
            if j + depth < len(steps):
                copy = tile[stop:]
                assert (
                    "ttg.async_commit_group" in copy[-1]
                    and sum("async_copy" in x for x in copy) == 4
                )
                tile = tile[:scale] + copy + tile[scale:stop]
            out.extend(tile)
        elif not warp:
            out.extend(tile)
        else:
            assert "ttng.warp_group_dot_wait " in tile[dot + 1]
            boundary = {
                "after_copy": 0,
                "after_load": scale,
                "before_store": store,
                "before_fence": dot - 1,
            }[point]
            out.extend(tile[:boundary])
            if wait:
                out.append(wait)
            out.extend(tile[boundary : dot + 1])
            wait = tile[dot + 1]
            out.extend(tile[stop:])
    if wait:
        out.append(wait)
    return "\n".join(out + lines[last:]) + "\n"


def variants(ir):
    return {
        key: shift(ir, key)
        for key in ("issue", "after_copy", "after_load", "before_store", "before_fence")
    }
