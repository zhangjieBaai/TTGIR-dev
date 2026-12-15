"""Bypass the raw B shared copy, or group two dot products behind one wait."""

import re

from .reorder import only, schedule


def register_b(ir, depth, lead):
    lines = schedule(ir, depth).splitlines()
    keep = []
    direct = []
    removed = set()
    for line in lines:
        # Only the raw B input, never the scaled WGMMA operand.
        if re.match(r" +%buf_\d+_1 = ttg.local_alloc", line):
            continue
        if " = ttg.async_copy_global_to_local " in line and re.search(
            r", %buf_\d+_1 ", line
        ):
            token = line.split()[0]
            j = len(direct)
            slot = f"%buf_{j}_1"
            assert line.split()[4] == slot
            load = only(x for x in lines if " = ttg.local_load " + slot + " " in x)
            ty = line.split(" : tensor<")[1].split("> -> ")[0]
            assert "tensor<" + ty.replace("!tt.ptr<bf16>", "bf16") + ">" in load
            args = line.split()[3][:-1]
            if " mask " in line:
                mask = line.split(" mask ")[1].split()
                assert mask[1] == "other"
                args += ", " + mask[0] + ", " + mask[2]
            direct.append(f"    {load.split()[0]} = tt.load {args} : tensor<{ty}>")
            removed.add(token)
            continue
        if " = ttg.local_load " in line and re.search(r" %buf_\d+_1 ", line):
            continue
        if "ttg.async_commit_group" in line:
            line = (
                line.replace(", " + line.split(", ")[1] + ",", ",")
                if line.split(", ")[1] in removed
                else line
            )
            assert line.count(",") == 2
        keep.append(line)
    assert len(removed) == len(direct)
    # All address generation precedes the new pipeline. Issue a register
    # read just before its own wait, or one/two logical iterations earlier.
    out = []
    issued = 0
    for line in keep:
        if " = ttg.async_wait %" in line:
            i = int(line.split()[0].split("_")[1])
            end = min(len(direct), i + lead + 1)
            out.extend(direct[issued:end])
            issued = end
        out.append(line)
    assert issued == len(direct)
    return "\n".join(out) + "\n"


def coupled(ir, depth):
    # Two dependent dots keep the original accumulator order. Both X and
    # scaled B descriptors must be explicit operands of the final wait.
    lines = schedule(ir, depth, pack=2).splitlines()
    out = []
    pair = []
    for line in lines:
        if "ttng.fence_async_shared" in line:
            continue
        if " = ttng.warp_group_dot " in line:
            pair.append([line])
            continue
        if " = ttng.warp_group_dot_wait " in line:
            pair[-1].append(line)
            if len(pair) == 2:
                (a, wa), (b, wb) = pair
                out.append("    ttng.fence_async_shared {bCluster = false}")
                out.append(a)
                prev = wa.split(":3")[0].strip() + "#0"
                assert prev in b and "isAsync = true" in a and "isAsync = true" in b
                out.append(b.replace(prev, a.split()[0]))
                # Preserve the second wait's #0 accumulator name, and add
                # the first dot's two descriptors and their exact types.
                operands = wa.split(" : ")[0].split(", ")[1:3]
                extra = operands[0] + ", " + operands[1].split(" {")[0]
                types = wa.split(" : tensor<")[1].split(">, ", 1)[1].split(" loc(")[0]
                assert types.count("!ttg.memdesc") == 2
                out.append(
                    wb.replace(":3 =", ":5 =")
                    .replace(" {pendings", ", " + extra + " {pendings")
                    .replace(" loc(", ", " + types + " loc(")
                )
                pair = []
            continue
        if pair and (
            "ttg.local_dealloc " in line
            or "tt.store " in line
            or " = arith.muli %pid_b" in line
        ):
            assert len(pair) == 1
            out.append("    ttng.fence_async_shared {bCluster = false}")
            out.extend(pair[0])
            pair = []
        out.append(line)
    assert not pair
    return "\n".join(out) + "\n"


def variants(ir):
    # No async WGMMA on the two-warp path. Keep its regular paired schedule.
    return {
        "b0": register_b(ir, 3, 0),
        "b1": register_b(ir, 3, 1),
        "b2": register_b(ir, 3, 2),
        "b4": register_b(ir, 4, 2),
        "chain": coupled(ir, 4),
        "chain2": coupled(ir, 2),
    }
