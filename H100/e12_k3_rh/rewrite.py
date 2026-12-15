"""A deliberately narrow matcher for the static source.py template."""

import re


def reuse(ir, bn, which="both"):
    assert which in ("both", "h", "dh")
    # The parent x child shape and source argument identity are checked here.
    # Only use this on a freshly regenerated products kernel (bench.py checks it).
    assert ir.count("tt.func public @products(") == 1 and "scf." not in ir
    assert ir.count("tt.load ") == 4 + 2 * (bn // 32)
    assert ir.count("tt.store ") == 2 + bn // 32
    assert "ttg.local_dealloc" not in ir
    lines = ir.splitlines()
    wgmma = ir.count("ttng.warp_group_dot ") == 2
    sides = {"h": ("hh", "lhs"), "dh": ("gg", "rhs")}
    for side, (name, child) in sides.items():
        if which not in ("both", side):
            continue
        parents = [
            i
            for i, line in enumerate(lines)
            if re.search(rf"%{name}(_\d+)? = tt.load ", line)
        ]
        assert len(parents) == 1
        p = parents[0]
        parent = lines[p].split()[0]
        assert f"tensor<{bn}x128x!tt.ptr<bf16>" in lines[p]
        assert f"tt.splat %{side} " in ir
        if wgmma:
            alloc = next(
                line for line in lines if "ttg.local_alloc " + parent + " :" in line
            )
            shared = alloc.split()[0]
            desc = alloc.split(" -> ")[1].split(" loc(")[0]
        else:
            # SM80-style dots have no explicit shared operand for H/dH.
            # Materialize it once, then feed both dots from that allocation.
            assert "#shared = #ttg.swizzled_shared<" in ir
            desc = f"!ttg.memdesc<{bn}x128xbf16, #shared, #smem>"
            shared = "%cached_" + side
            src_ty = (
                lines[p]
                .split(" : ")[1]
                .split(" loc(")[0]
                .replace("!tt.ptr<bf16>", "bf16")
            )
            convert = next(
                i
                for i, l in enumerate(lines)
                if "ttg.convert_layout " + parent + " :" in l
            )
            target = lines[convert].split(" -> ")[1]
            lines[convert] = (
                f"    {lines[convert].split()[0]} = ttg.local_load {shared} : {desc} -> {target}"
            )
            lines.insert(
                p + 1, f"    {shared} = ttg.local_alloc {parent} : ({src_ty}) -> {desc}"
            )
        assert desc == f"!ttg.memdesc<{bn}x128xbf16, #shared, #smem>"
        view_desc = desc.replace(f"<{bn}x128x", "<32x128x")
        if bn != 32:
            view_desc = view_desc[:-1] + f", {bn}x128>"
        children = [
            i
            for i, line in enumerate(lines)
            if re.search(rf"%{child}(_\d+)? = tt.load ", line)
        ]
        assert len(children) == bn // 32
        for t, i in reversed(list(enumerate(children))):
            assert "32x128x!tt.ptr<bf16>" in lines[i]
            val = lines[i].split()[0]
            view = f"%{side}view{t}"
            if side == "h":
                alloc = next(
                    j
                    for j, l in enumerate(lines)
                    if "ttg.local_alloc " + val + " :" in l
                )
                handle = lines[alloc].split()[0]
                read = next(
                    j
                    for j, l in enumerate(lines)
                    if "ttg.local_load " + handle + " :" in l
                )
                load = lines[read].split()[0]
                target = lines[read].split(" -> ")[1]
                lines[read] = (
                    f"    {load} = ttg.local_load {view} : {view_desc} -> {target}"
                )
                lines[alloc] = ""
            else:
                convert = next(
                    j
                    for j, l in enumerate(lines)
                    if "ttg.convert_layout " + val + " :" in l
                )
                target = lines[convert].split(" -> ")[1]
                load = lines[convert].split()[0]
                lines[convert] = (
                    f"    {load} = ttg.local_load {view} : {view_desc} -> {target}"
                )
            lines[i] = (
                f"    {view} = ttg.memdesc_subslice {shared}[{t*32}, 0] : {desc} -> {view_desc}"
            )
    return "\n".join(line for line in lines if line) + "\n"
