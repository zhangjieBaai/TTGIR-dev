"""Local store-to-load forwarding on the fixed TZA -> DAK graph."""

import re


def forward(ir, pair):
    lines = ir.splitlines()
    convs = {
        line.split()[0]: line
        for line in lines
        if "ttg.convert_layout " in line and "64x64xbf16," in line
    }
    stores = [line for line in lines if "tt.store " in line and "ptr<bf16>" in line]
    assert len(stores) == pair and ir.count("gpu.barrier") == 1
    assert ir.count("arith.truncf") == pair
    for store in stores:
        _, ptr, value = store.strip().split()[:3]
        ptr = ptr.rstrip(",")
        conv = convs[value]
        orig = conv.split()[3]
        typ = conv.partition(" : ")[2].partition(" -> ")[0]
        assert any(f"{orig} = arith.truncf " in item for item in lines)
        (load,) = [line for line in lines if f" = tt.load {ptr} :" in line]
        assert lines.index(store) < lines.index(load)
        loaded = load.split()[0]
        (alloc,) = [line for line in lines if f"= ttg.local_alloc {loaded} :" in line]
        assert sum(f" {loaded} " in line for line in lines) == 2
        updated = (
            alloc.partition("ttg.local_alloc")[0]
            + f"ttg.local_alloc {orig} : ({typ}) -> "
            + alloc.partition(" -> ")[2]
        )
        ir = ir.replace(alloc, updated)
        for removed in (conv, store, load):
            ir = ir.replace(removed + "\n", "")
    ir = re.sub(r"^ +gpu.barrier[^\n]*\n", "", ir, flags=re.M)
    assert ir.count("tt.store ") == pair and ir.count("tt.load ") == 2 * pair
    return ir


def epilogue(ir, pair):
    out = [
        line
        for line in ir.splitlines()
        if "ttg.convert_layout " in line
        and "xf32, #mma>" in line
        and "xf32, #blocked" in line
    ]
    assert len(out) == pair
    for line in out:
        dest, _, _, src = line.split()[:4]
        layout = re.search(r"xf32, (#blocked\d*)>", line)[1]
        assert not any(
            layout + ">" in row and "tt.load " in row for row in ir.splitlines()
        )
        ir = ir.replace(line + "\n", "").replace(", " + dest + " :", ", " + src + " :")
        ir = ir.replace(layout + ">", "#mma>").replace(layout + "}", "#mma}")
    return ir


def variants(ir, pair):
    stay = forward(ir, pair)
    return {"replay": ir, "stay": stay, "direct": epilogue(stay, pair)}
