"""Local rewrites for a frozen FLA KDA BT=64 kernel. No edits to upstream."""

import re


def swizzle(ir):
    a = "#ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>"
    b = "#ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>"
    parent = next(
        line for line in ir.splitlines() if "%b_Aqk = ttg.local_alloc :" in line
    )
    sh = re.search(r"64x64xbf16, (#shared\d*)", parent).group(1)
    assert sh + " = " + a in ir
    assert all("Aqk" in line for line in ir.splitlines() if sh + "," in line)
    return ir.replace(sh + " = " + a, sh + " = " + b)


def mask(ir):
    # Async copies zero-fill missing rows, so another per-row mask is redundant.
    # Construct the triangular predicate in the final dot operand layout.
    assert ir.count("scf.for ") == 1 and "chunk_kda_fwd_kernel_h_o" in ir
    lines = ir.splitlines()
    (src,) = [x for x in lines if "ttg.local_load %b_Aqk" in x and "token" in x]
    (dst,) = [x for x in lines if "ttg.local_load %b_Aqk" in x and "token" not in x]
    idx = lines.index(src)
    assert " = arith.andi " in lines[idx + 1] and "%m_A" in lines[idx + 1]
    assert (
        " = arith.select " in lines[idx + 2] and src.split()[0] + "," in lines[idx + 2]
    )
    assert (
        " = ttg.local_alloc " in lines[idx + 3]
        and lines[idx + 3].split()[0] + " :" in dst
    )
    copies = [x for x in lines if "ttg.async_copy_global_to_local %p_Aqk" in x]
    assert len(copies) >= 2
    for line in copies:
        zero = re.search(r" mask %\w+ other (%\w+)", line).group(1)
        assert zero + " = arith.constant dense<0.000000e+00> : tensor<64x64xbf16" in ir
    dot = "#ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>"
    assert dot in dst
    body = []
    for name, axis, shape in [("i", 1, "64x1"), ("j", 0, "1x64")]:
        sl = f"tensor<64xi32, #ttg.slice<{{dim = {axis}, parent = {dot}}}>>"
        body.extend(
            [
                f"    %tri_{name} = tt.make_range {{end = 64 : i32, start = 0 : i32}} : {sl}",
                f"    %tri_{name}_v = tt.expand_dims %tri_{name} {{axis = {axis} : i32}} : {sl} "
                f"-> tensor<{shape}xi32, {dot}>",
                f"    %tri_{name}_mat = tt.broadcast %tri_{name}_v : tensor<{shape}xi32, {dot}> "
                f"-> tensor<64x64xi32, {dot}>",
            ]
        )
    body.extend(
        [
            f"    %tri_keep = arith.cmpi sge, %tri_i_mat, %tri_j_mat : tensor<64x64xi32, {dot}>",
            f"    %tri_zero = arith.constant dense<0.000000e+00> : tensor<64x64xbf16, {dot}>",
        ]
    )
    lines[idx] = src.split(" -> ")[0] + f" -> tensor<64x64xbf16, {dot}>"
    lines[lines.index(dst)] = (
        f"      {dst.split()[0]} = arith.select %tri_keep, {src.split()[0]}, %tri_zero : "
        f"tensor<64x64xi1, {dot}>, tensor<64x64xbf16, {dot}>"
    )
    del lines[idx + 1 : idx + 4]
    pos = next(i for i, x in enumerate(lines) if "scf.for " in x)
    lines[pos:pos] = body
    return "\n".join(lines) + "\n"


def group(ir):
    # All five (K=64) or eight (K=128) copies for a chunk are consumed after
    # the same wait, in the same order, before the shared stage is recycled.
    lines = ir.splitlines()
    width = (
        next(x for x in lines if "ttg.async_wait %" in x).split("{")[0].count(",") + 1
    )
    assert width in (5, 8) and ir.count("ttg.async_wait ") == 2
    copies = [i for i, x in enumerate(lines) if "ttg.async_commit_group " in x]
    assert len(copies) % width == 0 and ir.count(
        "ttg.async_copy_global_to_local"
    ) == len(copies)
    repl = {}
    for i in range(0, len(copies), width):
        ix = copies[i : i + width]
        assert all("ttg.async_copy_global_to_local" in lines[j - 1] for j in ix)
        assert not any(
            "scf." in x or "ttg.async_wait" in x for x in lines[ix[0] : ix[-1]]
        )
        names = [lines[j].split()[0] for j in ix]
        tokens = [lines[j].split()[4] for j in ix]
        for j, name in zip(ix[:-1], names[:-1]):
            repl[name] = names[-1]
            lines[j] = ""
        lines[ix[-1]] = lines[ix[-1]].replace(tokens[-1], ", ".join(tokens))

    def wait(m):
        n = int(m.group(2))
        assert n % width == 0
        return m.group(1) + str(n // width)

    text = "\n".join(x for x in lines if x) + "\n"
    text = re.sub(r"(ttg\.async_wait [^\n]*?num = )(\d+)", wait, text)
    return re.sub(r"%\w+", lambda m: repl.get(m.group(), m.group()), text)


def variants(ir):
    return dict(
        replay=ir,
        swizzle=swizzle(ir),
        group=group(ir),
        tri=mask(swizzle(ir)),
        both=group(mask(swizzle(ir))),
    )


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    from kernel import recompile

    p = Path(sys.argv[1])
    cfg = json.loads((p / "selection.json").read_text())["config"]
    for key, code in variants((p / "parent.ttgir").read_text()).items():
        path = p / (key + ".ttgir")
        path.write_text(code)
        k = recompile(path, cfg)
        print(
            key,
            k.metadata.shared,
            k.asm["ptx"].count("cp.async.commit_group"),
            flush=True,
        )
