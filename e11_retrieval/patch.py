"""Cache the common dot-product expression between the two scan loops."""

import re


def materialize(ir, n, b):
    lines = ir.splitlines()
    loops = [j for j, l in enumerate(lines) if " = scf.for " in l]
    assert len(loops) == 2 and ir.count("tt.load ") == 3 and ir.count("tt.store ") == 1
    assert ir.count("tt.func public @scan(") == 1 and ir.count("tt.get_program_id") == 1
    assert (
        n % b == 0
        and n * 4 % 128 == 0
        and f"%c{n}_i32 = arith.constant {n} : i32" in ir
    )
    one, two = loops
    for j in loops:
        assert f"= %c0_i32 to %c{n//b}_i32 step %c1_i32" in lines[j]
        assert f", %c{b}_i32 : i32" in lines[j + 1]
    first = next(j for j in range(one, two) if "arith.maxnumf" in lines[j])
    second = next(j for j in range(two, len(lines)) if "arith.cmpf oge" in lines[j])
    for j, end in [(one, first), (two, second)]:
        body = "\n".join(lines[j:end])
        assert (
            body.count("tt.load ")
            == body.count("arith.mulf ")
            == body.count('"tt.reduce"')
            == 1
        )
        assert (
            "axis = 1 : i32" in body
            and "arith.addf" in body
            and ", %score_12 :" in body
        )
    value = lines[first].split(", ")[1].split()[0]
    second_value = lines[second].split("oge, ")[1].split(",")[0]
    assert re.search(r"%score_\d+", value) and re.search(r"%again_\d+", second_value)
    ty = lines[first].split(" : ")[1].split(" loc(")[0]
    assert (
        ty == f"tensor<{b}xf32, #ttg.slice<{{dim = 1, parent = #blocked}}>>"
        and ty in lines[second]
    )
    pty = ty.replace("xf32", "x!tt.ptr<f32>")
    ity = ty.replace("xf32", "xi32")
    assert "%i = tt.make_range " in ir and f"end = {b} : i32" in ir

    def address(loop, tag):
        offset = lines[loop + 1].split()[0]
        return [
            f"      %{tag}0 = tt.splat {offset} : i32 -> {ity}",
            f"      %{tag}1 = arith.addi %{tag}0, %i : {ity}",
            f"      %{tag}2 = tt.addptr %cacheBase, %{tag}1 : {pty}, {ity}",
        ]

    # Score r is written into offset r of this CTA's own FP32 workspace.
    return (
        "\n".join(
            [
                *lines[:one],
                "    %cache = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = "
                + str(n * 4)
                + " : i32} : !tt.ptr<f32>",
                f"    %cacheBase = tt.splat %cache : !tt.ptr<f32> -> {pty}",
                *lines[one:first],
                *address(one, "wr"),
                f"      tt.store %wr2, {value} : {pty}",
                *lines[first:two],
                "    gpu.barrier",
                *lines[two : two + 2],
                *address(two, "rd"),
                f"      {second_value} = tt.load %rd2 : {pty}",
                *lines[second:],
            ]
        )
        + "\n"
    )


def vector_read(ir, b, w):
    """Only the cached scores need this 1D layout. Keep the dot-product layout intact."""
    assert b % (32 * w) == 0
    width = min(4, b // (32 * w))
    begin = ir.index("    %counts = tt.splat")
    prefix = ir[:begin]
    tail = ir[begin:]
    assert (
        tail.count("tt.load ") == 1
        and tail.count("tt.store ") == 1
        and "gpu.barrier" in tail
    )
    layout = "#ttg.slice<{dim = 1, parent = #blocked}>"
    assert "%cst_1 = arith.constant dense<0>" in prefix
    assert "iter_args(%counts_16 = %cst_1)" in tail
    tail = (
        tail.replace(layout, "#read")
        .replace("%cst_1)", "%init)")
        .replace(", %i :", ", %index :")
        .replace("%cacheBase,", "%base1,")
    )
    return (
        "#read = #ttg.blocked<{sizePerThread = ["
        + str(width)
        + "], threadsPerWarp = [32], warpsPerCTA = ["
        + str(w)
        + "], order = [0]}>\n"
        + prefix
        + f"    %base1 = tt.splat %cache : !tt.ptr<f32> -> tensor<{b}x!tt.ptr<f32>, #read>\n"
        + f"    %index = tt.make_range {{end = {b} : i32, start = 0 : i32}} : tensor<{b}xi32, #read>\n"
        + f"    %init = arith.constant dense<0> : tensor<{b}xi32, #read>\n"
        + tail
    )
