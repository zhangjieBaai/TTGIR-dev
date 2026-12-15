"""Follow-up limited to the selected 128-row, 8-warp parent."""

import re


def pipelined(text, overlap):
    assert text.count("tt.load ") == 4 and text.count("ttg.memdesc_subslice") == 8
    assert text.count("ttg.local_alloc") == 4 and text.count("ttng.warp_group_dot") == 2
    assert (
        '"ttg.num-warps" = 8' in text
        and "#blocked1 = #ttg.blocked<{sizePerThread = [1, 8]" in text
    )
    # inputs are read-only and disjoint from outputs. Issue H and DS before
    # first MMA. This increases the lifetime of their shared allocations.
    text = text.replace("#smem>", "#smem, mutable>").replace(
        "#smem, 128x128>", "#smem, mutable, 128x128>"
    )
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if "    %hh = tt.splat %h " in l)
    a, b = [i for i, l in enumerate(lines) if "tle.wgmma_shared_operand_fence" in l]
    late = lines[start:b]
    assert len(late) == 9 and "    %dx_54 = ttg.local_alloc " in late[-1]
    lines = lines[:a] + late + lines[a:start] + lines[b:]
    new = []
    copy = 0
    fence = 0
    for i, line in enumerate(lines):
        if " = tt.load " in line:
            ptr = line.split()[3]
            ty = line.split(" : ")[1].split(" loc(")[0]
            assert "x!tt.ptr<bf16>, #blocked1>" in ty
            alloc = lines[i + 1]
            assert f"ttg.local_alloc {line.split()[0]} :" in alloc
            desc = alloc.split(" -> ")[1].split(" loc(")[0]
            mem = alloc.split()[0]
            new.extend(
                [
                    f"    {mem} = ttg.local_alloc : () -> {desc}",
                    f"    %token{copy} = ttg.async_copy_global_to_local {ptr}, {mem} "
                    f'{{contiguity = 8 : i32}} : {ty} -> {desc.removeprefix("!ttg.memdesc")}',
                    f"    %group{copy} = ttg.async_commit_group tokens %token{copy}",
                ]
            )
            copy += 1
            continue
        if "ttg.local_alloc " in line:
            continue
        if "tle.wgmma_shared_operand_fence" in line:
            assert copy == 4
            if overlap or fence == 0:
                groups = range(fence * 2, fence * 2 + 2) if overlap else range(4)
                tokens = ", ".join(f"%group{j}" for j in groups)
                remains = 2 if overlap and fence == 0 else 0
                new.extend(
                    [
                        f"    %wait{fence} = ttg.async_wait {tokens} {{num = {remains} : i32}}",
                        "    gpu.barrier",
                    ]
                )
            fence += 1
        new.append(line)
    assert fence == 2
    return "\n".join(new) + "\n"


if __name__ == "__main__":
    import triton

    from source import ROOT, SM90

    for wait in (False, True):
        parent = ROOT / "artifacts" / "both_128_8_0.ttgir"
        path = parent.with_name(("overlap" if wait else "bulk") + "_128_8_0.ttgir")
        path.write_text(pipelined(parent.read_text(), wait))
        k = triton.compile(
            str(path), target=SM90, options=dict(num_warps=8, num_stages=1)
        )
        print(
            k.metadata.shared,
            re.findall(r"cp.async.wait_group\s+[0-9]+;", k.asm["ptx"]),
            k.asm["ptx"].count("cp.async.cg."),
        )
