"""Read-only checks for a pinned Ascend K3 HIR snapshot. JSON goes to stdout."""

import argparse
import ast
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def check(cond, message):
    if not cond:
        raise ValueError(message)


def read_json(p):
    return json.loads(p.read_text())


def positions(lines, pattern):
    return [i for i, s in lines.items() if re.search(pattern, s)]


def sync_counts(lines):
    body = "\n".join(lines.values())
    flags = re.findall(r"hir.sync_block_(set|wait)\[.*?\] flag = (?:%c)?(\d+)", body)
    return dict(
        ops=Counter(
            re.findall(
                r"hir\.(set_flag|wait_flag|pipe_barrier|sync_block_set|sync_block_wait)\[",
                body,
            )
        ),
        block_flags=Counter(f"{op}_{flag}" for op, flag in flags),
    )


def check_nz():
    # The helper's logical extent bounds access to only two row groups in each view.
    seen, blocks = set(), []
    for start in (0, 32, 64, 96):
        addresses, mismatches = set(), 0
        for r in range(32):
            for k in range(128):
                inner = r // 16 * 256 + r % 16 * 16 + k % 16
                index = start * 16 + k // 16 * 2048 + inner
                parent = (
                    (k // 16 * 8 + (start + r) // 16) * 16 + (start + r) % 16
                ) * 16 + k % 16
                check(index == parent, "NZ coordinate mismatch")
                mismatches += int(start * 16 + k // 16 * 512 + inner != index)
                addresses.add(index)
        check(
            len(addresses) == 4096 and not seen.intersection(addresses), "view overlap"
        )
        seen.update(addresses)
        blocks.append(
            dict(
                row=start,
                offset=start * 16,
                unique=len(addresses),
                max_index=max(addresses),
                wrong_if_pitch_512=mismatches,
            )
        )
    check(seen == set(range(128 * 128)), "unexpected address coverage")
    return blocks


def path_trace(lines, start, end, full):
    # Scan each branch separately because the two branches reuse SSA names.
    casts, gm, cbuf, views, loaded, mma, bridges = {}, {}, {}, {}, {}, {}, []
    accum, rh, a_loads, aliases = {}, [], defaultdict(list), []
    for i in [*range(114, 124), *range(start, end + 1)]:
        s = lines[i]
        if m := re.match(r"(%\w+) = memref.cast (%\w+) ", s):
            casts[m[1]] = m[2]
        if m := re.match(
            r"(%\w+) = hivm.hir.pointer_cast\(%c(\d+)_i64\) : memref<([^,]+), #hivm.address_space<cbuf>",
            s,
        ):
            addr = int(m[2])
            cbuf[m[1]] = (addr, m[3])
            if addr in (491520, 507904) and m[3].endswith("f32"):
                aliases.append([i, addr, m[3]])
        if m := re.match(
            r"(%\w+) = memref.reinterpret_cast %arg(\d+) to offset: \[(.*?)\], sizes: \[(.*?)\]",
            s,
        ):
            gm[m[1]] = (int(m[2]), m[3], m[4])
        if m := re.match(
            r"(%\w+) = memref.reinterpret_cast (%\d+) to offset: \[(\d+)\], sizes: \[8, 8, 16, 16\]",
            s,
        ):
            check(
                "strides: [2048, 256, 16, 1]" in s and "space<cbuf>" in s, f"view {i}"
            )
            views[m[1]] = (m[2], int(m[3]), i)
        if not (m := re.match(r"func.call @(\w+)\((.*?)\)", s)):
            continue
        name, args = m[1], m[2].split(", ")
        x, y = [casts.get(arg) for arg in args[:2]]
        if name == "nd2nz_bfloat16_t" and x in gm and y in cbuf:
            if gm[x][0] in (8, 9):
                check(
                    gm[x][2] == "128, 128" and cbuf[y][1] == "8x8x16x16xbf16",
                    f"parent {i}",
                )
                loaded[y] = (gm[x][0], gm[x][1], i)
            if gm[x][0] == 11:
                a_loads[args[0]].append(i)
        if name.startswith("mma_tile_bfloat16_t_to_float_"):
            dims = [int(arg[2:]) for arg in args[3:6]]
            mma[i] = (name[-2:], dims, x, y)
            accum[args[6]] = i
            if dims == [32, 128, 32]:
                h, oh, lh = views[x]
                dh, odh, ldh = views[y]
                check(
                    oh == odh
                    and loaded[h][0] == 8
                    and loaded[dh][0] == 9
                    and loaded[h][1] == loaded[dh][1]
                    and name.endswith("_tb"),
                    f"RH pair {i}",
                )
                previous = [j for j, (_, _, _, b) in mma.items() if b in (h, dh)]
                check(len(previous) == 2, f"no parent reuse {i}")
                rh.append(
                    dict(
                        views=[lh, ldh],
                        parents=[h, dh],
                        load_lines=[loaded[h][2], loaded[dh][2]],
                        prior_mma=previous,
                        offset=oh,
                        mma=i,
                    )
                )
            for b in bridges:
                if b.get("released"):
                    continue
                if any(cbuf.get(z) == b["dst"] for z in (x, y)):
                    b["consumers"].append(i)
                    if len(b["consumers"]) == (2 if b["kind"] == "dW" else 1):
                        b["released"] = i + 1
        if (
            name == "fixpipe_nz2nd_float_to_float_4d_to_2d"
            and rh
            and accum.get(args[0]) == rh[-1]["mma"]
        ):
            check(
                gm[y][0] == 37 and gm[y][2] == "32, 32" and "xf32" in s, f"RH store {i}"
            )
            rh[-1]["gm_store"] = i
        if name == "k3_fix_to_l1_bf16":
            check(
                "xf32," in s
                and "space<cc>" in s
                and "xbf16," in s
                and "space<cbuf>" in s,
                f"fix type {i}",
            )
            addr, shape = cbuf[y]
            kind = {"8x4x16x16xbf16": "dW", "4x4x16x16xbf16": "Tza"}[shape]
            owner = [491520, 507904].index(addr)
            bridges.append(
                dict(
                    kind=kind,
                    owner=owner,
                    producer=accum[args[0]],
                    fix=i,
                    dst=cbuf[y],
                    consumers=[],
                    ready=4 + owner,
                    free=6 + owner,
                )
            )
    check(len(loaded) == 4 and len(views) == 16 and len(rh) == 8, "RH counts")
    check(
        [b["offset"] for b in rh] == [0, 512, 1024, 1536] * 2
        and all("gm_store" in b for b in rh),
        "RH tiles",
    )
    check([b["kind"] for b in bridges] == ["dW", "dW", "Tza", "Tza"], "bridge order")
    for b in bridges:
        w = 128 if b["kind"] == "dW" else 64
        check(mma[b["producer"]][:2] == ("tb", [64, w, w]), "bridge producer")
        check(
            mma[b["consumers"][0]][:2] == ("ta", [64, 64, w]), "bridge first consumer"
        )
        if w == 128:
            check(
                mma[b["consumers"][1]][:2] == ("tb", [64, 128, 64]),
                "dW second consumer",
            )
        free = f"[<PIPE_MTE1>, <PIPE_FIX>, <EVENT_ID{b['free']}>]"
        ready = f"[<PIPE_FIX>, <PIPE_MTE1>, <EVENT_ID{b['ready']}>]"
        for ln, signal in [
            (b["fix"] - 1, "wait_flag" + free),
            (b["fix"] + 1, "set_flag" + ready),
            (b["consumers"][0] - 1, "wait_flag" + ready),
            (b["released"], "set_flag" + free),
        ]:
            check(signal in lines[ln], f"bridge sync line {ln}")
    if full:
        check(sorted(map(len, a_loads.values())) == [4, 4], "AKK rereads")
    return dict(
        rh=rh,
        bridges=bridges,
        later_fp32_aliases=aliases,
        direct_AKK_loads_only=a_loads,
    )


def audit(root, dis):
    package = root / "src/kda_triton"
    folder = package / "_ir/dynamic"
    manifest = read_json(package / "_ir/manifest.json")
    catalog = read_json(root / "SOURCE_MANIFEST.json")
    files = [
        package / f
        for f in (
            "_abi.py",
            "_finalize.py",
            "_kernels/finalize.py",
            "_ir/manifest.json",
        )
    ]
    files.extend(
        root / f for f in ("docs/K3_SOURCE.md", "docs/NUMERICAL_VALIDATION.md")
    )
    files.extend(folder / f for f in manifest["dynamic"]["files"])
    hashes = {}
    for file in files:
        relative = str(file.relative_to(root))
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        check(sha == catalog[relative], f"manifest mismatch for {relative}")
        if file.parent == folder:
            check(
                sha == manifest["dynamic"]["files"][file.name],
                f"IR manifest mismatch {file.name}",
            )
        hashes[relative] = sha
    check(
        hashes["src/kda_triton/_ir/dynamic/input.mlir"]
        == "502140f217e9061fd0ba7f3e309cdeb7e3a7ca10a9b6200c2dea77ac48cc4ce2",
        "unrecognized HIR",
    )
    check(
        hashes["src/kda_triton/_kernels/finalize.py"]
        == "6594ce3be6a5f6bfeec979229b16498b0203eb5b59229b9fc2baf70430726819",
        "unrecognized source",
    )
    text = (folder / "input.mlir").read_text()
    lines = {i: s.strip() for i, s in enumerate(text.splitlines(), 1)}
    source = dict(
        enumerate((package / "_kernels/finalize.py").read_text().splitlines(), 1)
    )
    abi = ast.parse((package / "_abi.py").read_text())
    args = next(
        f.args.args
        for f in abi.body
        if isinstance(f, ast.FunctionDef) and f.name == "_dynamic_abi"
    )
    names = {
        a.arg: i
        for i, a in enumerate(args, 3)
        if a.arg
        in {
            "T",
            "H",
            "NC",
            "HSTATE",
            "DH",
            "DW",
            "TZA",
            "LOCAL",
            "DWFP",
            "TZAFP",
            "AKK",
        }
    }
    for key in ("DW", "TZA", "DWFP", "TZAFP"):
        check(
            positions(lines, rf"%arg{names[key]}\b") == [21, 2207],
            f"GM access to {key}",
        )
    body = {k: s for k, s in lines.items() if 21 < k < 2150}
    vector = {k: s for k, s in lines.items() if 2207 < k < 6529}
    cube_calls = Counter(re.findall(r"func.call @(\w+)", "\n".join(body.values())))
    helpers = Counter(re.findall(r"func.call @(k3_\w+)", text))
    check("} else {" == lines[1078] and "scf.if %30 {" == lines[164], "branch anchors")
    check("d // 32 * 1024 + d % 32 * 33" in source[298], "diagonal indices")
    check(
        "arith.muli %arg55, %dyn_groups" in lines[44]
        and "arith.divsi %arg54" in lines[25],
        "work count",
    )
    rh_vector = positions(vector, r"reinterpret_cast %arg37 .*sizes: \[128, 32\]")
    check(len(rh_vector) == 2, "RH vector consumers")
    for i in rh_vector:
        check(
            "load_gm_to_ubuf_1d_float(%cast_125, %cast_126" in lines[i + 6]
            and "gather_1d_float(%cast_126," in lines[i + 14],
            f"RH vector read {i}",
        )
    for owner in (0, 1):
        signal = f"[<PIPE_MTE1>, <PIPE_FIX>, <EVENT_ID{6+owner}>]"
        check(
            "set_flag" + signal in lines[114 + owner * 5]
            and "wait_flag" + signal in lines[2147 + owner],
            "bridge entry and exit",
        )
    disassembly = None
    if dis:
        llvm = subprocess.check_output(
            [dis, str(folder / "libdevice.bc"), "-o", "-"], text=True
        )
        disassembly = {}
        for name in ("k3_fix_to_l1_bf16", "k3_scan8", "k3_suffix_copy"):
            symbol = "_mlir_ciface_" + name
            function = re.search(
                r"^define [^\n]*@" + symbol + r"\(.*?^}", llvm, re.M | re.S
            )[0]
            disassembly[name] = Counter(
                re.findall(r"call void @llvm\.hivm\.([.\w]+)\(", function)
            )
        check(
            disassembly["k3_fix_to_l1_bf16"]["FIX.L0C.TO.L1.f322bf16"] == 1,
            "fix intrinsic",
        )
    src_hits = {
        op: positions(source, re.escape(op + "(")) for op in ("_rh_tile", "tl.dot")
    }
    for op in ("_store(DW", "_load(DW", "_store(TZA", "_load(TZA"):
        src_hits[op] = positions(source, re.escape(op + ","))
    check(len(src_hits["tl.dot"]) == 25, "dot count")
    check(
        all("allow_tf32=False" in source[i] for i in src_hits["tl.dot"]),
        "source dot precision",
    )
    delta = dict(
        RH_inputs=2 * 4 * 32 * 128 * 2, dW=2 * 64 * 128 * 2, Tza=2 * 64 * 64 * 2
    )
    return dict(
        scope="static checks only, no device execution",
        sha256=hashes,
        target=manifest["target"],
        workspace=manifest["workspace_bytes"],
        abi=names,
        hir_lines=len(lines),
        source_lines=src_hits,
        aic_calls=cube_calls,
        k3_calls=helpers,
        bitcode_static_calls=disassembly,
        rh_vector_lines=rh_vector,
        sync=dict(cube=sync_counts(body), vector=sync_counts(vector)),
        nz_address_test=check_nz(),
        full=path_trace(lines, 165, 1077, True),
        tail=path_trace(lines, 1079, 2124, False),
        modeled_GM_bytes_per_chunk_head=dict(
            avoided=delta,
            subtotal=sum(delta.values()),
            retained_RH_write=4 * 32 * 32 * 4,
            retained_RH_read=4 * 32 * 32 * 4,
            full_AKK_extra_if_JIT_loads_once=(4 - 1) * 64 * 64 * 2,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/triton_version"))
    parser.add_argument("--llvm-dis", help="Optional LLVM disassembler executable")
    opts = parser.parse_args()
    print(json.dumps(audit(opts.root, opts.llvm_dis), indent=2, ensure_ascii=False))
