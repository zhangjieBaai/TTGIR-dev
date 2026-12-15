"""SM90 offline compiler probes. No device execution."""

import json
import re
import subprocess
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent
TARGET = GPUTarget("cuda", 90, 32)
OPTIONS = {"num_warps": 4, "num_ctas": 2}


@triton.jit
def skeleton(x, tmp, out, PRELOAD: tl.constexpr):
    # IR template only. It lacks inter-CTA synchronization. Never launch this template.
    i = tl.arange(0, 256)
    a = tl.load(x + i)
    tl.store(tmp + i, a)
    v = tl.load(x + (i ^ 1), volatile=True) if PRELOAD else a
    for _ in tl.static_range(8):
        v = v * 0.99 + a
    b = tl.load(tmp + (i ^ 128), volatile=True)
    tl.store(out + i, b + v)


def build_cluster(preload, split):
    src = ASTSource(
        skeleton,
        signature=dict(x="*fp32", tmp="*fp32", out="*fp32", PRELOAD="constexpr"),
        constexprs={"PRELOAD": preload},
    )
    ir = triton.compile(src, target=TARGET, options=OPTIONS).asm["ttgir"]
    if "CGALayout = [[1]]" not in ir or ir.count("arith.xori") != 1 + int(preload):
        raise ValueError("Check CTA ownership and the exchange offset")
    lines = ir.splitlines()
    start = next(i for i, l in enumerate(lines) if "tt.store " in l) + 1
    end = max(i for i, l in enumerate(lines) if "arith.xori" in l)
    lines.insert(end if split else start, "    ttng.cluster_wait")
    lines.insert(start, "    ttng.cluster_arrive {relaxed = false}")
    mode = ("split" if split else "adjacent") + ("_mem" if preload else "")
    path = HERE / f"{mode}.ttgir"
    path.write_text("\n".join(lines) + "\n")
    result = triton.compile(str(path), target=TARGET, options=OPTIONS)
    ptx = result.asm["ptx"]
    path.with_suffix(".ptx").write_text(ptx)
    cubin = path.with_suffix(".cubin")
    cubin.write_bytes(result.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
    path.with_suffix(".sass").write_text(sass)
    p = ptx[ptx.index("barrier.cluster.arrive") : ptx.index("barrier.cluster.wait")]
    s = sass[sass.index("UCGABAR_ARV") : sass.index("UCGABAR_WAIT")]
    code = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    if not code:
        raise ValueError("Missing SASS encodings")
    return (
        dict(
            name=mode,
            PTX_FMA=p.count("fma.rn"),
            PTX_LD=p.count("ld.volatile"),
            SASS_FFMA=s.count("FFMA"),
            SASS_LDG=s.count("LDG."),
        ),
        code,
    )


if __name__ == "__main__":
    results = []
    for preload in (False, True):
        base, original = build_cluster(preload, False)
        variant, changed = build_cluster(preload, True)
        variant["same_code_as_adjacent"] = original == changed
        results.extend([base, variant])
    k = triton.compile(str(HERE / "scratch.ttgir"), target=TARGET)
    results.append(
        dict(
            name="scratch",
            bytes=k.metadata.global_scratch_size,
            alignment=k.metadata.global_scratch_align,
        )
    )
    report = json.dumps(results, indent=2)
    (HERE / "results.json").write_text(report + "\n")
    print(report)
