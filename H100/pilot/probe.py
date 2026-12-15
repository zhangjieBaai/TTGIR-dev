"""Offline SM90 probe for a four-row RMSNorm tile. No GPU launch."""

import json
import re
import subprocess
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def rms4(x, w, y):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 1024)
    offsets = row[:, None] * 1024 + col[None, :]
    a = tl.load(x + offsets).to(tl.float32)
    scale = tl.rsqrt(tl.sum(a * a, axis=1) / 1024 + 1e-6)
    weight = tl.load(w + col).to(tl.float32)
    tl.store(y + offsets, a * scale[:, None] * weight[None, :])


TARGET = GPUTarget("cuda", 90, 32)
OPTIONS = {"num_warps": 4, "num_stages": 3}
OUT = Path(__file__).resolve().parent / "out"


def source():
    src = ASTSource(
        rms4,
        signature={k: "*bf16" for k in ("x", "w", "y")},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    return triton.compile(src, target=TARGET, options=OPTIONS)


def rewrite(ir, rows, direct):
    before = "warpsPerCTA = [1, 4]"
    if ir.count(before) != 1 or rows not in (1, 2, 4):
        raise ValueError("Expected a single 4-warp 2D layout")
    ir = ir.replace(before, f"warpsPerCTA = [{rows}, {4 // rows}]")
    if direct:
        # Infer the weight layout from the destination of its only conversion.
        conversions = [line for line in ir.splitlines() if "ttg.convert_layout" in line]
        if len(conversions) != 1:
            raise ValueError("Expected a single conversion")
        conv = conversions[0]
        dst, _, _, src = conv.split()[:4]
        layout = "#ttg.slice<{dim = 0, parent = #blocked}>"
        if "#blocked1>" not in conv or f"-> tensor<1024xbf16, {layout}>" not in conv:
            raise ValueError("Unexpected weight layout")
        ir = ir.replace(conv + "\n", "").replace(dst + " ", src + " ")
        ir = re.sub(r"^#blocked1 = .*\n", "", ir, flags=re.M).replace(
            "#blocked1>", layout + ">"
        )
    return ir


def record(name, kernel):
    cubin = OUT / f"{name}.cubin"
    cubin.write_bytes(kernel.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
    (OUT / f"{name}.sass").write_text(sass)
    # Compare encoded instructions, ignoring file paths, symbols and debug info.
    machine = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    if not machine:
        raise ValueError("No instruction encodings found")
    counts = {
        op: len(re.findall(r"\b" + op + r"\b", sass))
        for op in ("BAR", "SHFL", "LDS", "STS", "LDG")
    }
    return {"name": name, "shared_bytes": kernel.metadata.shared, **counts}, machine


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    k = source()
    ir = k.asm["ttgir"]
    base, expected = record("source", k)
    results = [base]
    for rows in (1, 2, 4):
        for direct in (False, True):
            name = f"w{rows}x{4//rows}_" + ("direct" if direct else "convert")
            path = OUT / f"{name}.ttgir"
            path.write_text(rewrite(ir, rows, direct))
            candidate = triton.compile(str(path), target=TARGET, options=OPTIONS)
            row, machine = record(name, candidate)
            row["same_code_as_source"] = machine == expected
            if rows == 1 and not direct and machine != expected:
                raise RuntimeError("Unmodified TTGIR replay changed machine code")
            results.append(row)
    report = json.dumps(results, indent=2)
    (OUT / "summary.json").write_text(report + "\n")
    print(report)
