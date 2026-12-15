"""Compile TLE, ordinary Triton and post-optimized TTGIR on the same H100."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import triton
from triton.compiler import ASTSource

from kernels import exchange, paired

ROOT = Path(__file__).resolve().parent
IR = ROOT / "artifacts"


def rewrite(text, split):
    # Move only the wait across two independent, read-only coefficient loads.
    lines = text.splitlines()
    barriers = [i for i, l in enumerate(lines) if '"tle.distributed_barrier"' in l]
    stores = [i for i, l in enumerate(lines) if "tt.store " in l]
    loads = [i for i, l in enumerate(lines) if "tt.load " in l]
    if (
        len(barriers) != 1
        or len(stores) != 2
        or len(loads) != 5
        or not (
            loads[1]
            < stores[0]
            < barriers[0]
            < loads[2]
            < loads[3]
            < loads[4]
            < stores[1]
        )
        or "CGALayout = [[1]]" not in text
        or not all(
            lines[k].strip().startswith(prefix)
            for k, prefix in zip(loads[2:], ("%c_", "%s_", "%other_"))
        )
    ):
        raise ValueError(
            "Unexpected exchange IR. Check the producer and consumer offsets."
        )
    begin = barriers[0]
    lines[begin] = "    ttng.cluster_arrive {relaxed = false}"
    lines.insert(loads[3] + 1 if split else begin + 1, "    ttng.cluster_wait")
    return "\n".join(lines) + "\n"


def compile_source(fn, constants, options):
    spec = ASTSource(
        fn,
        signature={n: "constexpr" if n in constants else "*fp32" for n in fn.arg_names},
        constexprs=constants,
        attrs={(i,): [["tt.divisibility", 16]] for i in range(6)},
    )
    return triton.compile(spec, options=options)


def compile_ir(name, text, options):
    path = IR / (name + ".ttgir")
    path.write_text(text)
    return triton.compile(str(path), options=options)


def describe(name, k):
    for ext in ("ttgir", "ptx"):
        (IR / f"{name}.{ext}").write_text(k.asm[ext])
    path = IR / f"{name}.cubin"
    path.write_bytes(k.asm["cubin"])
    asm = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    (IR / f"{name}.sass").write_text(asm)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", asm)
    assert words
    windows = re.findall(r"UCGABAR_ARV(.*?)UCGABAR_WAIT", asm, re.S)
    k[(1, 1, 1)]
    return dict(
        regs=k.n_regs,
        spills=k.n_spills,
        shared=k.metadata.shared,
        windows_ldg=[w.count("LDG.") for w in windows],
        barriers=len(windows),
        code=hashlib.sha256("".join(words).encode()).hexdigest(),
    )


def build():
    IR.mkdir(exist_ok=True)
    kernels = {}
    for vol, tag in [(False, "normal"), (True, "volatile")]:
        for warps in (1, 4):
            key = f"{tag}_w{warps}_"
            options = dict(num_warps=warps, num_ctas=2)
            for idx, mode in enumerate(("source", "two_calls", "late")):
                kernels[key + mode] = compile_source(
                    exchange, dict(VOL=vol, KIND=idx), options
                )
            text = kernels[key + "source"].asm["ttgir"]
            for mode, ir in [
                ("replay", text),
                ("adjacent", rewrite(text, False)),
                ("split", rewrite(text, True)),
            ]:
                kernels[key + mode] = compile_ir(key + mode, ir, options)
    for rows, warps in [(1, 1), (1, 4), (2, 2), (4, 4), (8, 4)]:
        kernels[f"paired_r{rows}_w{warps}"] = compile_source(
            paired, dict(ROWS=rows), dict(num_warps=warps, num_ctas=1)
        )
    meta = {name: describe(name, k) for name, k in kernels.items()}
    for name, m in meta.items():
        if name.endswith("source"):
            assert meta[name.replace("source", "replay")]["code"] == m["code"]
        if not name.startswith("paired"):
            assert m["barriers"] == (2 if name.endswith("two_calls") else 1), (name, m)
    (IR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return kernels, meta


def runner(k, grid):
    launch = k[(grid, 1, 1)]
    constants = getattr(k.src, "constants", {})
    tail = [constants[key] for key in sorted(constants)]
    return lambda *args: launch(*args, *tail)


if __name__ == "__main__":
    import torch

    kernels, meta = build()
    for name, m in meta.items():
        print(name, m["code"][:7], m["windows_ldg"], m["regs"])
    # Smoke test one cluster before increasing the grid.
    for name, k in kernels.items():
        if name.startswith("paired"):
            continue
        x = torch.arange(256, device="cuda", dtype=torch.float32)
        r, y = torch.empty_like(x), torch.empty_like(x)
        z = torch.zeros_like(x)
        runner(k, 1)(x, z, z, z + 1, r, y)
        torch.testing.assert_close(r, x)
        torch.testing.assert_close(y, torch.cat((-x[128:], x[:128])))
    print("Single cluster OK")
