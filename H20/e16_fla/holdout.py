"""Compare the exact upstream JIT, replay, E16 and new rewrites."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import triton

import bench as b
from optimize import bits, direct_store, e16, early_gate, pair


def variants(ir, shape, cfg, suite):
    old = e16(ir)
    if suite == "store":
        combined = pair(early_gate(old))

        def direct(code):
            return direct_store(code, shape[2], shape[-1], cfg[0])

        return {
            "replay": ir,
            "store": direct(ir),
            "combined": combined,
            "combined_store": direct(combined),
        }
    assert suite == "run"
    return {
        "replay": ir,
        "gate": early_gate(ir),
        "pair": pair(ir),
        "e16": old,
        "e16_bits": bits(old),
        "e16_gate": early_gate(old),
        "e16_pair": pair(old),
        "combined": pair(early_gate(old)),
    }


def metadata(obj, tmp):
    path = tmp / "kernel.cubin"
    path.write_bytes(obj.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert words
    return {
        "regs": obj.n_regs,
        "spills": obj.n_spills,
        "shared": obj.metadata.shared,
        "hash": hashlib.sha256("".join(words).encode()).hexdigest(),
        "ops": {
            op: len(re.findall(r"\b" + op + r"\b", sass))
            for op in (
                "BAR",
                "LDG",
                "STS",
                "LDS",
                "LDSM",
                "STG",
                "HGMMA",
                "DEPBAR",
                "WARPGROUP",
            )
        },
    }


def run(out, seed, tmp, suite):
    sel = json.loads((out / "selection.json").read_text())
    shape, cfg = sel["shape"], sel["config"]
    _, _, h, k, v = shape
    xs, y = b.data(shape, seed)
    base, grid, args = b.compile_src(xs, y, cfg)
    ir = (out / "parent.ttgir").read_text()
    assert ir == base.asm["ttgir"]
    kernels = {"base": base}
    for name, code in variants(ir, shape, cfg, suite).items():
        path = tmp / (name + ".ttgir")
        path.write_text(code)
        kernels[name] = triton.compile(
            str(path), options={"num_warps": cfg[1], "num_stages": cfg[2]}
        )
    graphs, meta, errs = {}, {}, {}
    for name, obj in kernels.items():
        launch = args if name == "base" else b.launch_args(xs, y)
        y.fill_(float("nan"))
        obj[grid](*launch)
        if name == "base":
            assert torch.isfinite(y).all()
            known = y.clone()
        assert torch.equal(y.view(torch.uint8), known.view(torch.uint8)), name
        graphs[name] = b.capture(obj, grid, launch)
        meta[name] = metadata(obj, tmp)
    assert meta["replay"] == meta["base"]
    for length in (1, 63, 65, 128, 257):
        x, buf, z, expected = b.gpu_data(
            (1, length, h, k, v), seed + length, length == 128
        )
        ref = None
        for name, obj in kernels.items():
            a = b.raw_args(x, z, cfg) if name == "base" else b.launch_args(x, z)
            err, got = b.check(obj, b.grid_for(x, cfg[0]), a, z, buf, expected, ref)
            if name == "base":
                ref = got
                errs[length] = err
    res = b.measure(graphs, seed, 15)
    res.update(
        seed=seed,
        shape=shape,
        config=cfg,
        metadata=meta,
        short_errors=errs,
        bitwise_equal=True,
        ir_sha256=hashlib.sha256(ir.encode()).hexdigest(),
    )
    (out / f"{suite}_{seed}.json").write_text(json.dumps(res))
    print(
        out,
        seed,
        {k: round(res["med"]["base"] / v, 3) for k, v in res["med"].items()},
        flush=True,
    )


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_num_threads(4)
    assert "H20" in torch.cuda.get_device_name()
    with tempfile.TemporaryDirectory() as tmp:
        for name, shape in b.shapes.items():
            if shape[3] <= 128:
                run(Path(name), int(sys.argv[1]), Path(tmp), sys.argv[2])
