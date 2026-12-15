"""Paired H20 tests. Run with python -m pipeline.run from H20/ops."""

import argparse
import tempfile
from pathlib import Path

import torch

from bench import capture, device, measure, metadata, save, sha, start
from cases import Case
from reference import errors, oracle
from state_pass import SHAPES, folder_for, normalized, rewrite
from summarize import read
from trial import compile_ir

from .policy import SEEDS, variants

ROOT = Path(__file__).parent


def experiment(shape, seed, tmp, phase):
    folder = folder_for(shape)
    target = ROOT / folder.name
    target.mkdir(exist_ok=True)
    if phase == "unseen":
        folder = target
    cfg = read(folder / "selection.json")["config"]
    case = Case("state", shape, seed)
    obj, grid, args = case.compile(cfg)
    parent = (folder / "parent.ttgir").read_text()
    assert normalized(obj.asm["ttgir"]) == normalized(parent)
    if phase == "unseen":
        from drain import partial_reductions

        old = partial_reductions("state", parent, obj.src.signature, args, shape, cfg)[
            "fixed_interior"
        ]
    else:
        old = rewrite(parent, shape, cfg, grid, args)
    assert old != parent
    raw = tuple(
        x
        for x, t in zip(args, obj.src.signature.values(), strict=True)
        if t != "constexpr"
    )
    ref = case.validate(obj, grid, args)
    e = max(errors(ref, oracle(case)))
    assert e < 0.007
    if phase == "unseen":
        from .retime import shift

        patches = {"uniform": shift(old, "after_load")}
    else:
        patches = variants(phase, old, shape)
    codes = {"replay": parent, "old": old, **patches}
    launches = {"base": (obj, args)}
    meta = {"base": metadata(obj, tmp)}
    unique = {}
    for key, code in codes.items():
        h = sha(code.encode())
        if h not in unique:
            k = compile_ir(tmp, key, code, cfg)
            for _ in range(16 if phase in ("confirm", "unseen") else 6):
                case.validate(k, grid, raw, ref)
            unique[h] = (k, metadata(k, tmp))
        k, meta[key] = unique[h]
        launches[key] = (k, raw)
    assert meta["base"] == meta["replay"] == read(folder / "selection.json")["metadata"]
    data = {
        "shape": shape,
        "seed": seed,
        "grid": grid,
        "config": cfg,
        "device": device(),
        "torch": torch.__version__,
        "metadata": meta,
        "bitwise_equal": True,
        "rel_l2": e,
        "ir_hash": {k: sha(c.encode()) for k, c in codes.items()},
    }
    modes = [("warm", 4, None)]
    if phase in ("confirm", "unseen"):
        modes.append(
            ("flushed", 1, torch.empty(192 * 1024**2, device="cuda", dtype=torch.uint8))
        )
    for mode, n, flush in modes:
        graphs = {}
        for name, (k, x) in launches.items():
            graphs[name] = capture(k, grid, x, n)
            assert all(
                torch.equal(buf.view(torch.uint8), y.view(torch.uint8))
                for buf, y in zip(case.outputs, ref, strict=True)
            )
        rec = measure(
            graphs, seed, n, 15, 17 if phase in ("confirm", "unseen") else 13, flush
        )
        data[mode] = rec
        t = rec["med"]
        print(
            seed,
            folder.name,
            mode,
            {k: round(t["old"] / t[k], 3) for k in patches},
            flush=True,
        )
    save(target, f"{phase}{seed}.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=list(SEEDS))
    a = p.parse_args()
    start()
    with tempfile.TemporaryDirectory() as tmp:
        for seed in SEEDS[a.phase]:
            for shape in SHAPES:
                if not (
                    ROOT / folder_for(shape).name / f"{a.phase}{seed}.json"
                ).exists():
                    experiment(shape, seed, Path(tmp), a.phase)
