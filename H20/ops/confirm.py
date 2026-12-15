"""Retune specialized source, then compare to a preselected rewrite on new seeds."""

import argparse
import difflib
import json
import tempfile
from pathlib import Path

import torch

from bench import capture, device, jobs, measure, metadata, save, sha, start, tune
from cases import Case
from further import candidates
from reference import errors, oracle
from source_control import source_control
from transforms import variants
from trial import build, compile_ir


class Static(Case):
    def compile(self, cfg):
        base, grid, args = super().compile(cfg)
        return source_control(base, args, cfg, self.op), grid, args


def confirm(op, shape, folder, tmp, seed, suite, key):
    case = Case(op, shape, seed)
    sel, cfg, base, grid, args, raw, ir = build(case, folder)
    ref = case.validate(base, grid, args)
    expected = oracle(case)
    err = errors(ref, expected)
    assert max(err) < 0.007
    if suite == "run":
        code = variants(op, ir, base.src.signature, args, shape, cfg)[key]
    else:
        code = candidates(suite, op, ir, base.src.signature, args, shape, cfg)[key]
    same = source_control(base, args, cfg, op)
    tuned = json.loads((folder / "static/selection.json").read_text())
    alt, g2, a2 = case.compile(tuned["config"])
    retuned = source_control(alt, a2, tuned["config"], op)
    assert sha(retuned.asm["ttgir"].encode()) == tuned["parent_sha256"]
    launch = {
        "base": (base, grid, args),
        "replay": (compile_ir(tmp, "replay", ir, cfg), grid, raw),
        "patch": (compile_ir(tmp, "patch", code, cfg), grid, raw),
        "constexpr": (same, grid, args),
        "retuned": (retuned, g2, a2),
    }
    if op in ("rms", "passing", "state", "bmm"):
        from rivals import source_patch

        rival = source_patch(same, op, cfg, shape, key)
        launch["source_patch"] = (rival, grid, args)
    meta = {}
    validation = {}
    for name, (obj, g, arguments) in launch.items():
        target = case.validate(obj, g, arguments)
        for _ in range(5):
            case.validate(obj, g, arguments, target)
        equal = all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(target, ref, strict=True)
        )
        e = errors(target, expected)
        assert max(e) < 0.007 and (
            equal or name in ("retuned", "constexpr", "source_patch")
        ), (
            op,
            shape,
            name,
            e,
        )
        validation[name] = {"bitwise_equal": equal, "rel_l2": e}
        meta[name] = metadata(obj, tmp)
    assert meta["base"] == meta["replay"] == sel["metadata"]
    assert meta["retuned"] == tuned["metadata"]
    origin = min(folder.glob(f"{suite}_*.json"))
    previous = json.loads(origin.read_text())
    assert (
        meta["patch"] == previous["metadata"][key]
        and sha(code.encode()) == previous["ir_sha256"][key]
    )
    diff = difflib.unified_diff(
        ir.splitlines(True),
        code.splitlines(True),
        fromfile="parent.ttgir",
        tofile="selected.ttgir",
    )
    (folder / "selected.diff").write_text("".join(diff))
    result = {
        "op": op,
        "shape": shape,
        "config": cfg,
        "static_config": tuned["config"],
        "grid": grid,
        "static_grid": g2,
        "seed": seed,
        "suite": suite,
        "variant": key,
        "metadata": meta,
        "validation": validation,
        "parent_sha256": sha(ir.encode()),
        "patch_sha256": sha(code.encode()),
        "device": device(),
    }
    flush = torch.empty(192 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for mode, n in [("warm", sel["launches"]), ("flushed", 1)]:
        graphs = {name: capture(obj, g, a, n) for name, (obj, g, a) in launch.items()}
        sample = measure(graphs, seed, n, 15, 17, flush if mode == "flushed" else None)
        result[mode] = sample
        times = sample["med"]
        print(
            op,
            folder.name,
            seed,
            mode,
            key,
            "source",
            round(times["base"] / times["patch"], 3),
            "static",
            round(times["retuned"] / times["patch"], 3),
            flush=True,
        )
    save(folder, f"confirm{seed}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["tune", "check"])
    p.add_argument("ops", nargs="+")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    start()
    with tempfile.TemporaryDirectory() as tmp:
        for op, shape, folder in jobs(a.ops):
            if a.action == "tune":
                if not (folder / "static/selection.json").exists():
                    tune(op, shape, folder / "static", Path(tmp), Static)
            else:
                assert a.seed is not None
                choice = json.loads(
                    (Path(__file__).parent / "choices.json").read_text()
                )[op]
                if not (folder / f"confirm{a.seed}.json").exists():
                    confirm(op, shape, folder, Path(tmp), a.seed, *choice)
