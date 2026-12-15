"""Rebuild every candidate on CPU and exercise the guarded dispatch on H20."""

import argparse
import difflib
import re
import tempfile
from pathlib import Path

from cases import Case
from state_pass import SHAPES, folder_for, normalized
from state_pass import rewrite as previous
from summarize import read

from .policy import ROOT, SEEDS, rewrite, sha, variants


def check_stream(code, steps):
    # Every commit must be complete before its first consumer. Count the
    # newer groups allowed by the TTGIR wait at its actual issue point.
    groups = {}
    copies = set()
    for line in code.splitlines():
        if " = ttg.async_copy_global_to_local " in line:
            copies.add(line.split()[0])
        if " = ttg.async_commit_group " in line:
            assert set(line.split("tokens ")[1].split(" loc(")[0].split(", ")) == copies
            assert len(copies) in (3, 4, 8)
            copies.clear()
            groups[line.split()[0]] = len(groups)
        if " = ttg.async_wait %" in line:
            (token,) = set(line.split("ttg.async_wait ")[1].split(" {")[0].split(", "))
            remaining = int(re.search(r"num = (\d+)", line)[1])
            assert remaining == len(groups) - 1 - groups[token] and remaining < 8
    assert not copies and len(groups) in (steps, (steps + 1) // 2)
    assert code.count(" = ttng.warp_group_dot ") + code.count(" = tt.dot ") == steps


def check(shape, cuda, export):
    folder = folder_for(shape)
    cfg = read(folder / "selection.json")["config"]
    ir = (folder / "parent.ttgir").read_text()
    c = Case("state", shape, 931, "cuda" if cuda else "meta")
    grid, args = c.build(*cfg[:-2])
    old = previous(ir, shape, cfg, grid, args)
    chosen = rewrite(ir, shape, cfg, grid, args)
    uniform = rewrite(ir, shape, cfg, grid, args, uniform=True)
    assert sha(chosen) == read(ROOT / "selection.json")[folder.name]["selected"]
    assert rewrite(ir, shape, cfg, (0, 1, 1), args) == ir
    assert rewrite(ir, shape, cfg, grid, (*args[:10], shape[1] - 1, *args[11:])) == ir
    assert rewrite(ir, shape, cfg, grid, (args[0].transpose(0, 1), *args[1:])) == ir
    assert rewrite(ir + "\n", shape, cfg, grid, args) == ir + "\n"
    # Each stripe is a permutation of y*z. Explicitly check every CTA.
    _, y, h = grid
    for width in (2, h // shape[3], h):
        ids = {
            ((z % width * y + i) // width, z - z % width + (z % width * y + i) % width)
            for i in range(y)
            for z in range(h)
        }
        assert ids == {(i, z) for i in range(y) for z in range(h)}
    count = 0
    for phase, seeds in SEEDS.items():
        code = variants(phase, old, shape)
        for value in code.values():
            check_stream(value, (shape[-1] + cfg[2] - 1) // cfg[2])
        if phase == "confirm":
            assert code == {"selected": chosen, "uniform": uniform}
        hashes = {k: sha(v) for k, v in {"old": old, "replay": ir, **code}.items()}
        for seed in seeds:
            result = read(ROOT / folder.name / f"{phase}{seed}.json")
            assert hashes == result["ir_hash"]
        count += len(code)
    if export:
        path = ROOT.parent / "work" / "pipeline"
        path.mkdir(parents=True, exist_ok=True)
        (path / (folder.name + ".ttgir")).write_text(chosen)
        (path / (folder.name + ".diff")).write_text(
            "".join(
                difflib.unified_diff(
                    old.splitlines(True),
                    chosen.splitlines(True),
                    fromfile="old.ttgir",
                    tofile="selected.ttgir",
                )
            )
        )
    if cuda:
        from trial import compile_ir

        orig, _, _ = c.compile(cfg)
        assert normalized(orig.asm["ttgir"]) == normalized(ir)
        ref = c.validate(orig, grid, args)
        raw = tuple(
            v
            for v, t in zip(args, orig.src.signature.values(), strict=True)
            if t != "constexpr"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, source in [("selected", chosen), ("uniform", uniform)]:
                obj = compile_ir(Path(tmp), name, source, cfg)
                for _ in range(32):
                    c.validate(obj, grid, raw, ref)
    return count


def check_new(shape):
    from drain import partial_reductions
    from state_pass import signature

    from .retime import shift

    folder = ROOT / folder_for(shape).name
    cfg = read(folder / "selection.json")["config"]
    case = Case("state", shape, None, device="meta")
    grid, args = case.build(*cfg[:-2])
    parent = (folder / "parent.ttgir").read_text()
    assert rewrite(parent, shape, cfg, grid, args) == parent
    old = partial_reductions(
        "state", parent, signature(parent, case.jit.arg_names), args, shape, cfg
    )["fixed_interior"]
    code = shift(old, "after_load")
    check_stream(code, (shape[-1] + cfg[2] - 1) // cfg[2])
    for seed in (941, 942):
        assert read(folder / f"unseen{seed}.json")["ir_hash"] == {
            "replay": sha(parent),
            "old": sha(old),
            "uniform": sha(code),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--export", action="store_true")
    options = p.parse_args()
    if options.cuda:
        from bench import start

        start()
    for shape in read(ROOT / "unseen.json"):
        check_new(shape)
    print(
        sum(check(shape, options.cuda, options.export) for shape in SHAPES),
        "variants verified, CUDA",
        options.cuda,
    )
