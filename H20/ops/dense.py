"""Retune two mask-free Triton implementations before a new chunk-state comparison."""

import tempfile
from pathlib import Path
from statistics import geometric_mean, median

import torch
import triton

from bench import capture, device, jobs, measure, metadata, save, sha, start, tag
from cases import Case, configs
from drain import reductions
from reference import errors, oracle
from rivals import source_patch
from source_control import source_control
from summarize import read, windows
from summarize import save as write_csv
from trial import build, compile_ir


def rival(case, cfg, kind):
    orig, grid, args = case.compile(cfg)
    spec = source_control(orig, args, cfg, case.op)
    obj = source_patch(spec, case.op, cfg, case.shape, kind)
    return obj, grid, args


def select(op, shape, folder, tmp):
    case = Case(op, shape, 101)
    expected = oracle(case)
    m, n, k = shape[-3:]
    choices = {}
    graphs = {}
    failed = {}
    for cfg in configs(op, shape):
        if m % cfg[0] or n % cfg[1] or k % cfg[2]:
            continue
        for kind in ("dense_loop", "combined"):
            name = kind + "_" + tag(cfg)
            try:
                obj, grid, args = rival(case, cfg, kind)
                target = case.validate(obj, grid, args)
                err = errors(target, expected)
                assert max(err) < 0.007
                for _ in range(3):
                    case.validate(obj, grid, args, target)
                graphs[name] = capture(obj, grid, args, 4)
                choices[name] = {
                    "config": cfg,
                    "grid": grid,
                    "kind": kind,
                    "errors": err,
                    "regs": obj.n_regs,
                    "spills": obj.n_spills,
                    "shared": obj.metadata.shared,
                    "sha": sha(obj.asm["ttgir"].encode()),
                }
            except (AssertionError, triton.runtime.errors.OutOfResources) as ex:
                failed[name] = str(ex)
    t = measure(graphs, 101, 4, 9, 7)
    key = min(t["med"], key=t["med"].get)
    win = choices[key]
    obj, grid, args = rival(case, win["config"], win["kind"])
    case.validate(obj, grid, args)
    t.update(
        winner=key,
        choices=choices,
        failed=failed,
        device=device(),
        metadata=metadata(obj, tmp),
    )
    (folder / "dense.ttgir").write_text(obj.asm["ttgir"])
    save(folder, "dense.json", t)
    print(folder.name, "winner", key, "of", len(choices), flush=True)


def compare(op, shape, folder, tmp, seed):
    case = Case(op, shape, seed)
    sel, cfg, base, grid, args, raw, ir = build(case, folder)
    code = reductions(op, ir, base.src.signature, args, shape, cfg)["combined"]
    patch = compile_ir(tmp, "optimized", code, cfg)
    dense = read(folder / "dense.json")
    win = dense["choices"][dense["winner"]]
    alt, g, a = rival(case, win["config"], win["kind"])
    assert sha(alt.asm["ttgir"].encode()) == win["sha"]
    same = source_control(base, args, cfg, op)
    ref = case.validate(base, grid, args)
    expected = oracle(case)
    launches = {
        "base": (base, grid, args),
        "patch": (patch, grid, raw),
        "dense": (alt, g, a),
        "constexpr": (same, grid, args),
        "replay": (compile_ir(tmp, "replay", ir, cfg), grid, raw),
    }
    validation = {}
    for name, (obj, gr, arguments) in launches.items():
        out = case.validate(obj, gr, arguments)
        for _ in range(5):
            case.validate(obj, gr, arguments, out)
        equal = all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(out, ref, strict=True)
        )
        err = errors(out, expected)
        assert max(err) < 0.007 and (equal or name in ("dense", "constexpr"))
        validation[name] = {"bitwise_equal": equal, "errors": err}
    assert metadata(alt, tmp) == dense["metadata"]
    assert metadata(patch, tmp) == read(folder / "confirm841.json")["metadata"]["patch"]
    assert metadata(base, tmp) == sel["metadata"]
    result = {
        "seed": seed,
        "validation": validation,
        "winner": dense["winner"],
        "device": device(),
    }
    flush = torch.empty(192 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for mode, n in (("warm", 4), ("flushed", 1)):
        graphs = {key: capture(obj, gr, x, n) for key, (obj, gr, x) in launches.items()}
        result[mode] = measure(
            graphs, seed, n, 15, 17, None if mode == "warm" else flush
        )
    save(folder, f"dense{seed}.json", result)
    print(
        folder.name,
        seed,
        *(
            round(result[mode]["med"]["dense"] / result[mode]["med"]["patch"], 3)
            for mode in ("warm", "flushed")
        ),
        flush=True,
    )


def report():
    rows = []
    for _, _, folder in jobs(["state"]):
        sel = read(folder / "dense.json")
        windows(sel, 9)
        assert sel["winner"] == min(sel["med"], key=sel["med"].get)
        assert (
            sha((folder / "dense.ttgir").read_bytes())
            == sel["choices"][sel["winner"]]["sha"]
        )
        for mode in ("warm", "flushed"):
            reps = []
            for seed in (881, 882):
                d = read(folder / f"dense{seed}.json")
                assert d["seed"] == seed and d["winner"] == sel["winner"]
                assert d["validation"]["patch"]["bitwise_equal"]
                w = windows(d[mode], 15)
                reps.append(
                    {
                        "base_us": d[mode]["med"]["base"],
                        "dense_us": d[mode]["med"]["dense"],
                        "patch_us": d[mode]["med"]["patch"],
                        "vs_base": median(x["base"] / x["patch"] for x in w),
                        "vs_dense": median(x["dense"] / x["patch"] for x in w),
                        "aa": median(abs(x["base"] / x["replay"] - 1) for x in w),
                    }
                )
            rows.append(
                dict(
                    shape=folder.name,
                    mode=mode,
                    winner=sel["winner"],
                    valid=len(sel["choices"]),
                    excluded=len(sel["failed"]),
                    **{k: median(r[k] for r in reps) for k in reps[0]},
                )
            )
    write_csv("dense", rows)
    for mode in ("warm", "flushed"):
        print(
            mode,
            *(
                geometric_mean(r[k] for r in rows if r["mode"] == mode)
                for k in ("vs_base", "vs_dense")
            ),
        )


if __name__ == "__main__":
    import sys

    if "--report" not in sys.argv:
        start()
        with tempfile.TemporaryDirectory() as t:
            for op, shape, folder in jobs(["state"]):
                if not (folder / "dense.json").exists():
                    select(op, shape, folder, Path(t))
                for seed in (881, 882):
                    if not (folder / f"dense{seed}.json").exists():
                        compare(op, shape, folder, Path(t), seed)
    report()
