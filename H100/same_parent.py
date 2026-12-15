"""Rebuild the primary scorecard without using the GPU or importing Triton."""

import csv
import difflib
import json
from pathlib import Path
from statistics import median

import numpy as np

from e11_retrieval.patch import materialize, vector_read
from summarize import compare

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def pair(
    folder, experiment, shape, mode, seed, parent, child, role, winner, rawfile=None
):
    path = folder / (rawfile or f"run_{seed}.json")
    d = read(path)
    tag = parent.split("_", 1)[1]
    assert child.split("_", 1)[1] == tag
    replay = "replay_" + tag
    rows = d["raw"]["us"]
    if "meta" in d:
        assert d["meta"][parent] == d["meta"][replay]
        assert d["meta"][parent] == winner["meta"][parent]
    out = compare(experiment, shape, seed, rows, parent, child, (parent, replay))
    ratios = np.array([r[parent] / r[child] for r in rows])
    rng = np.random.default_rng(seed)
    low, high = np.quantile(
        np.median(rng.choice(ratios, (10000, len(rows))), axis=1), [0.025, 0.975]
    )
    return dict(
        **out,
        mode=mode,
        role=role,
        replay_us=median(r[replay] for r in rows),
        low=low,
        high=high,
        source_trials=len(
            [k for k in winner["med"] if k.startswith(("scan_", "src_"))]
        ),
        raw=str(path.relative_to(ROOT)),
    )


def check_source(d):
    assert all(name.startswith(("scan_", "src_")) for name in d["med"])
    p = min(d["med"], key=d["med"].get)
    assert list(d["meta"]) == [p]
    return p


def emit():
    folder = ROOT / "e11_retrieval"
    sweep = read(folder / "run_101.json")
    base = check_source(sweep)
    tag = base.split("_", 1)[1]
    b, w, _ = map(int, tag.split("_"))
    ir = (folder / f"replay_{tag}.ttgir").read_text()
    assert ir == (folder / "parent.ttgir").read_text()
    assert ir == (folder / "artifacts" / f"{base}.ttgir").read_text()
    result = materialize(ir, sweep["n"], b)
    assert result == (folder / f"private_{tag}.ttgir").read_text()
    (folder / "materialize.diff").write_text(
        "".join(
            difflib.unified_diff(
                ir.splitlines(True),
                result.splitlines(True),
                fromfile=f"replay_{tag}.ttgir",
                tofile=f"private_{tag}.ttgir",
            )
        )
    )
    for seed in (202, 303, 404, 505, 606, 707, 808):
        role = {404: "load_changed", 505: "replica", 606: "overlap"}.get(seed, "main")
        mode = "eager" if seed >= 600 else "graph"
        rawfile = f"eager_{seed}.json" if mode == "eager" else None
        shape = f"{sweep['rows']}x{sweep['n']}x16"
        yield pair(
            folder,
            "E11",
            shape,
            mode,
            seed,
            base,
            "private_" + tag,
            role,
            sweep,
            rawfile,
        )
        if seed in (404, 505):
            assert (
                vector_read(result, b, w) == (folder / f"vec_{tag}.ttgir").read_text()
            )
            yield pair(
                folder, "E11", shape, mode, seed, base, "vec_" + tag, "ablation", sweep
            )
    for m, k in [(1024, 32), (1024, 64), (1024, 128), (2048, 32), (2048, 64)]:
        old = (m, k) == (1024, 64)
        folder = ROOT / "e7_gemm" / (("" if old else "frozen_") + f"m{m}k{k}")
        if old:
            original = read(folder / "select.json")
            base = min(
                (s for s in original["us"] if s.startswith("src_")),
                key=original["us"].get,
            )
            assert base == original["winners"][0]
            sweep = dict(med=original["us"], meta=read(folder / "run_202.json")["meta"])
        else:
            sweep = read(folder / "run_101.json")
            base = check_source(sweep)
        tag = base.split("_", 1)[1]
        parent = (folder / f"replay_{tag}.ttgir").read_text()
        modified = (folder / f"direct_{tag}.ttgir").read_text()
        assert parent != modified
        if not old:
            assert parent == (folder / "parent.ttgir").read_text()
        for seed in (202, 303) if old else (202, 303, 404):
            role = "retrospective" if old else ("overlap" if seed == 202 else "main")
            yield pair(
                folder,
                "E7",
                f"{m}x{m}x{k}",
                "graph",
                seed,
                base,
                "direct_" + tag,
                role,
                sweep,
            )


def save(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def secondary():
    # Prior pilot experiments, outside the source-first scorecard.
    for seed in [201, 302]:
        for n, p in read(ROOT / f"e6_rank/run_{seed}.json")["points"].items():
            tag = p["best_ir"].split("_", 1)[1]
            for base in ["rank_" + tag, p["best_tl"]]:
                for mode in ["match", "vote", "asmvote"]:
                    yield compare(
                        "E6",
                        n,
                        seed,
                        p["raw"]["us"],
                        base,
                        mode + "_" + tag,
                        ("rank_" + tag, "replay_" + tag),
                    )
    for k in (32, 64):
        for seed in (202, 303):
            d = read(ROOT / f"e10_group/n2048k{k}/run_{seed}.json")
            best = d["chosen"][0]
            src, replay, split, merged = (
                d["chosen"][1:5] if len(d["chosen"]) > 4 else d["chosen"]
            )
            assert d["meta"][split]["code"] == d["meta"][merged]["code"]
            for base in dict.fromkeys([best, src, split]):
                yield compare(
                    "E10", str(k), seed, d["raw"]["us"], base, merged, (src, replay)
                )


if __name__ == "__main__":
    scores = list(emit())
    save(ROOT / "same_parent.csv", scores)
    pilots = list(secondary())
    for tag, folder in [("E6", "e6_rank"), ("E10", "e10_group")]:
        save(
            ROOT / folder / "summary.csv", [p for p in pilots if p["experiment"] == tag]
        )
    for r in scores:
        print(
            r["experiment"],
            r["point"],
            r["seed"],
            r["role"],
            *(round(r[k], 5) for k in ["base_us", "candidate_us", "speedup", "aa"]),
            r["wins"],
            r["status"],
        )
