"""Audit the preselected holdout and aggregate paired ratios offline."""

import argparse
from collections import defaultdict
from statistics import geometric_mean, median

from summarize import PLAN, ROOT, digest, read, save, windows

CHOICES = read(ROOT / "choices.json")
SEEDS = (841, 842)
MODES = ("warm", "flushed")
RIVALS = ("base", "constexpr", "retuned", "source_patch")
RATIOS = tuple("vs_" + k for k in RIVALS)


def check_tuning(folder, op, shape):
    s = read(folder / "selection.json")
    assert s["op"] == op and s["shape"] == shape
    assert s["parent_sha256"] == digest(folder / "parent.ttgir")
    windows(s, 9)
    key = "_".join(map(str, s["config"]))
    assert key == min(s["med"], key=s["med"].get)
    assert max(s["errors"][key]) < 0.007
    return s


def audit(folder, op, shape, suite, key, seed):
    doc = read(folder / f"confirm{seed}.json")
    original = check_tuning(folder, op, shape)
    static = check_tuning(folder / "static", op, shape)
    prior = read(min(folder.glob(f"{suite}_*.json")))
    assert (doc["op"], doc["shape"], doc["seed"], doc["suite"], doc["variant"]) == (
        op,
        shape,
        seed,
        suite,
        key,
    )
    assert doc["parent_sha256"] == original["parent_sha256"]
    assert doc["patch_sha256"] == prior["ir_sha256"][key]
    assert doc["grid"] == original["grid"] and doc["config"] == original["config"]
    assert (
        doc["static_config"] == static["config"]
        and doc["static_grid"] == static["grid"]
    )
    meta = doc["metadata"]
    assert meta["base"] == meta["replay"] == original["metadata"]
    assert meta["patch"] == prior["metadata"][key]
    assert meta["retuned"] == static["metadata"]
    assert doc["validation"].keys() == meta.keys()
    assert all(
        doc["validation"][v]["bitwise_equal"] for v in ("base", "replay", "patch")
    )
    assert all(max(v["rel_l2"]) < 0.007 for v in doc["validation"].values())
    assert ("source_patch" in meta) == (op in ("passing", "rms", "state", "bmm"))
    for mode in MODES:
        data = doc[mode]
        assert data["seed"] == seed and data["passes"] == 17
        assert data["launches"] == (original["launches"] if mode == "warm" else 1)
        assert data["med"].keys() == meta.keys()
        rows = windows(data, 15)
        aa = median(abs(r["base"] / r["replay"] - 1) for r in rows)
        wins = sum(r["base"] > r["patch"] for r in rows)
        ratios = {
            "vs_" + name: median(r[name] / r["patch"] for r in rows)
            if name in meta
            else ""
            for name in RIVALS
        }
        yield dict(
            op=op,
            variant=key,
            shape=folder.name,
            mode=mode,
            seed=seed,
            base_us=data["med"]["base"],
            patch_us=data["med"]["patch"],
            **ratios,
            aa=aa,
            wins=wins,
            passed=aa <= 0.02
            and wins >= 12
            and ratios["vs_base"] >= 1 + max(0.03, 2 * aa),
            bitwise_equal=doc["validation"]["patch"]["bitwise_equal"],
            max_rel_l2=max(doc["validation"]["patch"]["rel_l2"]),
            regs_before=meta["base"]["regs"],
            regs_after=meta["patch"]["regs"],
            spills=meta["patch"]["spills"],
            retuned_cfg_changed=original["config"] != static["config"],
            static_excluded=len(static["failures"]),
        )


def aggregate(rows, func, keys):
    return {k: func(row[k] for row in rows) if rows[0][k] != "" else "" for k in keys}


def report(partial):
    detail = []
    per_shape = []
    groups = defaultdict(list)
    for op, (suite, key) in CHOICES.items():
        for shape in PLAN[op]:
            folder = ROOT / op / "x".join(map(str, shape))
            samples = defaultdict(list)
            for seed in SEEDS:
                if partial and not (folder / f"confirm{seed}.json").exists():
                    continue
                for row in audit(folder, op, shape, suite, key, seed):
                    samples[row["mode"]].append(row)
                    detail.append(row)
            for mode, rows in samples.items():
                row = dict(
                    op=op,
                    variant=key,
                    shape=folder.name,
                    mode=mode,
                    seeds=len(rows),
                    **aggregate(rows, median, ("base_us", "patch_us", *RATIOS)),
                    passed=len(rows) == len(SEEDS) and all(r["passed"] for r in rows),
                    bitwise_equal=all(r["bitwise_equal"] for r in rows),
                    peak_aa=max(r["aa"] for r in rows),
                    min_wins=min(r["wins"] for r in rows),
                    max_rel_l2=max(r["max_rel_l2"] for r in rows),
                )
                per_shape.append(row)
                groups[op, key, mode].append(row)
    summary = []
    for (op, key, mode), rows in groups.items():
        row = dict(
            op=op,
            variant=key,
            mode=mode,
            planned=len(PLAN[op]),
            valid=len(rows),
            min_seeds=min(r["seeds"] for r in rows),
            passed=sum(r["passed"] for r in rows),
            **aggregate(rows, geometric_mean, RATIOS),
            minimum=min(r["vs_base"] for r in rows),
            maximum=max(r["vs_base"] for r in rows),
            peak_aa=max(r["peak_aa"] for r in rows),
        )
        summary.append(row)
        print(
            f"{op:8s} {mode:8s} {row['passed']}/{len(rows)}",
            *(f"{row[k]:.3f}" if row[k] != "" else "-" for k in RATIOS),
        )
    if not partial:
        save("confirmation_runs", detail)
        save("confirmation", per_shape)
        save("headline", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    report(parser.parse_args().partial)
