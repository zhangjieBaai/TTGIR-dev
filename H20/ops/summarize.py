"""Validate paired samples and regenerate shape-balanced reports without a GPU."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "plan.json").read_text())


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, rows):
    if not rows:
        return
    with (ROOT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def windows(d, n):
    samples = d["samples_us"]
    assert len(samples) == n
    for row in samples:
        assert row.keys() == d["med"].keys()
        assert all(len(v) == d["passes"] and min(v) > 0 for v in row.values())
    rows = [{key: median(v) for key, v in sample.items()} for sample in samples]
    assert d["med"] == {k: median(r[k] for r in rows) for k in d["med"]}
    return rows


def summarize(strict=True, extension=False):
    plan = read(ROOT / "extension.json") if extension else PLAN
    prefix = "extension_" if extension else ""

    records = []
    excludes = []
    winners = []
    hashes = {}
    for op, shapes in plan.items():
        for shape in shapes:
            tag = "x".join(map(str, shape))
            folder = ROOT / op / tag
            path = folder / "selection.json"
            if not path.exists() and not strict:
                continue
            sel = read(path)
            assert sel["op"] == op and sel["shape"] == shape
            assert sel["parent_sha256"] == digest(folder / "parent.ttgir")
            windows(sel, 9)
            cfg = "_".join(map(str, sel["config"]))
            assert cfg == min(sel["med"], key=sel["med"].get)
            winners.append(
                {
                    "op": op,
                    "shape": tag,
                    "cfg": cfg,
                    "valid": len(sel["med"]),
                    "excluded": len(sel["failures"]),
                    "us": sel["med"][cfg],
                    "max_rel_l2": max(sel["errors"][cfg]),
                }
            )
            for key, error in sel["failures"].items():
                excludes.append(
                    {
                        "op": op,
                        "shape": tag,
                        "stage": "tune",
                        "candidate": key,
                        "error": error,
                    }
                )
            paths = sorted(
                f for f in folder.glob("*_*.json") if f.stem.rsplit("_", 1)[1].isdigit()
            )
            if strict:
                expected = (
                    {"tail_851.json", "tail_852.json"}
                    if extension
                    else {"run_801.json", "run_802.json"}
                )
                if not extension:
                    for suite, first, ops in [
                        ("control", 811, ("scan", "state", "rms", "delta")),
                        ("drain", 821, ("state", "bmm")),
                        ("dynamic", 831, ("passing",)),
                        ("scales", 861, ("state",)),
                    ]:
                        if op in ops:
                            expected.update(
                                f"{suite}_{seed}.json" for seed in [first, first + 1]
                            )
                if extension and op == "passing":
                    expected = {
                        "policy_851.json",
                        "policy_852.json",
                        "remainder_891.json",
                        "remainder_892.json",
                    }
                if extension and op in ("ln", "ln1"):
                    expected = {"norm_851.json", "norm_852.json"}
                assert expected == {p.name for p in paths}, folder
            for p in paths:
                suite, seed = p.stem.rsplit("_", 1)
                d = read(p)
                assert d["seed"] == int(seed) and d["config"] == sel["config"]
                assert (
                    d["shape"] == shape and d["op"] == op and d["grid"] == sel["grid"]
                )
                assert d["ir_sha256"]["replay"] == sel["parent_sha256"]
                assert (
                    d["metadata"]["base"] == d["metadata"]["replay"] == sel["metadata"]
                )
                assert max(d["errors"]) < 0.007
                if "constexpr" in d["ir_sha256"]:
                    assert d["ir_sha256"]["constexpr"] == digest(
                        folder / "constexpr.ttgir"
                    )
                rows = windows(d, 15)
                aa = median(abs(r["base"] / r["replay"] - 1) for r in rows)
                for key, error in d["failures"].items():
                    excludes.append(
                        {
                            "op": op,
                            "shape": tag,
                            "stage": p.stem,
                            "candidate": key,
                            "error": error,
                        }
                    )
                for key in sorted(d["med"]):
                    if key in ("base", "replay"):
                        continue
                    m = d["metadata"][key]
                    pair = (op, tag, suite, key)
                    check = (m["sass_sha256"], d["ir_sha256"][key])
                    assert hashes.setdefault(pair, check) == check, pair
                    ratios = [r["base"] / r[key] for r in rows]
                    gain = median(ratios)
                    wins = sum(x > 1 for x in ratios)
                    control = (
                        median(r["constexpr"] / r[key] for r in rows)
                        if "constexpr" in d["med"]
                        else ""
                    )
                    records.append(
                        {
                            "op": op,
                            "suite": suite,
                            "shape": tag,
                            "variant": key,
                            "seed": seed,
                            "base_us": d["med"]["base"],
                            "variant_us": d["med"][key],
                            "speedup": gain,
                            "vs_constexpr": control,
                            "wins": wins,
                            "aa": aa,
                            "passed": aa <= 0.02
                            and wins >= 12
                            and gain >= 1 + max(0.03, 2 * aa),
                            "identical_sass": m == d["metadata"]["base"],
                            "bitwise_equal": True,
                            "max_rel_l2": max(d["errors"]),
                            "regs": m["regs"],
                            "spills": m["spills"],
                            "shared": m["shared"],
                        }
                    )
    save(prefix + "selection", winners)
    save(prefix + "excluded", excludes)
    save(prefix + "trials", records)
    groups = defaultdict(list)
    for r in records:
        groups[r["op"], r["suite"], r["variant"], r["shape"]].append(r)
    by_shape = []
    aggregate = defaultdict(list)
    for (op, suite, key, tag), reps in sorted(groups.items()):
        row = dict(
            op=op,
            suite=suite,
            variant=key,
            shape=tag,
            seeds=len(reps),
            **{
                k: median(r[k] for r in reps)
                for k in ["base_us", "variant_us", "speedup", "vs_constexpr"]
                if reps[0][k] != ""
            },
            passed=len(reps) >= 2 and all(r["passed"] for r in reps),
            bitwise_equal=all(r["bitwise_equal"] for r in reps),
        )
        row.setdefault("vs_constexpr", "")
        by_shape.append(row)
        aggregate[op, suite, key].append(row)
    save(prefix + "shapes", by_shape)
    summary = []
    for (op, suite, key), vals in sorted(aggregate.items()):
        controls = [v["vs_constexpr"] for v in vals if v["vs_constexpr"] != ""]
        summary.append(
            {
                "op": op,
                "suite": suite,
                "variant": key,
                "planned": len(plan[op]),
                "valid": len(vals),
                "min_seeds": min(r["seeds"] for r in vals),
                "passed": sum(r["passed"] for r in vals),
                "geomean": geometric_mean(v["speedup"] for v in vals),
                "minimum": min(v["speedup"] for v in vals),
                "maximum": max(v["speedup"] for v in vals),
                "vs_constexpr": geometric_mean(controls)
                if len(controls) == len(vals)
                else "",
            }
        )
    save(prefix + "summary", summary)
    for op, suite in sorted({(v["op"], v["suite"]) for v in summary}):
        options = [
            v
            for v in summary
            if v["op"] == op and v["suite"] == suite and v["valid"] == v["planned"]
        ]
        if not options:
            continue
        print(
            op,
            suite,
            " ".join(
                f"{r['variant']}={r['geomean']:.3f}({r['passed']})" for r in options
            ),
        )
    print(
        len(winners),
        "selected;",
        len(records),
        "comparisons;",
        len(excludes),
        "excluded",
    )


if __name__ == "__main__":
    import sys

    summarize("--partial" not in sys.argv, "--extension" in sys.argv)
