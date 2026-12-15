"""Offline verification and shape-balanced summary using only the standard library."""

import csv
import difflib
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from optimize import e16, early_gate, pair

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parents[1] / "H100/e16_fla"


def check(data, count):
    samples = data["samples_us"]
    assert len(samples) == count
    assert all(row.keys() == data["med"].keys() for row in samples)
    assert all(len(x) == 5 and min(x) > 0 for r in samples for x in r.values())
    rows = [{k: median(v) for k, v in r.items()} for r in samples]
    assert data["med"] == {k: median(r[k] for r in rows) for k in data["med"]}
    return rows


def results(folder, shape):
    sel = json.loads((folder / "selection.json").read_text())
    check(sel, 9)
    assert sel["shape"] == shape and len(sel["med"]) + len(sel["shared_exceeded"]) == 18
    assert min(sel["med"], key=sel["med"].get) == "_".join(map(str, sel["config"]))
    ir = (folder / "parent.ttgir").read_text()
    combined = pair(early_gate(e16(ir)))
    diff = difflib.unified_diff(
        ir.splitlines(True),
        combined.splitlines(True),
        fromfile="parent.ttgir",
        tofile="combined.ttgir",
    )
    (folder / "combined.diff").write_text("".join(diff))
    hashes = {}
    for seed in (701, 702, 703, 704):
        suite = "run" if seed <= 702 else "store"
        d = json.loads((folder / f"{suite}_{seed}.json").read_text())
        assert d["ir_sha256"] == hashlib.sha256(ir.encode()).hexdigest()
        assert (
            d["seed"] == seed and d["shape"] == shape and d["config"] == sel["config"]
        )
        assert d["metadata"]["base"] == d["metadata"]["replay"]
        assert d["bitwise_equal"] and set(d["short_errors"]) == {
            "1",
            "63",
            "65",
            "128",
            "257",
        }
        error = max(e["relative_l2"] for e in d["short_errors"].values())
        assert error < 0.005
        rows = check(d, 15)
        aa = median(abs(r["base"] / r["replay"] - 1) for r in rows)
        for name, m in d["metadata"].items():
            assert hashes.setdefault(name, m["hash"]) == m["hash"]
            if name in ("base", "replay"):
                continue
            ratios = [r["base"] / r[name] for r in rows]
            wins = sum(x > 1 for x in ratios)
            gain = median(ratios)
            relative = ""
            if name == "combined" and "e16" in d["med"]:
                relative = median(r["e16"] / r["combined"] for r in rows)
            yield {
                "shape": folder.name,
                "seed": seed,
                "variant": name,
                "base_us": d["med"]["base"],
                "variant_us": d["med"][name],
                "speedup": gain,
                "vs_e16": relative,
                "wins": wins,
                "aa": aa,
                "passed": aa <= 0.02 and wins >= 12 and gain >= 1 + max(0.03, 2 * aa),
                "bitwise_equal": d["bitwise_equal"],
                "max_short_rel_l2": error,
                "regs": m["regs"],
                "spills": m["spills"],
                "shared": m["shared"],
            }


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows = []
    with (OLD / "kda_shapes.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["category"] == "FLA benchmark" and int(r["K"]) <= 128:
                rows.extend(
                    results(
                        ROOT / r["name"], [int(r[k]) for k in ("B", "T", "H", "K", "V")]
                    )
                )
    save("results.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"], r["shape"]].append(r)
    summary = []
    for (variant, name), records in groups.items():

        def mid(k, records=records):
            return median(r[k] for r in records)

        summary.append(
            {
                "variant": variant,
                "shape": name,
                "seeds": len(records),
                "base_us": mid("base_us"),
                "variant_us": mid("variant_us"),
                "speedup": mid("speedup"),
                "passed_all": all(r["passed"] for r in records),
            }
        )
    save("shapes.csv", summary)
    for variant in sorted({r["variant"] for r in summary}):
        group = [r for r in summary if r["variant"] == variant]
        assert len(group) == 5
        print(
            variant,
            round(geometric_mean(r["speedup"] for r in group), 5),
            sum(r["passed_all"] for r in group),
            "of",
            len(group),
        )
    print(
        "max replay deviation",
        max(r["aa"] for r in rows),
        "max short error",
        max(r["max_short_rel_l2"] for r in rows),
    )
    print(
        "combined vs e16",
        geometric_mean(
            median(r["vs_e16"] for r in records if r["vs_e16"])
            for (variant, name), records in groups.items()
            if variant == "combined"
        ),
    )
