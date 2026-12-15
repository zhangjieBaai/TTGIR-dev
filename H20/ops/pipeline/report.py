"""Recompute selection, ablations, and held-out comparisons from paired samples."""

import argparse
import json
from collections import defaultdict
from statistics import geometric_mean, median

from summarize import PLAN, digest, read, save, windows

from .policy import ROOT, SEEDS

SHAPES = PLAN["state"] + read(ROOT.parent / "extension.json")["state"]


def records(shape, phase, mode):
    tag = "x".join(map(str, shape))
    parent = ROOT / tag if phase == "unseen" else ROOT.parent / "state" / tag
    seeds = (941, 942) if phase == "unseen" else SEEDS[phase]
    sel = read(parent / "selection.json")
    assert sel["parent_sha256"] == digest(parent / "parent.ttgir")
    runs = [read(ROOT / tag / f"{phase}{seed}.json") for seed in seeds]
    for seed, d in zip(seeds, runs, strict=True):
        assert (
            d["seed"] == seed
            and d["shape"] == shape
            and d["config"] == sel["config"]
            and d["grid"] == sel["grid"]
        )
        assert d["bitwise_equal"] and d["rel_l2"] < 0.007
        assert d["ir_hash"]["replay"] == sel["parent_sha256"]
        assert d["metadata"]["base"] == d["metadata"]["replay"] == sel["metadata"]
        assert (
            d["ir_hash"] == runs[0]["ir_hash"] and d["metadata"] == runs[0]["metadata"]
        )
        assert (
            d[mode]["passes"] == (17 if phase in ("confirm", "unseen") else 13)
            and d[mode]["seed"] == seed
        )
        assert d[mode]["launches"] == (4 if mode == "warm" else 1)
        assert (
            d[mode]["med"].keys()
            == d["metadata"].keys()
            == d["ir_hash"].keys() | {"base"}
        )
    groups = [windows(d[mode], 15) for d in runs]
    meta = runs[0]["metadata"]
    for key in meta:
        if key in ("base", "replay", "old"):
            continue
        aa = [median(abs(x["base"] / x["replay"] - 1) for x in rows) for rows in groups]
        vs_old = [median(x["old"] / x[key] for x in rows) for rows in groups]
        vs_base = [median(x["base"] / x[key] for x in rows) for rows in groups]
        wins = [sum(x["old"] > x[key] for x in rows) for rows in groups]
        passed = all(
            noise <= 0.02 and w >= 12 and gain >= 1 + max(0.03, 2 * noise)
            for noise, w, gain in zip(aa, wins, vs_old, strict=True)
        )
        timings = {
            k: median(d[mode]["med"][v] for d in runs)
            for k, v in [("base_us", "base"), ("old_us", "old"), ("new_us", key)]
        }
        yield dict(
            shape=tag,
            phase=phase,
            mode=mode,
            variant=key,
            **timings,
            vs_old=median(vs_old),
            vs_base=median(vs_base),
            min_gain=min(vs_old),
            worst_aa=max(aa),
            min_wins=min(wins),
            passed=passed,
            bitwise_equal=True,
            max_rel_l2=max(d["rel_l2"] for d in runs),
            old_regs=meta["old"]["regs"],
            regs=meta[key]["regs"],
            spills=meta[key]["spills"],
            old_shared=meta["old"]["shared"],
            shared=meta[key]["shared"],
            old_bar=meta["old"]["ops"]["BAR"],
            bar=meta[key]["ops"]["BAR"],
        )


def summarize(select_only):
    trials = []
    selected = {}
    groups = defaultdict(list)
    for shape in SHAPES:
        tag = "x".join(map(str, shape))
        local = []
        for phase in ("screen", "stage", "order", "shift"):
            for row in records(shape, phase, "warm"):
                groups[phase, row["variant"], "warm"].append(row)
                local.append(row)
        trials.extend(local)
        # Maximize the slower of the two independent paired ratios.
        # A failed shape falls back to the existing pipeline, not the raw JIT.
        winner = max(
            (r for r in local if r["passed"]), key=lambda r: r["min_gain"], default=None
        )
        phase = winner["phase"] if winner else "screen"
        key = winner["variant"] if winner else "old"
        d = read(ROOT / tag / f"{phase}{SEEDS[phase][0]}.json")
        selected[tag] = {
            "phase": phase,
            "variant": key,
            "old": d["ir_hash"]["old"],
            "selected": d["ir_hash"][key],
        }
    entries = []
    if select_only:
        (ROOT / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
        print({k: v["variant"] for k, v in selected.items()})
    else:
        assert selected == read(ROOT / "selection.json")
        for shape in SHAPES:
            for mode in ("warm", "flushed"):
                rows = {r["variant"]: r for r in records(shape, "confirm", mode)}
                row = rows["selected"]
                uniform = rows["uniform"]
                entries.append(uniform)
                groups["confirm", "uniform", mode].append(uniform)
                rule = selected[row["shape"]]
                row["variant"] = rule["variant"]
                for seed in SEEDS["confirm"]:
                    d = read(ROOT / row["shape"] / f"confirm{seed}.json")
                    assert all(d["ir_hash"][k] == rule[k] for k in ("old", "selected"))
                entries.append(row)
                groups["confirm", "selected", mode].append(row)
        save("pipeline/confirmed", entries)
        held = []
        for mode in ("warm", "flushed"):
            group = []
            for shape in read(ROOT / "unseen.json"):
                assert shape not in SHAPES
                (row,) = records(shape, "unseen", mode)
                group.append(row)
            held.extend(group)
            print(
                "unseen",
                mode,
                len(group),
                sum(x["passed"] for x in group),
                geometric_mean(r["vs_old"] for r in group),
                geometric_mean(r["vs_base"] for r in group),
            )
        save("pipeline/generalization", held)
    save("pipeline/trials", trials)
    summary = []
    for (phase, variant, mode), rows in groups.items():
        assert len(rows) == len(SHAPES)
        gm = lambda col, items: geometric_mean(x[col] for x in items)
        row = {
            "phase": phase,
            "variant": variant,
            "mode": mode,
            "planned": len(SHAPES),
            "valid": len(rows),
            "passed": sum(x["passed"] for x in rows),
            "vs_old": gm("vs_old", rows),
            "vs_base": gm("vs_base", rows),
            "min_old": min(x["vs_old"] for x in rows),
            "max_old": max(x["vs_old"] for x in rows),
            "full_old": gm("vs_old", rows[:5]),
            "extra_old": gm("vs_old", rows[5:]),
            "full_base": gm("vs_base", rows[:5]),
            "extra_base": gm("vs_base", rows[5:]),
        }
        summary.append(row)
        print(
            variant,
            mode,
            row["passed"],
            *(round(row[k], 4) for k in ["vs_old", "vs_base", "min_old", "max_old"]),
        )
    save("pipeline/summary", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--select", action="store_true")
    summarize(p.parse_args().select)
