"""Summarize randomized paired measurements, keeping all cases."""

import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((BASE / name).read_text())


def summarize(path):
    run = read(path)
    rng = np.random.default_rng(run["seed"])
    for n, p in run["points"].items():
        for tag, block in p.items():
            if not isinstance(block, dict):
                continue

            def values(name):
                return np.array([r[name] for r in block["us"]])

            def arm(name):
                return values(tag + "_" + name)

            aa = np.median(abs(arm("source") / arm("replay") - 1))
            for name, key in [
                ("adjacent", tag + "_adjacent"),
                ("source", tag + "_source"),
                ("late", tag + "_late"),
                ("two_calls", tag + "_two_calls"),
                ("tuned_tle", p["tle"]),
                ("paired", p["paired"]),
            ]:
                ref = values(key)
                test = arm("split")
                ratio = ref / test
                ci = np.quantile(
                    np.median(rng.choice(ratio, (10000, len(ratio))), axis=1),
                    [0.025, 0.975],
                )
                m = np.median(ratio)
                wins = int((ratio > 1).sum())
                yield dict(
                    rows=int(n),
                    tag=tag,
                    seed=run["seed"],
                    ref=name,
                    kernel=key,
                    ref_us=np.median(ref),
                    split_us=np.median(test),
                    speedup=m,
                    lo=ci[0],
                    hi=ci[1],
                    aa=aa,
                    wins=wins,
                    passed=bool(
                        aa <= 0.02 and wins >= 12 and m >= 1 + max(0.03, 2 * aa)
                    ),
                )


if __name__ == "__main__":
    data = [r for path in ("run_202.json", "run_303.json") for r in summarize(path)]
    with (BASE / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(
        "rows, tag, split us, adjacent/split, source/split, best TLE/split, paired/split, AA ratio"
    )
    for n in (256, 4096, 32768):
        for tag in ("normal_w1", "normal_w4", "volatile_w1", "volatile_w4"):
            rows = [r for r in data if r["rows"] == n and r["tag"] == tag]

            def both(field, ref="adjacent"):
                return "/".join(f"{r[field]:.4f}" for r in rows if r["ref"] == ref)

            print(
                n,
                tag,
                both("split_us"),
                *[
                    both("speedup", ref)
                    for ref in ("adjacent", "source", "tuned_tle", "paired")
                ],
                both("aa"),
            )
    print(
        "max errors",
        [
            (p.name, max(max(c["max_abs_y"].values()) for c in read(p)["checks"]))
            for p in BASE.glob("*.json")
        ],
    )
