"""Compute paired reference/candidate speedups from raw CUDA event data."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def analyze(seed):
    data = json.loads((ROOT / f"run_{seed}.json").read_text())
    raw = data["raw"]["us"]
    samples = {name: np.array([x[name] for x in raw]) for name in raw[0]}
    rng = np.random.default_rng(seed)
    aa = float(np.median(abs(samples["stage4"] / samples["wait4"] - 1)))
    for name, s in sorted(samples.items()):
        ratio = samples["wait4"] / s
        lo, hi = np.quantile(
            np.median(rng.choice(ratio, (10000, len(ratio))), axis=1), [0.025, 0.975]
        )
        yield dict(
            seed=seed,
            variant=name,
            us=np.median(s),
            speedup=np.median(ratio),
            lo=lo,
            hi=hi,
            aa=aa,
            wins=int((ratio > 1).sum()),
        )


if __name__ == "__main__":
    seeds = list(map(int, sys.argv[1:])) or [802, 913]
    rows = [row for seed in seeds for row in analyze(seed)]
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
