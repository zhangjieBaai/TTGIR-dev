import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def summarize(seed):
    raw = json.loads((ROOT / f"run_{seed}.json").read_text())
    rng = np.random.default_rng(seed)
    for n, point in raw["points"].items():
        if "us" not in point:
            continue
        us = {key: np.array([r[key] for r in point["us"]]) for key in point["us"][0]}
        aa = np.median(abs(us["dual"] / us["repeat"] - 1))
        ratio = us["dual"] / us["reuse"]
        ci = np.quantile(
            np.median(rng.choice(ratio, (10000, len(ratio))), axis=1), [0.025, 0.975]
        )
        yield dict(
            seed=seed,
            programs=n,
            **{k: np.median(v) for k, v in us.items()},
            speedup=np.median(ratio),
            lo=ci[0],
            hi=ci[1],
            aa=aa,
            wins=int((ratio > 1).sum()),
        )


if __name__ == "__main__":
    rows = [row for seed in (411, 512, 613, 714) for row in summarize(seed)]
    with (ROOT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
