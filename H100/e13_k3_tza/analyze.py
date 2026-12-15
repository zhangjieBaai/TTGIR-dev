import csv
import difflib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def summary(seed):
    data = json.loads((ROOT / f"run_{seed}.json").read_text())
    names = data["med"]
    raw = data["raw"]["us"]
    arr = {k.partition("_")[0]: np.asarray([r[k] for r in raw]) for k in names}
    aa = np.median(abs(arr["src"] / arr["replay"] - 1))
    rng = np.random.default_rng(seed)
    for base, candidate in [
        ("src", "stay"),
        ("src", "direct"),
        ("src", "fused"),
        ("fused", "stay"),
        ("fused", "direct"),
    ]:
        a = arr[base]
        b = arr[candidate]
        ratio = a / b
        low, high = np.quantile(
            np.median(rng.choice(ratio, (10000, len(ratio))), axis=1), [0.025, 0.975]
        )
        yield dict(
            seed=seed,
            base=base,
            variant=candidate,
            base_us=np.median(a),
            variant_us=np.median(b),
            speedup=np.median(ratio),
            wins=int((ratio > 1).sum()),
            aa=aa,
            low=low,
            high=high,
        )


if __name__ == "__main__":
    seeds = list(map(int, sys.argv[1:])) or [202, 303]
    rows = [r for seed in seeds for r in summary(seed)]
    with (ROOT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    parent = json.loads((ROOT / "run_101.json").read_text())["med"]
    tag = min(parent, key=parent.get).partition("_")[2]
    for variant in ["stay", "direct"]:
        path = ROOT / f"{variant}_{tag}.ttgir"
        (ROOT / f"{variant}.diff").write_text(
            "".join(
                difflib.unified_diff(
                    (ROOT / "parent.ttgir").read_text().splitlines(True),
                    path.read_text().splitlines(True),
                    fromfile="parent.ttgir",
                    tofile=path.name,
                )
            )
        )
