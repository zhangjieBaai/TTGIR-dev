import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "m1024k64"


def read(name):
    return json.loads((ROOT / name).read_text())


def compare(seed, file, pairs):
    data = read(f"{file}_{seed}.json")
    raw = data["raw"]["us"]
    arrays = {name: np.array([row[name] for row in raw]) for name in raw[0]}
    rng = np.random.default_rng(seed)
    for label, base, cand in pairs:
        a, b = arrays[base], arrays[cand]
        ratio = a / b
        low, high = np.quantile(
            np.median(rng.choice(ratio, (10000, len(ratio))), axis=1), [0.025, 0.975]
        )
        yield dict(
            seed=seed,
            comparison=label,
            base=base,
            candidate=cand,
            base_us=np.median(a),
            candidate_us=np.median(b),
            speedup=np.median(ratio),
            low=low,
            high=high,
            wins=int((ratio > 1).sum()),
            abs_ratio_deviation=np.median(abs(ratio - 1)),
        )


if __name__ == "__main__":
    a, b = read("select.json")["winners"]
    rows = []
    for seed in (202, 303):
        rows.extend(
            compare(
                seed,
                "run",
                [
                    ("source_first", a, a.replace("src", "direct")),
                    ("independent", a, b),
                    ("same_tile", b.replace("direct", "replay"), b),
                    ("AA", a, a.replace("src", "replay")),
                    ("AA2", b.replace("direct", "src"), b.replace("direct", "replay")),
                ],
            )
        )
        rows.extend(
            compare(
                seed,
                "gluon",
                [("gluon", "gluon", "direct"), ("AA_gluon", "direct", "repeat")],
            )
        )
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
