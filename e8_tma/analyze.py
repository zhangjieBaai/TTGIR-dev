import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def scores(seed, n, rows, ref, aa, cand, other, rng):
    times = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    noise = np.median(abs(times[ref] / times[aa] - 1))
    for name in other:
        ratio = times[name] / times[cand]
        lo, hi = np.quantile(
            np.median(rng.choice(ratio, (10000, len(rows))), axis=1), [0.025, 0.975]
        )
        win = int((ratio > 1).sum())
        yield dict(
            seed=seed,
            n=n,
            ref=name,
            test=cand,
            ref_us=np.median(times[name]),
            test_us=np.median(times[cand]),
            ratio=np.median(ratio),
            lo=lo,
            hi=hi,
            aa=noise,
            wins=win,
            pass_gate=bool(
                noise <= 0.02
                and win >= 12
                and np.median(ratio) >= 1 + max(0.03, noise * 2)
            ),
        )


def summarize(seed):
    rng = np.random.default_rng(seed)
    if seed > 830:
        result = json.loads((ROOT / f"cache_{seed}.json").read_text())
        for buffers, p in result["points"].items():
            selection = list(
                dict.fromkeys(["serial", "gluon", "load_32_4_", p["best"]])
            )
            yield from scores(
                seed,
                "131072x" + buffers,
                p["samples"]["us"],
                "serial",
                "aa",
                "merged",
                selection,
                rng,
            )
        return
    sweep = seed > 820
    path = ROOT / f"{'sweep' if sweep else 'run'}_{seed}.json"
    data = json.loads(path.read_text())
    for n, p in data["points"].items():
        if sweep:
            arms = p["selection"]
            others = [
                arms["serial"],
                arms["direct"],
                arms["gluon"],
                arms["merged"].replace("merged", "serial"),
            ]
            yield from scores(
                seed,
                n,
                p["timing"]["us"],
                arms["serial"],
                "aa",
                arms["merged"],
                list(dict.fromkeys(others)),
                rng,
            )
        else:
            for key in ("single", "overlap", "both"):
                others = (
                    ["replay"]
                    if key != "both"
                    else ["replay", "manual", "single", "gluon", p["tma"], p["direct"]]
                )
                yield from scores(seed, n, p["us"], "base", "replay", key, others, rng)


if __name__ == "__main__":
    data = [
        r for seed in (818, 819, 828, 829, 838, 839, 840, 841) for r in summarize(seed)
    ]
    with (ROOT / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    for row in data:
        print(
            row["n"],
            row["seed"],
            row["ref"],
            row["test"],
            *[round(float(row[k]), 4) for k in ("ref_us", "test_us", "ratio", "aa")],
            row["pass_gate"],
        )
