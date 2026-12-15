"""Recompute per-experiment paired effects from the original CUDA Event samples."""

import csv
import json
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text())


def compare(name, point, seed, data, base, candidate, aa):
    assert len(data) == 15
    ratios = [r[base] / r[candidate] for r in data]
    noise = stats.median(abs(r[aa[0]] / r[aa[1]] - 1) for r in data)
    gain = stats.median(ratios)
    wins = sum(x > 1 for x in ratios)
    return dict(
        experiment=name,
        point=point,
        seed=seed,
        base=base,
        candidate=candidate,
        base_us=stats.median(r[base] for r in data),
        candidate_us=stats.median(r[candidate] for r in data),
        speedup=gain,
        aa=noise,
        wins=wins,
        status=(
            "noisy"
            if noise > 0.02
            else "pass" if wins >= 12 and gain >= 1 + max(0.03, 2 * noise) else "below"
        ),
    )


def all_rows():
    for seed in (202, 303, 805):
        prefix = "replica/" if seed == 805 else ""
        run = read(f"e1_rope/results/{prefix}run_{seed}.json")
        for n, point in run["points"].items():
            for tag, value in point.items():
                if not isinstance(value, dict):
                    continue
                for base in (tag + "_adjacent", point["tle"], point["paired"]):
                    yield compare(
                        "E1",
                        n + "_" + tag,
                        seed,
                        value["us"],
                        base,
                        tag + "_split",
                        (tag + "_source", tag + "_replay"),
                    )
    for seed in (411, 512, 613, 714, 906):
        prefix = "replica/" if seed == 906 else ""
        for n, point in read(f"e2_scratch/{prefix}run_{seed}.json")["points"].items():
            if "us" in point:
                for base in ("dual", "workspace", "direct"):
                    yield compare(
                        "E2", n, seed, point["us"], base, "reuse", ("dual", "repeat")
                    )
    for seed in (802, 913):
        x = read(f"e3_async/run_{seed}.json")
        for test in ("wait2", "wait0", "stage5"):
            yield compare(
                "E3", "1024^3", seed, x["raw"]["us"], "wait4", test, ("stage4", "wait4")
            )
    for seed in (831, 932):
        x = read(f"e4_smem/run_{seed}.json")
        for n, p in x["samples"].items():
            for base in ("replay", "natural", "plain"):
                yield compare(
                    "E4", n, seed, p["us"], base, "short", ("source", "replay")
                )
    for seed in (501, 502):
        x = read(f"e5_token/run_{seed}.json")
        for p in x["runs"]:
            if "samples_us" not in p:
                continue
            for base, test in (
                ("replay", "tokens"),
                ("replay", "vec"),
                ("hint", "vec"),
            ):
                yield compare(
                    "E5",
                    p["rows"],
                    seed,
                    p["samples_us"],
                    base,
                    test,
                    ("gluon", "replay"),
                )


if __name__ == "__main__":
    rows = list(all_rows())
    with (ROOT / "comparisons.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"{len(rows)} paired comparisons, including {sum(r['status'] == 'noisy' for r in rows)} noisy controls"
    )
