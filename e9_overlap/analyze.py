"""Collect paired test data without access to a GPU."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load():
    for path in sorted(ROOT.glob("run_*.json")):
        report = json.loads(path.read_text())
        for size, d in report["results"].items():
            s = d["summary"]
            m = d["meta"]
            yield dict(
                seed=report["seed"],
                size=size,
                aa=s["aa"],
                **{k + "_us": v for k, v in s["medians"].items()},
                **{k: v["ratio"] for k, v in s.items() if "_over_" in k},
                wins=s["tl_over_reg"]["wins"],
                same_gluon=m["gluon"]["code"] == m["reg"]["code"],
                max_abs=max(x["max_abs"] for x in m.values()),
                smem_replay=m["replay"]["smem"],
                smem_reg=m["reg"]["smem"]
            )


if __name__ == "__main__":
    rows = list(load())
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(
            row["seed"],
            row["size"],
            *(
                round(row[k], 4)
                for k in (
                    "aa",
                    "tl_us",
                    "reg_us",
                    "tl_over_reg",
                    "replay_over_reg",
                    "tl_over_post",
                    "gluon_over_reg",
                )
            ),
            row["wins"],
            row["same_gluon"]
        )
