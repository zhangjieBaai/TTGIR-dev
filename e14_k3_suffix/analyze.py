"""Rebuild paired metrics and verify the freeze without launching CUDA."""

import hashlib
import json
import re
from pathlib import Path
from statistics import median

import numpy as np

from patch import fold

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def compare(rows, baseline, candidate, seed):
    ratios = [row[baseline] / row[candidate] for row in rows]
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(ratios, (10000, len(ratios))), axis=1)
    return dict(
        baseline=baseline,
        candidate=candidate,
        speedup=median(ratios),
        wins=sum(x > 1 for x in ratios),
        confidence_95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def analyze():
    gather = read("run_101.json")
    direct = read("strong.json")
    for sweep in (gather, direct):
        assert min(sweep["med"], key=sweep["med"].get) == sweep["winner"]
    src = gather["winner"]
    tag = src.removeprefix("src_")
    replay, narrow = "replay_" + tag, "narrow_" + tag
    parent = (ROOT / "parent.ttgir").read_text()
    assert parent == (ROOT / f"{replay}.ttgir").read_text()
    assert parent == (ROOT / "artifacts" / f"{src}.ttgir").read_text()
    assert fold(parent) == (ROOT / f"{narrow}.ttgir").read_text()
    for seed in (202, 303):
        data = read(f"run_{seed}.json")
        rows = data["raw"]["us"]
        assert len(rows) == 15
        meta = data["meta"]
        assert meta[src] == meta[replay] == gather["meta"][src]
        assert meta["best_direct"] == direct["meta"][direct["winner"]]
        for key, value in meta.items():
            sass = (ROOT / "artifacts" / f"{key}.sass").read_text()
            words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
            assert (
                words
                and hashlib.sha256("".join(words).encode()).hexdigest() == value["code"]
            )
        for key in (replay, narrow):
            assert all(data["exact_match"][key])
        aa = median(abs(row[src] / row[replay] - 1) for row in rows)
        main = compare(rows, src, narrow, seed)
        assert aa == data["aa"] and main["speedup"] == data["ratio"]
        passed = (
            aa <= 0.02
            and main["speedup"] >= 1 + max(0.03, 2 * aa)
            and main["wins"] >= 12
        )
        yield dict(
            seed=seed,
            med_us={key: median(row[key] for row in rows) for key in meta},
            aa=aa,
            passed=passed,
            original=main,
            replay=compare(rows, replay, narrow, seed),
            same_direct=compare(rows, "same_direct", narrow, seed),
            best_direct=compare(rows, "best_direct", narrow, seed),
            same_direct_code=meta[narrow]["code"] == meta["same_direct"]["code"],
            errors=data["errors"],
        )


if __name__ == "__main__":
    result = json.dumps(list(analyze()), indent=2)
    (ROOT / "summary.json").write_text(result + "\n")
    print(result)
