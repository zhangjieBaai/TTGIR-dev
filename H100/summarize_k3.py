"""Verify the saved K3 rewrites, then recompute paired ratios without GPU access."""

import csv
import difflib
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from e12_k3_rh.pipeline import pipelined
from e12_k3_rh.rewrite import reuse
from e13_k3_tza.patch import variants as forward
from e14_k3_suffix.patch import fold
from e15_k3_chain.chain import variants as chain
from summarize import compare

ROOT = Path(__file__).resolve().parent
RH = ROOT / "e12_k3_rh"
TZA = ROOT / "e13_k3_tza"
SUFFIX = ROOT / "e14_k3_suffix"
CHAIN = ROOT / "e15_k3_chain"


def read(path):
    return json.loads(path.read_text())


def fastest(search, prefix=""):
    times = search["med"]
    return min((k for k in times if k.startswith(prefix)), key=times.get)


@lru_cache(None)
def machine_hash(path):
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", path.read_text())
    assert words, path
    return hashlib.sha256("".join(words).encode()).hexdigest()


def check_code(folder, metadata):
    for name, item in metadata.items():
        assert machine_hash(folder / (name + ".sass")) == item["code"], (folder, name)


def record(path, exp, n, parent, variant, replay, point, expected, role, alt=None):
    d = read(path)
    m = point["meta"]
    folder = {
        "E12": RH / "artifacts",
        "E12-idle": RH / "idle",
        "E13": TZA,
        "E14": SUFFIX / "artifacts",
        "E15": CHAIN,
    }[exp]
    check_code(folder, m)
    assert m[parent]["code"] == m[replay]["code"] == expected["code"]
    rows = point["raw"]["us"]
    out = compare(exp, n, d["seed"], rows, parent, variant, (parent, replay))
    rng = np.random.default_rng(d["seed"])
    ratios = [r[parent] / r[variant] for r in rows]
    low, high = np.quantile(
        np.median(rng.choice(ratios, (10000, 15)), axis=1), [0.025, 0.975]
    )
    return dict(
        **out,
        role=role,
        low=low,
        high=high,
        alt_source=alt or "",
        alt_us=median(r[alt] for r in rows) if alt else "",
        alt_over_variant=median(r[alt] / r[variant] for r in rows) if alt else "",
        source_file=str(path.relative_to(ROOT)),
    )


def diff(name, source, destination):
    (RH / name).write_text(
        "".join(
            difflib.unified_diff(
                (RH / "artifacts" / source).read_text().splitlines(True),
                (RH / "artifacts" / destination).read_text().splitlines(True),
                fromfile=source,
                tofile=destination,
            )
        )
    )


def rh_rows():
    frozen = read(RH / "run_101.json")["points"]
    for path in sorted(RH.glob("*.json")):
        if path.stem in ("resources", "run_101") or not path.stem.startswith(
            ("run_", "async_")
        ):
            continue
        for n, p in read(path)["points"].items():
            f = frozen[n]
            parent, alt = f["chosen"]
            assert parent == fastest(f, "k3_") and alt == fastest(f, "split_")
            tag = parent.split("_", 1)[1]
            bn = int(tag.split("_")[0])

            def ir(k):
                return (RH / "artifacts" / f"{k}_{tag}.ttgir").read_text()

            original = ir("k3")
            assert ir("replay") == original
            for mode in (
                ["bulk", "overlap"]
                if path.stem.startswith("async")
                else ["both", "h", "dh"]
            ):
                if mode in ("bulk", "overlap"):
                    target = pipelined(ir("both"), mode == "overlap")
                    role = "pipeline"
                else:
                    target = reuse(original, bn, mode)
                    role = (
                        "main"
                        if mode == "both" and fastest(f) == parent
                        else "ablation"
                    )
                assert target == ir(mode)
                if mode == "both":
                    diff(f"views_{tag}.diff", f"k3_{tag}.ttgir", f"both_{tag}.ttgir")
                elif mode == "overlap":
                    diff(
                        f"async_{tag}.diff", f"both_{tag}.ttgir", f"overlap_{tag}.ttgir"
                    )
                    diff(f"full_{tag}.diff", f"k3_{tag}.ttgir", f"overlap_{tag}.ttgir")
                yield record(
                    path,
                    "E12",
                    n,
                    parent,
                    mode + "_" + tag,
                    "replay_" + tag,
                    p,
                    f["meta"][parent],
                    role,
                    alt,
                )


def idle_rows():
    idle = RH / "idle"
    frozen = read(idle / "run_101.json")["points"]
    for path in sorted(idle.glob("run_*.json")):
        if path.stem == "run_101":
            continue
        for n, point in read(path)["points"].items():
            f = frozen[n]
            parent, alt = f["chosen"]
            assert len(f["med"]) == f["checked"] == 44 and point["checked"] == 6
            assert parent == fastest(f, "k3_") and alt == fastest(f, "split_")
            assert parent == "k3_128_8_0"
            assert (idle / (parent + ".ttgir")).read_bytes() == (
                RH / "artifacts" / (parent + ".ttgir")
            ).read_bytes()
            prev = read(RH / "async_707.json")["points"][n]["meta"]
            for mode in ["both", "bulk", "overlap"]:
                variant = parent.replace("k3", mode)
                assert point["meta"][variant] == prev[variant]
                yield record(
                    path,
                    "E12-idle",
                    n,
                    parent,
                    variant,
                    parent.replace("k3", "replay"),
                    point,
                    f["meta"][parent],
                    "main" if fastest(f) == parent else "ablation",
                    alt,
                )


def other_rows():
    for folder, exp, count, primary, alt in [
        (TZA, "E13", 1024, "stay", "fused_"),
        (SUFFIX, "E14", 512, "narrow", "best_direct"),
    ]:
        search = read(folder / "run_101.json")
        parent = fastest(search)
        tag = parent.split("_", 1)[1]
        original = (folder / "parent.ttgir").read_text()
        assert original == (folder / f"replay_{tag}.ttgir").read_text()
        variants = (
            forward(original, int(tag.split("_")[1]))
            if folder == TZA
            else {"narrow": fold(original)}
        )
        for path in sorted(folder.glob("run_*.json")):
            p = read(path)
            if p["seed"] in (101, 102):
                continue
            assert p.get("batch", p.get("slots")) == count
            for mode, target in variants.items():
                if mode == "replay":
                    continue
                name = mode + "_" + tag
                assert (folder / f"{name}.ttgir").read_text() == target
                assert next(k for k in p["med"] if k.startswith(alt)) == (
                    fastest(read(TZA / "run_102.json"))
                    if folder == TZA
                    else "best_direct"
                )
                yield record(
                    path,
                    exp,
                    count,
                    parent,
                    name,
                    "replay_" + tag,
                    p,
                    search["meta"][parent],
                    "main" if mode == primary else "ablation",
                    next(k for k in p["med"] if k.startswith(alt)),
                )
    search = read(TZA / "run_102.json")
    original = (TZA / "fused.ttgir").read_text()
    for mode, target in chain(original).items():
        assert (CHAIN / f"{mode}.ttgir").read_text() == target
        if mode == "replay":
            continue
        for path in sorted(CHAIN.glob("run_*.json")):
            p = read(path)
            assert fastest(search) == p["revision"]
            yield record(
                path,
                "E15",
                p["batch"],
                "fused",
                mode,
                "replay",
                p,
                search["meta"][p["revision"]],
                "followup",
            )


if __name__ == "__main__":
    for control in (RH / "gluon_async").glob("run_*.json"):
        info = read(control)
        check_code(control.parent, info["meta"])
        assert all(all(bits) for run in info["dense"].values() for bits in run.values())
        assert info["meta"]["k3"] == info["meta"]["replay"]
    rows = [*rh_rows(), *idle_rows(), *other_rows()]
    rows.sort(
        key=lambda r: (r["experiment"], int(r["point"]), r["seed"], r["candidate"])
    )
    with (ROOT / "k3_same_parent.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["role"] != "ablation":
            print(
                r["experiment"],
                r["point"],
                r["seed"],
                r["candidate"],
                *[round(r[k], 4) for k in ["base_us", "candidate_us", "speedup", "aa"]],
                r["wins"],
                r["status"],
            )
