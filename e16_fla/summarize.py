"""Reproduce timing summaries and validate saved TTGIR/SASS, using only Python stdlib."""

import csv
import difflib
import hashlib
import json
import re
import statistics as stats
from pathlib import Path

from rewrite import variants

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def verify_intervals(data):
    assert data["launches_per_sample"] == 4
    for row, block in zip(data["us"], data["intervals"], strict=True):
        for key, val in row.items():
            values = [x for name, x in block if name == key]
            assert len(values) == (11 if "chosen" in data else 31)
            assert stats.median(values) == val
    assert data["med"] == {
        k: stats.median(r[k] for r in data["us"]) for k in data["med"]
    }


def verify_parent(folder, sel):
    winner = min(sel["med"], key=sel["med"].get)
    assert winner == sel["chosen"]
    assert list(map(int, re.findall(r"\d+", winner))) == sel["config"]
    ir = (folder / "parent.ttgir").read_text()
    for tag, target in variants(ir).items():
        assert target == (folder / (tag + ".ttgir")).read_text()
        if tag in ("tri", "both"):
            (folder / (tag + ".diff")).write_text(
                "".join(
                    difflib.unified_diff(
                        ir.splitlines(True),
                        target.splitlines(True),
                        fromfile="parent.ttgir",
                        tofile=tag + ".ttgir",
                    )
                )
            )


def rows(folder):
    sel = read(folder / "selection.json")
    verify_parent(folder, sel)
    if "intervals" in sel:
        verify_intervals(sel)
    for path in sorted(folder.glob("*.json")):
        if path.stem == "selection":
            continue
        d = read(path)
        full = path.name.startswith("full")
        if "intervals" in d:
            verify_intervals(d)
        assert d["shape"] == sel["shape"] and len(d["us"]) == 15
        if not full:
            assert d["metadata"]["parent"] == sel["parent"] == d["metadata"]["replay"]
            assert d["config"] == sel["config"]
            for tag, v in d["metadata"].items():
                words = re.findall(
                    r"/\* (0x[0-9a-fA-F]{16}) \*/",
                    (folder / (tag + ".sass")).read_text(),
                )
                assert (
                    v["sass_hash"]
                    == hashlib.sha256("".join(words).encode()).hexdigest()
                )
            assert all(
                len(set(x["relative_l2"] for x in result.values())) == 1
                for result in d["errors"].values()
            )
        else:
            assert all(x == d["errors"]["parent"] for x in d["errors"].values())
        aa = stats.median(abs(r["parent"] / r["replay"] - 1) for r in d["us"])
        for tag in sorted(set(d["med"]) - {"parent", "replay"}):
            ratios = [r["parent"] / r[tag] for r in d["us"]]
            ratio = stats.median(ratios)
            wins = sum(x > 1 for x in ratios)
            status = (
                "noisy"
                if aa > 0.02
                else (
                    "pass" if ratio >= 1 + max(0.03, aa * 2) and wins >= 12 else "below"
                )
            )
            yield dict(
                operator="chunk_kda forward" if full else "chunk_kda_fwd_kernel_h_o",
                B_T_HV_K_V="x".join(map(str, d["shape"])),
                seed=d["seed"],
                winner=sel["chosen"],
                candidates=len(sel["med"]),
                variant=tag,
                source_us=d["med"]["parent"],
                ttgir_us=d["med"][tag],
                speedup=ratio,
                wins=wins,
                aa=aa,
                status=status,
                source=str(path.relative_to(ROOT)),
            )


if __name__ == "__main__":
    for name, prefix in [("results", "k"), ("pilot", "pilot")]:
        data = [r for k in (64, 128) for r in rows(ROOT / f"{prefix}{k}")]
        with (ROOT / f"{name}.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        for r in data:
            if name == "results" and r["variant"] in ("both", "tri"):
                print(
                    r["source"],
                    r["variant"],
                    *[
                        round(r[k], 4)
                        for k in ("source_us", "ttgir_us", "speedup", "aa")
                    ],
                    r["wins"],
                    r["status"],
                )
