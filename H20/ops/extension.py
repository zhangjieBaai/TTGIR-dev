"""Independent shape extension to masked reductions and odd trip counts."""

import json
import tempfile
from pathlib import Path

from bench import start, tune
from cases import ROOT
from trial import run

if __name__ == "__main__":
    start()
    plan = json.loads((ROOT / "extension.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        for op, shapes in plan.items():
            for shape in shapes:
                folder = ROOT / op / "x".join(map(str, shape))
                if not (folder / "selection.json").exists():
                    tune(op, shape, folder, Path(tmp))
                suite = (
                    "policy"
                    if op == "passing"
                    else "norm"
                    if op in ("ln", "ln1")
                    else "tail"
                )
                for seed in (851, 852):
                    if not (folder / f"{suite}_{seed}.json").exists():
                        run(op, shape, folder, Path(tmp), seed, suite)
