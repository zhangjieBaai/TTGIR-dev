"""Test just the fixed after_load rule on previously unseen shapes."""

import tempfile
from pathlib import Path

from bench import start, tune
from state_pass import SHAPES, folder_for
from summarize import read

from .run import ROOT, experiment

if __name__ == "__main__":
    start()
    with tempfile.TemporaryDirectory() as tmp:
        for shape in read(ROOT / "unseen.json"):
            assert shape not in SHAPES
            folder = ROOT / folder_for(shape).name
            if not (folder / "selection.json").exists():
                tune("state", shape, folder, Path(tmp))
            for seed in (941, 942):
                if not (folder / f"unseen{seed}.json").exists():
                    experiment(shape, seed, Path(tmp), "unseen")
