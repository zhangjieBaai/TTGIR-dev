"""Test grouping a short final batch directly on the eight additional shapes."""

import tempfile
from pathlib import Path

from bench import start
from summarize import ROOT, read
from trial import run

if __name__ == "__main__":
    start()
    with tempfile.TemporaryDirectory() as tmp:
        for seed in (891, 892):
            for shape in read(ROOT / "extension.json")["passing"]:
                folder = ROOT / "passing" / "x".join(map(str, shape))
                if not (folder / f"remainder_{seed}.json").exists():
                    run("passing", shape, folder, Path(tmp), seed, "remainder")
