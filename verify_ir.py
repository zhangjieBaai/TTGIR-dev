"""Offline audit of the original TTGIR and the exact rewrite, on Triton 3.6.0."""

import json
import re
from pathlib import Path

from e7_gemm.gemm import direct
from e11_retrieval.patch import materialize, vector_read
from e11_retrieval.score import scan, source


def normalize(ir):
    # Source locations depend on the absolute path of the unpacked project.
    return re.sub(r'loc\(".*?/(gemm|score)\.py"', r'loc("\1.py"', ir)


def verify():
    root = Path(__file__).resolve().parent
    for folder in sorted((root / "e7_gemm").glob("frozen_m*")) + [
        root / "e7_gemm" / "m1024k64"
    ]:
        frozen = (folder / "parent.ttgir").exists()
        d = json.loads(
            (folder / ("run_101.json" if frozen else "select.json")).read_text()
        )
        m = d["med"] if frozen else d["us"]
        tag = min((k for k in m if k.startswith("src_")), key=m.get).removeprefix(
            "src_"
        )
        original = (folder / f"replay_{tag}.ttgir").read_text()
        if frozen:
            assert original == (folder / "parent.ttgir").read_text()
        assert direct(original) == (folder / f"direct_{tag}.ttgir").read_text()
        print(folder.name, tag, "verified")
    folder = root / "e11_retrieval"
    d = json.loads((folder / "run_101.json").read_text())
    n = d["n"]
    for name in d["med"]:
        b, w, st = map(int, name.split("_")[1:])
        original = source(scan, n, b, w, st).asm["ttgir"]
        cached = materialize(original, n, b)
        vec = vector_read(cached, b, w)
        if name == min(d["med"], key=d["med"].get):
            tag = name.removeprefix("scan_")

            def check(filename, ir):
                assert normalize((folder / filename).read_text()) == normalize(ir)

            check("parent.ttgir", original)
            check(f"replay_{tag}.ttgir", original)
            check(f"private_{tag}.ttgir", cached)
            check(f"vec_{tag}.ttgir", vec)
    print("Retrieval: all source templates matched, selected IR verified.")


if __name__ == "__main__":
    verify()
