"""Filter only the high per-thread stack outliers before any device launch."""

import json
import re
import subprocess
import tempfile

from source import ROOT, candidates, compile_source


def inspect():
    records = {}
    for key, (bn, w, early, split) in candidates():
        k = compile_source(bn, w, early, split=split)
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(k.asm["cubin"])
            f.flush()
            asm = subprocess.check_output(
                ["cuobjdump", "-res-usage", f.name], text=True
            )
        reg, stack = map(int, re.search(r"REG:(\d+) STACK:(\d+)", asm).groups())
        records[key] = dict(reg=reg, stack=stack, include=stack <= 1200)
    (ROOT / "resources.json").write_text(json.dumps(records, indent=2) + "\n")
    print("excluded", [key for key, v in records.items() if not v["include"]])


if __name__ == "__main__":
    inspect()
