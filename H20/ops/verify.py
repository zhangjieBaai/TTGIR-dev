"""Recreate every patch on the CPU using meta tensors and frozen signatures."""

import difflib
import hashlib
import json
import re

from cases import PLAN, ROOT, Case, configs
from further import candidates
from transforms import variants


def reconstruct(folder, op, shape):
    selection = json.loads((folder / "selection.json").read_text())
    cfg = selection["config"]
    assert {tuple(x) for x in configs(op, shape)} == {
        tuple(map(int, k.split("_")))
        for k in [*selection["med"], *selection["failures"]]
    }
    case = Case(op, shape, 0, device="meta")
    grid, args = case.build(*cfg[:-2])
    assert selection["grid"] == list(grid)
    ir = (folder / "parent.ttgir").read_text()
    header = next(x for x in ir.splitlines() if "tt.func public @" in x)
    runtime = dict(re.findall(r"%(\w+): ([^ ,]+)", header))
    sig = {k: runtime.get(k, "constexpr") for k in case.jit.arg_names}
    assert len(sig) == len(args)
    patches = {}
    for path in sorted(folder.glob("*_*.json")):
        suite, seed = path.stem.rsplit("_", 1)
        if not seed.isdigit():
            continue
        if suite not in patches:
            if suite == "run":
                code = variants(op, ir, sig, args, shape, cfg)
            else:
                code = candidates(suite, op, ir, sig, args, shape, cfg)
            patches[suite] = dict(replay=ir, **code)
            if suite in ("control", "drain", "tail", "norm"):
                patches[suite]["constexpr"] = (folder / "constexpr.ttgir").read_text()
        rec = json.loads(path.read_text())
        hashes = {
            k: hashlib.sha256(v.encode()).hexdigest() for k, v in patches[suite].items()
        }
        assert rec["ir_sha256"] == hashes, (
            path,
            [k for k, v in hashes.items() if rec["ir_sha256"].get(k) != v],
        )
    if (folder / "selected.diff").exists():
        suite, key = json.loads((ROOT / "choices.json").read_text())[op]
        diff = difflib.unified_diff(
            ir.splitlines(True),
            patches[suite][key].splitlines(True),
            fromfile="parent.ttgir",
            tofile="selected.ttgir",
        )
        assert "".join(diff) == (folder / "selected.diff").read_text()
    return patches


if __name__ == "__main__":
    import sys

    count = 0
    plan = (
        json.loads((ROOT / "extension.json").read_text())
        if "--extension" in sys.argv
        else PLAN
    )
    for op, shapes in plan.items():
        for shape in shapes:
            folder = ROOT / op / "x".join(map(str, shape))
            patches = reconstruct(folder, op, shape)
            count += sum(len(row) - 1 for row in patches.values())
    print(count, "shape/variant pairs verified")
