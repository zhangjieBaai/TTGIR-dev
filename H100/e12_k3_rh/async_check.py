"""Follow-up: move the four original input loads to asynchronous shared copies."""

import json
import re
import sys

import torch
import triton

from bench import ART, kernels, measure, snapshot
from pipeline import pipelined
from source import ROOT, SM90


def build_async():
    parent = "k3_128_8_0"
    cases = kernels({parent})
    ks = {
        key: v
        for key, v in cases.items()
        if key.startswith(("k3_", "replay_", "both_"))
    }
    # Use the exact saved TTGIR rather than triton.compile's reprinted text.
    ir = (ART / "both_128_8_0.ttgir").read_text()
    for mode in ("bulk", "overlap"):
        name = f"{mode}_128_8_0"
        path = ART / (name + ".ttgir")
        path.write_text(pipelined(ir, mode == "overlap"))
        k = triton.compile(
            str(path), target=SM90, options=dict(num_warps=8, num_stages=1)
        )
        ptx = k.asm["ptx"]
        waits = re.findall(r"cp.async.wait_group\s+(\d+)", ptx)
        assert ptx.count("cp.async.commit_group") == 4
        assert waits == (["2", "0"] if mode == "overlap" else ["0"]), waits
        ks[name] = (k, 128, ())
    return ks


def run(seed):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    sel = json.loads((ROOT / "run_101.json").read_text())["points"]
    ks = build_async()
    res = dict(seed=seed, version=triton.__version__, device=snapshot(), points={})
    for n in (512, 1536):
        frozen = sel[str(n)]
        assert min(frozen["med"], key=frozen["med"].get) == "k3_128_8_0"
        # Keep the separately tuned split source comparison in the holdout.
        extra = kernels({frozen["chosen"][1]})
        res["points"][n] = measure(n, seed, 28, {**ks, **extra}, frozen)
    res["device_end"] = snapshot()
    (ROOT / f"async_{seed}.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
