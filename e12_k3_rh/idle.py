"""A separate all-44 search and retrospective holdout when the node is free."""

import json
import sys

import torch
import triton

import bench
from async_check import build_async
from source import ROOT, candidates, compile_source

OUT = ROOT / "idle"
OUT.mkdir(exist_ok=True)


def run(seed):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    data = dict(
        seed=seed, version=triton.__version__, device=bench.snapshot(), points={}
    )
    if seed == 101:
        assert torch.cuda.mem_get_info()[0] > 16 * 1024**3
        ks = {
            name: (compile_source(bn, w, early, split=split), bn, (bn, early, split))
            for name, (bn, w, early, split) in candidates()
        }
        bench.ART = OUT
        for n in (512, 1536):
            data["points"][n] = bench.measure(n, seed, 4, ks, None)
    else:
        selection = json.loads((OUT / "run_101.json").read_text())["points"]
        ks = build_async()
        bench.ART = OUT
        for n in (512, 1536):
            f = selection[str(n)]
            parent, split = f["chosen"]
            assert parent == "k3_128_8_0"
            assert (OUT / (parent + ".ttgir")).read_bytes() == (
                ROOT / "artifacts" / (parent + ".ttgir")
            ).read_bytes()
            controls = bench.kernels({split})
            assert split in controls
            data["points"][n] = bench.measure(n, seed, 28, {**ks, **controls}, f)
    data["device_end"] = bench.snapshot()
    (OUT / f"run_{seed}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
