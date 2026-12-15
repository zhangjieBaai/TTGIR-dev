"""Choose source first. Only rewrite the exact TTGIR of the winning source."""

import json
import random
import sys

import numpy as np
import torch
import triton

from gemm import ROOT, direct, source
from run import capture, configs, describe, sample, snapshot, timed


def run(m, k, seed):
    select = seed == 101
    path = ROOT / f"frozen_m{m}k{k}"
    path.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    device = snapshot()
    a, b = [torch.randn(shape).half() for shape in [(m, k), (k, m)]]
    ref = a.double() @ b.double()
    x, y, z = a.cuda(), b.cuda(), torch.empty((m, m), device="cuda")
    if select:
        choices = [conf for conf in configs() if conf[2] <= k]
    else:
        base = json.loads((path / "run_101.json").read_text())
        choices = [tuple(base["config"])]
    kernels = {}
    graphs = {}
    errors = {}

    def add(key, program):
        launch = program[(m // bm, m // bn, 1)]
        args = (x, y, z) + ((m, m, k, bm, bn, bk) if key.startswith("src_") else ())
        z.fill_(float("nan"))
        launch(*args)
        got = z.cpu().double()
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
        errors[key] = (got - ref).abs().max().item()
        graphs[key] = capture(launch, args)
        kernels[key] = program

    for conf in choices:
        bm, bn, bk, w, s = conf
        tag = "_".join(map(str, conf))
        p = source((m, m, k), conf)
        add("src_" + tag, p)
        if select:
            continue
        ir = p.asm["ttgir"]
        assert ir == (path / "parent.ttgir").read_text()
        for variant, text in [("replay", ir), ("direct", direct(ir))]:
            f = path / (variant + "_" + tag + ".ttgir")
            f.write_text(text)
            add(f.stem, triton.compile(str(f), options=dict(num_warps=w, num_stages=s)))
    for g in graphs.values():
        timed(g, 3)
    raw = sample(
        graphs,
        list(graphs),
        7 if select else 15,
        3 if select else 30,
        random.Random(seed),
    )
    med = {key: float(np.median([r[key] for r in raw["us"]])) for key in graphs}
    winner = min([key for key in graphs if key.startswith("src_")], key=med.get)
    if select:
        (path / "parent.ttgir").write_text(kernels[winner].asm["ttgir"])
    meta = {
        key: describe(path.name + "/" + key, kernels[key])
        for key in ([winner] if select else graphs)
    }
    if not select:
        assert meta[winner] == meta["replay_" + tag] == base["meta"][winner]
    rec = dict(
        seed=seed,
        version=triton.__version__,
        device=device,
        device_end=snapshot(),
        config=list(map(int, winner.split("_")[1:])),
        parent=winner,
        med=med,
        raw=raw,
        errors=errors,
        meta=meta,
    )
    (path / f"run_{seed}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(
        m, k, seed, len(graphs), {key: round(med[key], 3) for key in meta}, flush=True
    )


if __name__ == "__main__":
    for dims in [(1024, 32), (2048, 32), (2048, 64), (1024, 128)]:
        run(*dims, int(sys.argv[1]))
