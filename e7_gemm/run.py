"""Source tuning and TTGIR post-optimization at fixed shape."""

import hashlib
import json
import os
import random
import re
import subprocess
import sys

import numpy as np
import torch
import triton

from gemm import ROOT, direct, source

sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from experiment import capture, sample, snapshot, timed  # noqa: E402


def configs():
    for m, n, w in [
        (32, 32, 1),
        (32, 64, 1),
        (32, 64, 2),
        (64, 32, 2),
        (64, 64, 2),
        (64, 64, 4),
        (64, 128, 4),
        (128, 64, 4),
        (128, 128, 4),
        (128, 128, 8),
    ]:
        for k, s in [(16, 3), (32, 2), (32, 3), (64, 1), (64, 3)]:
            yield (m, n, k, w, s)


def describe(name, k):
    path = ROOT / f"{name}.cubin"
    path.write_bytes(k.asm["cubin"])
    path.with_suffix(".ptx").write_text(k.asm["ptx"])
    asm = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    path.with_suffix(".sass").write_text(asm)
    enc = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", asm)
    assert enc
    return dict(
        regs=k.n_regs,
        spills=k.n_spills,
        shared=k.metadata.shared,
        code=hashlib.sha256("".join(enc).encode()).hexdigest(),
        counts={
            op: len(re.findall(r"\b" + op + r"\b", asm))
            for op in ("LDS", "STS", "STG", "BAR")
        },
    )


def experiment(n, k, seed, select):
    m = n
    shape = (m, n, k)
    folder = ROOT / f"m{m}k{k}"
    folder.mkdir(exist_ok=True)
    before = snapshot()
    torch.manual_seed(seed)
    a, b = torch.randn((m, k)).half(), torch.randn((k, n)).half()
    ref = a.double() @ b.double()
    x, y, c = (
        a.cuda(),
        b.cuda(),
        torch.empty((m, n), dtype=torch.float32, device="cuda"),
    )
    runs = {}
    kernels = {}
    errors = {}
    rejected = {}
    rng = random.Random(seed)

    def add(name, conf, kernel):
        bm, bn, bk, _, _ = conf
        launch = kernel[(m // bm, n // bn, 1)]
        tail = (m, n, k, bm, bn, bk) if name.startswith("src_") else ()
        args = (x, y, c, *tail)
        c.fill_(float("nan"))
        launch(*args)
        got = c.cpu().double()
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
        errors[name] = (got - ref).abs().max().item()
        runs[name] = capture(launch, args)
        kernels[name] = kernel

    choices = list(configs())
    if not select:
        picked = json.loads((folder / "select.json").read_text())
        choices = [tuple(v) for v in picked["choices"]]

    def code(conf):
        return "_".join(map(str, conf))

    for conf in choices:
        bm, bn, bk, warps, stages = conf
        if bk > k:
            continue
        tag = code(conf)
        sk = source(shape, conf)
        add("src_" + tag, conf, sk)
        ir = sk.asm["ttgir"]
        if not select:
            path = folder / f"replay_{tag}.ttgir"
            path.write_text(ir)
            add(
                "replay_" + tag,
                conf,
                triton.compile(
                    str(path), options=dict(num_warps=warps, num_stages=stages)
                ),
            )
        try:
            changed = direct(ir)
        except AssertionError:
            rejected[tag] = "No isolated MMA output conversion"
            continue
        path = folder / f"direct_{tag}.ttgir"
        if not select:
            assert path.read_text() == changed
        path.write_text(changed)
        add(
            "direct_" + tag,
            conf,
            triton.compile(str(path), options=dict(num_warps=warps, num_stages=stages)),
        )
        if select:
            print("ready", tag, flush=True)
    for g in runs.values():
        timed(g, 5 if select else 100)
    raw = sample(runs, list(runs), 5 if select else 15, 3 if select else 30, rng)
    meds = {name: float(np.median([row[name] for row in raw["us"]])) for name in runs}
    result = dict(
        device=before,
        seed=seed,
        shape=shape,
        version=triton.__version__,
        rejected=rejected,
        raw=raw,
        errors=errors,
        us=meds,
    )
    if select:
        winners = []
        for group in ("src_", "direct_"):
            rank = sorted((v, key) for key, v in meds.items() if key.startswith(group))
            print(rank[:6])
            winners.append(rank[0][1])
        result["winners"] = winners
        result["choices"] = [
            list(map(int, tag.split("_")))
            for tag in dict.fromkeys(x.partition("_")[2] for x in winners)
        ]
    else:
        result["meta"] = {
            key: describe(folder.name + "/" + key, v) for key, v in kernels.items()
        }
        for conf in choices:
            tag = code(conf)
            assert result["meta"]["src_" + tag] == result["meta"]["replay_" + tag]
        print(meds)
    result["device_end"] = snapshot()
    result["alloc_peak"] = torch.cuda.max_memory_reserved()
    (folder / ("select.json" if select else f"run_{seed}.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2" and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    n, k, seed = map(int, sys.argv[1:])
    experiment(n, k, seed, seed == 101)
