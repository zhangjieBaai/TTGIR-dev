"""Offline codegen, CPU verification, CUDA Graph screening, then holdouts."""

import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import triton

from projections import grouped, source, target

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from experiment import capture, sample, snapshot, timed  # noqa: E402


def configs(k):
    # Include both warp MMA and warpgroup MMA, plus a K-loop search.
    tiles = [
        (32, 32, 1),
        (32, 64, 1),
        (32, 64, 2),
        (64, 32, 2),
        (64, 64, 2),
        (64, 32, 4),
        (64, 64, 4),
        (64, 128, 4),
        (128, 64, 4),
        (128, 128, 4),
        (128, 128, 8),
    ]
    for m, n, w in tiles:
        for bk, stages in [(k, 1), (k // 2, 2), (k // 2, 3)]:
            yield (m, n, bk, w, stages)


def compile_all(n, k, folder, wanted=None):
    ks = {}
    for conf in configs(k):
        tag = "_".join(map(str, conf))
        if wanted and tag not in {s.split("_", 1)[1] for s in wanted}:
            continue
        sk = source(n, k, conf)
        ks["src_" + tag] = (conf, sk)
        if conf[2] != k or conf[3] < 4:
            continue
        base = sk.asm["ttgir"]
        if base.count(" = ttng.warp_group_dot ") != 2:
            continue
        for mode, ir in [
            ("replay", base),
            ("split", grouped(base, False)),
            ("merged", grouped(base, True)),
        ]:
            name = mode + "_" + tag
            path = folder / (name + ".ttgir")
            path.write_text(ir)
            t = triton.compile(
                str(path),
                target=target,
                options=dict(num_warps=conf[3], num_stages=conf[4]),
            )
            ptx = t.asm["ptx"]
            assert ptx.count("wgmma.commit_group") == (1 if mode == "merged" else 2)
            assert ptx.count("wgmma.wait_group") == (2 if mode == "replay" else 1)
            ks[name] = (conf, t)
    if wanted:
        return {key: ks[key] for key in wanted}
    return ks


def describe(ks, folder):
    meta = {}
    for name, (conf, k) in ks.items():
        ptx = k.asm["ptx"]
        path = folder / (name + ".cubin")
        path.write_bytes(k.asm["cubin"])
        path.with_suffix(".ptx").write_text(ptx)
        sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
        path.with_suffix(".sass").write_text(sass)
        words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
        assert words
        meta[name] = dict(
            commit=ptx.count("wgmma.commit_group"),
            wait=ptx.count("wgmma.wait_group"),
            mma=ptx.count("wgmma.mma_async"),
            depbar=len(re.findall(r"\bDEPBAR\b", sass)),
            hgmma=len(re.findall(r"\bHGMMA\b", sass)),
            shared=k.metadata.shared,
            code=hashlib.sha256("".join(words).encode()).hexdigest(),
        )
    return meta


def run(n, k, seed):
    folder = ROOT / f"n{n}k{k}"
    folder.mkdir(exist_ok=True)
    select = folder / "run_101.json"
    wanted = None if seed in (0, 101) else json.loads(select.read_text())["chosen"]
    ks = compile_all(n, k, folder, wanted)
    if seed == 0:
        stats = describe(
            {
                name: entry
                for name, entry in ks.items()
                if name.endswith(f"64_64_{k}_4_1")
            },
            folder,
        )
        (folder / "offline.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(n, k, len(ks), stats, flush=True)
        return

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(seed)
    device = snapshot()
    print(device, flush=True)
    cpu = [(torch.randn(shape) * 0.25).half() for shape in [(n, k), (k, n)] * 2]
    a, b, c, d = [t.double() for t in cpu]
    ref = (a @ b) * (c @ d)
    buf = torch.full((n + 2, n), -999.0, device="cuda", dtype=torch.float16)
    y = buf[1:-1]
    inputs = tuple(t.cuda() for t in cpu) + (y,)
    graphs = {}
    errors = {}
    identical = {}
    for name, (conf, kernel) in ks.items():
        bm, bn, bk, w, stages = conf
        launch = kernel[(n // bm, n // bn, 1)]
        args = inputs + ((n, k, bm, bn, bk) if name.startswith("src_") else ())
        y.fill_(float("nan"))
        launch(*args)
        result = y.cpu()
        torch.testing.assert_close(result.double(), ref, atol=5e-5, rtol=1e-3)
        assert (buf[[0, -1]] == -999.0).all()
        errors[name] = (result.double() - ref).abs().max().item()
        if name.startswith("src_"):
            identical[conf] = result
        else:
            assert torch.equal(result, identical[conf]), name
        graphs[name] = capture(launch, args)
    for g in graphs.values():
        timed(g, 4)
    raw = sample(
        graphs,
        list(graphs),
        5 if not wanted else 15,
        2 if not wanted else 15,
        random.Random(seed),
    )
    med = {name: float(np.median([row[name] for row in raw["us"]])) for name in ks}
    if not wanted:

        def best(prefix):
            return min(
                (name for name in graphs if name.startswith(prefix + "_")), key=med.get
            )

        tag = best("merged").split("_", 1)[1]
        best_split = best("split").split("_", 1)[1]
        wanted = list(
            dict.fromkeys(
                [best("src")]
                + [
                    prefix + "_" + s
                    for s in (tag, best_split)
                    for prefix in ["src", "replay", "split", "merged"]
                ]
            )
        )
    stats = describe({name: ks[name] for name in wanted}, folder)
    for name in wanted:
        kernel = ks[name][1]
        stats[name].update(regs=kernel.n_regs, spills=kernel.n_spills)
        if name.startswith("replay"):
            assert stats[name]["code"] == stats[name.replace("replay", "src")]["code"]
    record = dict(
        seed=seed,
        n=n,
        k=k,
        version=triton.__version__,
        device=device,
        device_end=snapshot(),
        chosen=wanted,
        meta=stats,
        errors=errors,
        raw=raw,
        med=med,
    )
    (folder / f"run_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(n, k, seed, {name: round(med[name], 3) for name in wanted}, flush=True)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
