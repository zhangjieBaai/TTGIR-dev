import hashlib
import itertools
import json
import random
import re
import subprocess
import sys

import numpy as np
import torch
import triton

from patch import variants
from tza import ROOT, TARGET, compile_kernel

sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from experiment import capture, sample, snapshot, timed  # noqa: E402

BATCH = 1024


def describe(name, k):
    path = ROOT / f"{name}.cubin"
    path.write_bytes(k.asm["cubin"])
    path.with_suffix(".ptx").write_text(k.asm["ptx"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    path.with_suffix(".sass").write_text(sass)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert words
    return dict(
        regs=k.n_regs,
        spills=k.n_spills,
        shared=k.metadata.shared,
        code=hashlib.sha256("".join(words).encode()).hexdigest(),
        counts={
            op: len(re.findall(r"\b" + op + r"\b", sass))
            for op in ("LDG", "STG", "LDS", "STS", "BAR")
        },
    )


def data(seed):
    rng = torch.Generator().manual_seed(seed)
    a, z = (
        torch.randint(-32, 33, (BATCH, 64, 64), generator=rng)
        .float()
        .tril(-1)
        .div_(256)
        .bfloat16()
        for _ in range(2)
    )
    a.diagonal(dim1=-2, dim2=-1).fill_(1)
    at = a.double().transpose(-1, -2)
    pre = z.double() @ at
    mid = pre.bfloat16()
    ref = (at @ mid.double()).float()
    rounding_delta = ((at @ pre).float() - ref).abs().max().item()
    assert rounding_delta > 0
    x, y = a.cuda(), z.cuda()
    temp = torch.empty((BATCH + 2, 64, 64), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(temp, dtype=torch.float32)
    return x, y, temp, out, mid, ref, rounding_delta


def read(seed):
    d = json.loads((ROOT / f"run_{seed}.json").read_text())
    return min(d["med"], key=d["med"].get), d


def run(seed):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    scan = seed in (101, 102)
    record = dict(seed=seed, device=snapshot(), version=triton.__version__, batch=BATCH)
    x, y, temp, out, mid, ref, record["rounding_delta"] = data(seed)
    graphs, ks, errors = {}, {}, {}

    def add(name, k, w, p, t):
        launch = k[(BATCH // p, 1, 1)]
        fused = name.startswith("fused_")
        args = (x, y, x if fused else temp[1:-1], out[1:-1])
        if name.startswith(("src_", "fused_")):
            args += (fused, p, t)
        temp.fill_(-77)
        out.fill_(-77)
        launch(*args)
        got = out[1:-1].cpu()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
        if name.startswith(("src_", "replay_")):
            assert torch.equal(temp[1:-1].cpu(), mid)
        else:
            assert (temp == -77).all().item()
        for buf in (out, temp):
            assert (buf[[0, -1]] == -77).all().item()
        errors[name] = (got - ref).abs().max().item()
        graphs[name] = capture(launch, args)
        ks[name] = k

    if scan:
        fused = seed == 102
        for w, p, t in itertools.product((2, 4, 8), (1, 2), (0, 1)):
            name = ("fused" if fused else "src") + f"_{w}_{p}_{t}"
            add(name, compile_kernel(w, p, t, fused), w, p, t)
    else:
        parent, selection = read(101)
        strong, alternative = read(102)
        tag = parent.partition("_")[2]
        w, p, t = map(int, tag.split("_"))
        k = compile_kernel(w, p, t, False)
        assert (ROOT / "parent.ttgir").read_text() == k.asm["ttgir"]
        add(parent, k, w, p, t)
        for mode, text in variants(k.asm["ttgir"], p).items():
            name = f"{mode}_{tag}"
            path = ROOT / f"{name}.ttgir"
            path.write_text(text)
            add(
                name,
                triton.compile(
                    str(path), target=TARGET, options=dict(num_warps=w, num_stages=3)
                ),
                w,
                p,
                t,
            )
        v, q, u = map(int, strong.partition("_")[2].split("_"))
        add(strong, compile_kernel(v, q, u, True), v, q, u)
    for graph in graphs.values():
        timed(graph, 12)
    raw = sample(
        graphs, list(graphs), 9 if scan else 15, 9 if scan else 32, random.Random(seed)
    )
    med = {key: float(np.median([r[key] for r in raw["us"]])) for key in graphs}
    winner = min(med, key=med.get)
    names = [winner] if scan else list(ks)
    meta = {key: describe(key, ks[key]) for key in names}
    if scan:
        (ROOT / ("parent.ttgir" if seed == 101 else "fused.ttgir")).write_text(
            ks[winner].asm["ttgir"]
        )
    else:
        assert meta[parent] == meta["replay_" + tag] == selection["meta"][parent]
        assert meta[strong] == alternative["meta"][strong]
    record.update(
        raw=raw,
        med=med,
        errors=errors,
        meta=meta,
        peak=torch.cuda.max_memory_reserved(),
        device_end=snapshot(),
    )
    (ROOT / f"run_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(seed, med, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
