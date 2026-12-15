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

from stage import build

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from build import runner  # noqa: E402
from experiment import capture, sample, snapshot, timed  # noqa: E402


def describe(k, name):
    for ext in ("ttgir", "ptx"):
        (ROOT / f"{name}.{ext}").write_text(k.asm[ext])
    p = ROOT / f"{name}.cubin"
    p.write_bytes(k.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(p)], text=True)
    p.with_suffix(".sass").write_text(sass)
    enc = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert enc
    k[(1, 1, 1)]
    return dict(
        shared=k.metadata.shared,
        registers=k.n_regs,
        spills=k.n_spills,
        hash=hashlib.sha256("".join(enc).encode()).hexdigest(),
        **{
            op: len(re.findall(r"\b" + op + r"\b", sass))
            for op in ["STS", "LDS", "BAR"]
        },
    )


def trial(ks, n, seed):
    count = n * 4096
    x, y = torch.randn((2, count), generator=torch.Generator().manual_seed(seed))
    ref = x + y
    a, b = x.cuda(), y.cuda()
    guard = torch.full((count + 8,), -4321.0, device="cuda")
    out = guard[4:-4]
    graphs = {}
    for name, k in ks.items():
        fn = runner(k, n)
        out.fill_(float("nan"))
        fn(a, b, out)
        torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)
        assert (guard[:4] == -4321).all() and (guard[-4:] == -4321).all()
        graphs[name] = capture(fn, (a, b, out))
    for g in graphs.values():
        timed(g, 80)
    data = sample(graphs, list(graphs), 15, 15, random.Random(seed + n))
    us = {k: np.array([r[k] for r in data["us"]]) for k in ks}
    data["median_us"] = {k: float(np.median(v)) for k, v in us.items()}
    data["aa"] = np.median(abs(us["source"] / us["replay"] - 1))
    data["ratio"] = np.median(us["replay"] / us["short"])
    data["wins"] = int((us["replay"] > us["short"]).sum())
    data["cpu_exact"] = True
    return data


if __name__ == "__main__":
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    seed = int(sys.argv[1])
    result = dict(
        seed=seed, torch=torch.__version__, triton=triton.__version__, device=snapshot()
    )
    ks = build(ROOT)
    meta = {k: describe(v, k) for k, v in ks.items()}
    assert meta["source"] == meta["replay"]
    result["meta"] = meta
    print(meta)
    result["samples"] = {}
    for n in (256, 2048):
        record = trial(ks, n, seed + n)
        print(n, record["median_us"], record["ratio"], record["aa"])
        result["samples"][n] = record
    result["peak_reserved"] = torch.cuda.max_memory_reserved()
    result["end"] = snapshot()
    (ROOT / f"run_{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
