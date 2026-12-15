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

from probe import ART, ROOT, build

sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from build import runner  # noqa: E402
from experiment import capture, sample, snapshot, timed  # noqa: E402


class Pool:
    def __init__(self, capacity):
        self.buf = torch.full((capacity + 512,), -77, dtype=torch.int8, device="cuda")
        self.history = []

    def __call__(self, size, alignment, stream):
        assert stream == torch.cuda.current_stream().cuda_stream
        assert self.buf.numel() == size + 512 and alignment == 128
        self.history.append(size)
        p = self.buf[256:-256]
        assert p.data_ptr() % alignment == 0
        return p

    def verify(self):
        assert len(self.history) > 0
        assert torch.all(self.buf[:256] == -77) and torch.all(self.buf[-256:] == -77)


def description(name, k):
    for ext in ("ttgir", "ptx"):
        (ART / f"{name}.{ext}").write_text(k.asm[ext])
    p = ART / f"{name}.cubin"
    p.write_bytes(k.asm["cubin"])
    digest = hashlib.sha256(k.asm["cubin"]).hexdigest()
    if (
        not p.with_suffix(".sha").exists()
        or p.with_suffix(".sha").read_text() != digest
    ):
        sass = subprocess.check_output(["cuobjdump", "-sass", str(p)], text=True)
        p.with_suffix(".sass").write_text(sass)
        p.with_suffix(".sha").write_text(digest)
    else:
        sass = p.with_suffix(".sass").read_text()
    enc = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert enc
    k[(1, 1, 1)]
    return dict(
        shared=k.metadata.shared,
        scratch=k.metadata.global_scratch_size,
        registers=k.n_regs,
        spills=k.n_spills,
        hash=hashlib.sha256("".join(enc).encode()).hexdigest(),
        ptx_wait=k.asm["ptx"].count("mbarrier.try_wait"),
        ptx_tma=k.asm["ptx"].count("cp.async.bulk.tensor"),
    )


def launch(ks, n, seed, measure=True, collector=None):
    gen = torch.Generator().manual_seed(seed)
    src = torch.randn((2, n, 64), generator=gen).half()
    ref = (src[0].float() + src[1].float()).half()
    x = src.cuda()
    guard = torch.full((n + 2, 64), -123.0, dtype=torch.float16, device="cuda")
    out = guard[1:-1]
    graphs = {}
    pools = {}
    for name, k in ks.items():
        m = int(name.split("_m")[1].split("_")[0]) if "_m" in name else 32
        assert n % m == 0
        grid = n // m
        scratch = k.metadata.global_scratch_size * grid
        if scratch:
            pools[name] = Pool(scratch)
            triton.set_allocator(pools[name])
        fn = runner(k, grid)
        args = (x, out, n)
        for _ in range(2):
            out.fill_(float("nan"))
            fn(*args)
            torch.testing.assert_close(
                out.cpu(), ref, rtol=0, atol=0, msg=lambda s: name + " " + s
            )
            assert torch.all(guard[0] == -123.0) and torch.all(guard[-1] == -123.0)
        if scratch:
            pools[name].verify()
        if measure:
            graphs[name] = capture(fn, args)
    if not measure:
        return {"exact": len(ks)}
    for graph in graphs.values():
        timed(graph, 10)
    rng = random.Random(seed)
    if collector is not None:
        values = collector(graphs, rng, n)
        for pool in pools.values():
            pool.verify()
        return values
    tune_names = [
        name
        for name in graphs
        if name.startswith(("direct", "tma_")) or name == "manual"
    ]
    tune = sample(graphs, tune_names, 5, 3, rng)

    def select(prefixes):
        return min(
            (k for k in tune_names if k.startswith(prefixes)),
            key=lambda k: np.median([r[k] for r in tune["us"]]),
        )

    if SELECT:
        return dict(
            tune=tune, tma=select(("tma_", "manual")), direct=select(("direct",))
        )
    fixed = json.loads((ROOT / "selection.json").read_text())["points"][str(n)]
    arms = list(
        dict.fromkeys(
            [
                "base",
                "replay",
                "manual",
                "single",
                "overlap",
                "both",
                "gluon",
                fixed["tma"],
                fixed["direct"],
            ]
        )
    )
    values = sample(graphs, arms, 15, 10, rng)
    values.update(tma=fixed["tma"], direct=fixed["direct"], exact=len(ks))
    for pool in pools.values():
        pool.verify()
    return values


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    seed = int(sys.argv[1])
    SELECT = seed == 817
    result = dict(
        seed=seed, torch=torch.__version__, triton=triton.__version__, device=snapshot()
    )
    ks = build()
    print("compiled", flush=True)
    result["tiny"] = launch(ks, 128, seed, False)
    print("tiny OK", flush=True)
    meta = {name: description(name, k) for name, k in ks.items()}
    assert meta["base"] == meta["replay"]
    result["meta"] = meta
    if not SELECT:
        assert meta == json.loads((ROOT / "selection.json").read_text())["meta"]
    result["points"] = {}
    for n in (8192, 262144):
        record = launch(ks, n, seed + n)
        print(n, record["tma"], record["direct"], flush=True)
        if not SELECT:
            print(
                {
                    k: round(float(np.median([r[k] for r in record["us"]])), 4)
                    for k in record["us"][0]
                },
                flush=True,
            )
        result["points"][n] = record
    result["peak_reserved"] = torch.cuda.max_memory_reserved()
    result["end"] = snapshot()
    p = "selection.json" if SELECT else f"run_{seed}.json"
    (ROOT / p).write_text(json.dumps(result, indent=2) + "\n")
