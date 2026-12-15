"""Measure the unmodified signature and an explicit workspace separately."""

import hashlib
import json
import math
import random
import re
import subprocess
import sys

import numpy as np
import torch
import triton

from build_ir import ROOT, N, build

sys.path.insert(0, str(ROOT.parent / "e2_scratch"))
from scratch import ScratchPool, snapshot  # noqa: E402

ROWS = 128
UNROLL = 2


def capture(fn, args):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(UNROLL):
            fn(*args)
    g.replay()
    return g


def timed(g, repeats):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(repeats):
        g.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / (repeats * UNROLL)


def sample(graphs, seed, select):
    rng = random.Random(seed)
    order = list(graphs)
    for g in graphs.values():
        timed(g, 1)
    fastest = min(timed(g, 1) for g in graphs.values())
    repeats = max(1, math.ceil((4500 if select else 36000) / (fastest * UNROLL)))
    rows = []
    for _ in range(9 if select else 15):
        rng.shuffle(order)
        rows.append({key: timed(graphs[key], repeats) for key in order})
    return dict(repeats=repeats * UNROLL, us=rows)


def inputs(seed):
    # Dyadic test inputs make the threshold comparison exact across reduction trees.
    gen = torch.Generator().manual_seed(seed)
    x = (
        torch.randint(-24, 25, (ROWS, N, 16), dtype=torch.int8, generator=gen)
        .half()
        .div_(16)
    )
    q = (
        torch.randint(-24, 25, (ROWS, 16), dtype=torch.int8, generator=gen)
        .half()
        .div_(16)
    )
    q[0] = 0
    q[1] = 0
    q[1, 0] = 1
    x[1, :, 0] = -5
    x[1, 0, 0] = 0
    x[1, 1, 0] = -4
    x[1, 2, 0] = -4.0625
    values = torch.cat(
        [
            (a.double() * b[:, None, :].double()).sum(2)
            for a, b in zip(x.split(4), q.split(4))
        ]
    )
    ref = (values >= values.amax(1, keepdim=True) - 4).int().sum(1, dtype=torch.int32)
    assert ref[0] == N and ref[1] == 2
    return x.cuda(), q.cuda(), ref, values.float()


def describe(k):
    p = ROOT / "artifacts"
    p.mkdir(exist_ok=True)
    out = {}
    for name, (_, kernel) in k.items():
        path = p / (name + ".cubin")
        path.write_bytes(kernel.asm["cubin"])
        path.with_suffix(".ptx").write_text(kernel.asm["ptx"])
        path.with_suffix(".ttgir").write_text(kernel.asm["ttgir"])
        sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
        path.with_suffix(".sass").write_text(sass)
        words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
        assert words
        out[name] = dict(
            shared=kernel.metadata.shared,
            regs=kernel.n_regs,
            spills=kernel.n_spills,
            scratch=kernel.metadata.global_scratch_size,
            code=hashlib.sha256("".join(words).encode()).hexdigest(),
        )
    return out


def run(seed):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    select = seed == 101
    wanted = (
        None if select else json.loads((ROOT / "run_101.json").read_text())["chosen"]
    )
    if seed >= 400:
        wanted.append(wanted[0].replace("scan", "vec"))
    ks = build(wanted)
    device = snapshot()
    print("built", len(ks), device, flush=True)
    x, q, ref, values = inputs(seed)
    out = torch.full((ROWS + 8,), -1, dtype=torch.int32, device="cuda")
    y = out[4:-4]
    pool = ScratchPool(ROWS * N * 4)
    triton.set_allocator(pool)
    workspace = pool.buf[64:-64].view(torch.float32)
    graphs = {}
    for name, (b, k) in ks.items():
        launch = k[(ROWS, 1, 1)]
        private = name.startswith(("private", "vec"))
        external = name.startswith("workspace")
        args = (
            (x, q, y)
            + ((workspace,) if external else ())
            + (() if private or name.startswith("replay") else (N, b))
        )
        out.fill_(-1)
        if private or external:
            workspace.fill_(float("nan"))
        launch(*args)
        torch.testing.assert_close(
            y.cpu(), ref, rtol=0, atol=0, msg=lambda msg: name + msg
        )
        assert (out[:4] == -1).all() and (out[-4:] == -1).all()
        if private or external:
            assert torch.equal(workspace.cpu().view(ROWS, N), values)
            assert (pool.buf[:64] == -10000000).all() and (
                pool.buf[-64:] == -10000000
            ).all()
        graphs[name] = capture(launch, args)
    print("verified", len(ks), flush=True)
    raw = sample(graphs, seed, select)
    med = {name: float(np.median([r[name] for r in raw["us"]])) for name in graphs}
    if select:
        # This process only compiles and benchmarks the untouched Triton source.
        parent = min(med, key=med.get)
        tag = parent.split("_", 1)[1]
        wanted = [
            mode + "_" + tag for mode in ("scan", "replay", "private", "workspace")
        ]
        meta = describe({parent: ks[parent]})
        (ROOT / "parent.ttgir").write_text(ks[parent][1].asm["ttgir"])
    else:
        meta = describe(ks)
        assert meta[wanted[0]] == meta[wanted[1]]
        frozen = json.loads((ROOT / "run_101.json").read_text())
        assert meta[wanted[0]] == frozen["meta"][wanted[0]]
        assert wanted[0] == min(frozen["med"], key=frozen["med"].get)
    d = dict(
        seed=seed,
        version=triton.__version__,
        device=device,
        device_end=snapshot(),
        rows=ROWS,
        n=N,
        checked=list(ks),
        raw=raw,
        med=med,
        chosen=wanted,
        meta=meta,
        request=pool.requests[0] if pool.requests else None,
        peak=torch.cuda.max_memory_reserved(),
    )
    (ROOT / f"run_{seed}.json").write_text(json.dumps(d, indent=2) + "\n")
    print({name: round(med[name], 2) for name in wanted if name in med}, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
