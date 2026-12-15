"""H100 only. Freeze the K3-shaped source and the source with explicit split separately."""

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

from rewrite import reuse
from source import ROOT, SM90, candidates, compile_source

sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from experiment import snapshot  # noqa: E402

SIZES = (64, 512, 1536)
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)
UNROLL = 4


def new_graph(fn, args):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(UNROLL):
            fn(*args)
    graph.replay()
    return graph


def timed(g, n):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        g.replay()
    b.record()
    b.synchronize()
    return 1000 * a.elapsed_time(b) / n / UNROLL


def sample(graphs, seed, select, duration):
    rng = random.Random(seed)
    keys = list(graphs)
    for g in graphs.values():
        timed(g, 2)
    fastest = min(timed(g, 2) for g in graphs.values())
    reps = max(1, math.ceil(1000 * duration / (UNROLL * fastest)))
    rows = []
    for _ in range(7 if select else 15):
        rng.shuffle(keys)
        rows.append({key: timed(graphs[key], reps) for key in keys})
    return dict(repeats=reps * UNROLL, us=rows)


def inputs(n, seed):
    rng = torch.Generator().manual_seed(seed)

    # Integers scaled by 2^-5 ensure that all FP32 sums are exact.
    def mat(rows):
        return (
            torch.randint(
                -24, 25, (n, rows, 128), dtype=torch.int8, generator=rng
            ).bfloat16()
            / 32
        )

    vn, ds, h, dh = mat(64), mat(64), mat(128), mat(128)
    h[0] = torch.eye(128, dtype=torch.bfloat16)
    dh[1] = 0
    # Four different row patterns expose indexing into the wrong tile.
    for j in range(4):
        dh[0, 32 * j : 32 * (j + 1)] += j
    s = vn.double() @ dh.transpose(1, 2).double()
    w = ds.double() @ h.transpose(1, 2).double()
    r = h.view(n, 4, 32, 128).double() @ dh.view(n, 4, 32, 128).transpose(2, 3).double()
    host = (s.float(), w.bfloat16(), r.float())
    refs = tuple(z.cuda() for z in host)
    guards = [
        torch.full((n + 2, *v.shape[1:]), -10000, dtype=v.dtype, device="cuda")
        for v in refs
    ]
    args = tuple(z.cuda() for z in (vn, ds, h, dh)) + tuple(z[1:-1] for z in guards)
    return args, refs, guards


def meta(name, k):
    path = ART / (name + ".cubin")
    path.write_bytes(k.asm["cubin"])
    path.with_suffix(".ptx").write_text(k.asm["ptx"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    path.with_suffix(".sass").write_text(sass)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert words
    return dict(
        code=hashlib.sha256("".join(words).encode()).hexdigest(),
        shared=k.metadata.shared,
        regs=k.n_regs,
        spills=k.n_spills,
        ops={
            op: len(re.findall(r"\b" + op + r"\b", sass))
            for op in ["LDG", "STG", "BAR", "LDSM", "HGMMA", "HMMA"]
        },
    )


def kernels(names):
    result = {}
    records = json.loads((ROOT / "resources.json").read_text())
    for key, (bn, w, early, split) in candidates():
        if not records[key]["include"]:
            continue
        if names and key not in names:
            continue
        s = compile_source(bn, w, early, split=split)
        result[key] = (s, bn, (bn, early, split))
        if not names:
            continue
        ir = s.asm["ttgir"]
        assert ir == (ART / (key + ".ttgir")).read_text()
        if split:
            continue
        # No retuning of the IR. 'both' is the primary intervention.
        for variant in ["replay", "h", "dh", "both"]:
            code = ir if variant == "replay" else reuse(ir, bn, variant)
            name = key.replace("k3_", variant + "_")
            f = ART / (name + ".ttgir")
            f.write_text(code)
            k = triton.compile(
                str(f), target=SM90, options=dict(num_warps=w, num_stages=1)
            )
            result[name] = (k, bn, ())
    return result


def measure(n, seed, duration, ks, frozen):
    chosen = None if not frozen else frozen["chosen"]
    args, ref, guards = inputs(n, seed + n)
    graphs = {}
    compiled = {}
    for name, (k, bn, tail) in ks.items():
        if chosen and (
            name.startswith("split_")
            and name != chosen[1]
            or not name.startswith("split_")
            and name.partition("_")[2] != chosen[0].partition("_")[2]
        ):
            continue
        if n == 64:
            print("checking", name, flush=True)
        fn = k[(n, 128 // bn, 1)]
        for out in args[4:]:
            out.fill_(float("nan"))
        fn(*args, *tail)
        for got, desired, buf in zip(args[4:], ref, guards):
            assert torch.equal(got, desired), (
                name,
                n,
                (got.float() - desired.float()).abs().max().item(),
            )
            assert (buf[0] == -10000).all() and (buf[-1] == -10000).all()
        graphs[name] = new_graph(fn, args + tail)
        compiled[name] = k
    print("checked against CPU", n, len(graphs), flush=True)
    raw = sample(graphs, seed + n, not frozen, duration)
    med = {name: float(np.median([r[name] for r in raw["us"]])) for name in graphs}
    if not frozen:
        chosen = [
            min((v for v in graphs if v.startswith(prefix + "_")), key=med.get)
            for prefix in ("k3", "split")
        ]
        for key in chosen:
            (ART / (key + ".ttgir")).write_text(compiled[key].asm["ttgir"])
    selected = chosen if not frozen else list(graphs)
    metadata = {key: meta(key, compiled[key]) for key in selected}
    if frozen:
        for name in chosen:
            assert metadata[name] == frozen["meta"][name]
        assert metadata[chosen[0]] == metadata[chosen[0].replace("k3", "replay")]
    print("timings", n, {name: round(med[name], 4) for name in selected}, flush=True)
    return dict(
        raw=raw,
        med=med,
        chosen=chosen,
        meta=metadata,
        checked=len(graphs),
        inputs="bf16_exact",
    )


def run(seed, duration):
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    frozen = (
        None
        if seed == 101
        else json.loads((ROOT / "run_101.json").read_text())["points"]
    )
    wanted = set().union(*(v["chosen"] for v in frozen.values())) if frozen else None
    ks = kernels(wanted)
    d = dict(
        seed=seed,
        version=triton.__version__,
        device=snapshot(),
        points={},
        target_ms=duration,
    )
    print(d["device"], flush=True)
    for n in SIZES:
        d["points"][n] = measure(n, seed, duration, ks, frozen and frozen[str(n)])
    d["peak"] = torch.cuda.max_memory_reserved()
    d["device_end"] = snapshot()
    (ROOT / f"run_{seed}.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]), float(sys.argv[2]))
