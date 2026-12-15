"""E14: select an unmodified source, freeze it, then test the same artifact."""

import difflib
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from statistics import median

import numpy as np
import torch
import triton

from k3 import ROOT, source
from patch import fold
from preflight import CONTROLS, PARENTS, compile_file

SLOTS = 512
REPEAT = 16


def snapshot():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name,uuid,driver_version,memory.used,utilization.gpu,clocks.sm,power.draw",
            "--format=csv",
        ],
        text=True,
    ).strip()


def prepare(seed):
    g = torch.Generator().manual_seed(seed)
    shape = (SLOTS, 64, 128)
    k = torch.randn(shape, generator=g).bfloat16()
    gate = -torch.rand(shape, generator=g).cumsum(1) / 24
    rh = torch.randn((SLOTS, 8192), generator=g)
    rh[:, 4096:] = float("nan")
    h = torch.randn(shape, generator=g)
    # Independent float64 oracle, using matrix diagonal instead of the kernel's offset expression.
    diag = (
        rh[:, :4096]
        .reshape(SLOTS, 4, 32, 32)
        .diagonal(dim1=2, dim2=3)
        .reshape(SLOTS, 128)
        .double()
    )
    last = gate[:, -1].double()
    state = h.double() * torch.exp2(last[:, None, :] - gate.double())
    y = diag * torch.exp2(last) + (k.double() * state).sum(1)
    args = (
        k.cuda(),
        gate.cuda(),
        rh.cuda(),
        torch.empty_like(h, device="cuda"),
        torch.empty_like(y, dtype=torch.float32, device="cuda"),
    )
    return args, h.cuda(), state, y


def bind(kernel, config, data, src=True):
    args, initial, _, _ = data
    _, unroll, _, direct, width = config
    tail = (direct, width, unroll) if src else ()
    launch = kernel[(SLOTS, 128 // width, 1)]
    call = (*args, *tail)

    def run():
        launch(*call)

    def reset():
        args[3].copy_(initial)

    return run, reset


def validate(fn, data, limit=None):
    args, _, state, y = data
    call, reset = fn
    reset()
    args[-1].fill_(float("nan"))
    call()
    observed = [t[:limit].cpu().double() for t in args[-2:]]
    errors = {}
    for name, got, expect, atol in zip(
        ("STATE", "suffix"), observed, (state[:limit], y[:limit]), (2e-6, 1e-5)
    ):
        torch.testing.assert_close(got, expect, rtol=3e-6, atol=atol)
        errors[name] = (got - expect).abs().max().item()
    return errors, observed


def capture(fn):
    run, reset = fn
    reset()
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(REPEAT):
            run()
    return graph, reset


def timed(pair, count):
    graph, reset = pair
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(count)
    ]
    for start, end in events:
        # Reset outside the event window. The same sequence of sixteen gate updates
        # runs in each arm, with a bounded exponent even after the last update.
        reset()
        start.record()
        graph.replay()
        end.record()
    events[-1][-1].synchronize()
    return 1000 * sum(a.elapsed_time(b) for a, b in events) / (count * REPEAT)


def measure(graphs, seed, select):
    rng = random.Random(seed)
    for pair in graphs.values():
        timed(pair, 3)
    fastest = min(timed(pair, 3) for pair in graphs.values())
    count = max(1, int(np.ceil((2000 if select else 30000) / (REPEAT * fastest))))
    rows = []
    for _ in range(5 if select else 15):
        names = list(graphs)
        rng.shuffle(names)
        rows.append({name: timed(graphs[name], count) for name in names})
    return dict(us=rows, reps_per_sample=count * REPEAT), {
        name: median(row[name] for row in rows) for name in graphs
    }


def describe(k, name):
    folder = ROOT / "artifacts"
    folder.mkdir(exist_ok=True)
    for ext in ("ttgir", "ptx"):
        (folder / f"{name}.{ext}").write_text(k.asm[ext])
    path = folder / f"{name}.cubin"
    path.write_bytes(k.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
    path.with_suffix(".sass").write_text(sass)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert words
    return dict(
        regs=k.n_regs,
        spills=k.n_spills,
        shared=k.metadata.shared,
        code=hashlib.sha256("".join(words).encode()).hexdigest(),
        ldg=sass.count("LDG."),
        bar=len(re.findall(r"\bBAR\.", sass)),
    )


def save(filename, data):
    (ROOT / filename).write_text(json.dumps(data, indent=2) + "\n")


def select(seed, data, control):
    inputs = CONTROLS if control else PARENTS
    configs = {
        f"src_{w}_{u}_{s}_{d}": (w, u, s, direct, d) for w, u, s, direct, d in inputs
    }
    kernels = {}
    graphs = {}
    errors = {}
    discarded = {}
    snap = snapshot()
    for name, cfg in configs.items():
        try:
            k = source(*cfg)
            fn = bind(k, cfg, data)
            errors[name], _ = validate(fn, data, 8)
            graphs[name] = capture(fn)
            kernels[name] = k
        except triton.runtime.errors.OutOfResources as err:
            discarded[name] = str(err)
    raw, med = measure(graphs, seed, True)
    winner = min(med, key=med.get)
    k = kernels[winner]
    cfg = configs[winner]
    errors[winner], _ = validate(bind(k, cfg, data), data)
    (ROOT / ("strong.ttgir" if control else "parent.ttgir")).write_text(k.asm["ttgir"])
    print("selected", control, winner, med[winner], flush=True)
    info = dict(
        seed=seed,
        slots=SLOTS,
        device=snap,
        device_end=snapshot(),
        errors=errors,
        raw=raw,
        med=med,
        winner=winner,
        config=cfg,
        meta={winner: describe(k, ("control_" if control else "") + winner)},
        discarded=discarded,
    )
    save("strong.json" if control else "run_101.json", info)


def verify(seed, data):
    select_info = json.loads((ROOT / "run_101.json").read_text())
    strong = json.loads((ROOT / "strong.json").read_text())
    name = select_info["winner"]
    tag = name.removeprefix("src_")
    cfg = select_info["config"]
    parent = (ROOT / "parent.ttgir").read_text()
    original = source(*cfg)
    assert original.asm["ttgir"] == parent
    variant = fold(parent)
    replay_name = "replay_" + tag
    narrow_name = "narrow_" + tag
    kernels = {name: (original, cfg, True)}
    for tag2, text in [(replay_name, parent), (narrow_name, variant)]:
        path = ROOT / f"{tag2}.ttgir"
        path.write_text(text)
        kernels[tag2] = (compile_file(path, cfg), cfg, False)
    (ROOT / "fold.diff").write_text(
        "".join(
            difflib.unified_diff(
                parent.splitlines(True),
                variant.splitlines(True),
                fromfile="parent.ttgir",
                tofile=narrow_name + ".ttgir",
            )
        )
    )
    same = list(cfg)
    same[3] = True
    kernels["same_direct"] = (source(*same), same, True)
    best = source(*strong["config"])
    assert best.asm["ttgir"] == (ROOT / "strong.ttgir").read_text()
    kernels["best_direct"] = (best, strong["config"], True)
    graphs = {}
    errors = {}
    meta = {}
    bitwise = {}
    for key, (k, config, src) in kernels.items():
        fn = bind(k, config, data, src)
        errors[key], outputs = validate(fn, data)
        if key == name:
            base = outputs
        bitwise[key] = [torch.equal(a, b) for a, b in zip(base, outputs)]
        if key in (replay_name, narrow_name):
            assert all(bitwise[key])
        graphs[key] = capture(fn)
        meta[key] = describe(k, key)
    assert meta[name] == meta[replay_name] == select_info["meta"][name]
    snap = snapshot()
    raw, med = measure(graphs, seed, False)
    aa = median(abs(row[name] / row[replay_name] - 1) for row in raw["us"])
    ratios = [r[name] / r[narrow_name] for r in raw["us"]]
    print(seed, med, median(ratios), aa, flush=True)
    save(
        f"run_{seed}.json",
        dict(
            seed=seed,
            slots=SLOTS,
            device=snap,
            device_end=snapshot(),
            torch=torch.__version__,
            triton=triton.__version__,
            errors=errors,
            exact_match=bitwise,
            med=med,
            meta=meta,
            raw=raw,
            aa=aa,
            peak_torch_bytes=torch.cuda.max_memory_reserved(),
            ratio=median(ratios),
            wins=sum(r > 1 for r in ratios),
        ),
    )


if __name__ == "__main__":
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    seed = int(sys.argv[1])
    data = prepare(seed)
    if seed == 101:
        select(seed, data, False)
        select(seed, data, True)
    else:
        verify(seed, data)
