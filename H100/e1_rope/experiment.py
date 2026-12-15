"""Independent selection and holdout GPU runs. Run once with --select, then with new seeds."""

import argparse
import json
import math
import os
import random
import subprocess
from time import perf_counter

import numpy as np
import torch
import triton

from build import ROOT, build, runner

RESULTS = ROOT / "results"
SIZES = [256, 4096, 32768]
TAGS = ["normal_w1", "normal_w4", "volatile_w1", "volatile_w4"]
PAIRS = 15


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


def inputs(n, seed, case):
    g = torch.Generator().manual_seed(seed)
    a, b = torch.randn((2, n, 256), generator=g).unbind()
    t = torch.randn((n, 128), generator=g)
    if case == "zero":
        a.zero_()
        b.zero_()
        t.zero_()
    if case == "cancel":
        b.copy_(-a)
        b[:, ::3] += 1e-4
    c, s = t.cos(), t.sin()
    # Round the materialized residual to FP32, then rotate in FP64.
    ref = (a.double() + b.double()).float()
    l, r = ref.double().chunk(2, dim=-1)
    y = torch.cat((l * c - r * s, r * c + l * s), dim=-1)
    guarded = [torch.full((n + 2, 256), -12345.0, device="cuda") for _ in range(2)]
    args = tuple(u.cuda() for u in (a, b, c, s)) + tuple(u[1:-1] for u in guarded)
    return args, guarded, ref, y


def launchers(kernels, n):
    fns = {}
    for name, k in kernels.items():
        rows = int(name.split("_")[1][1:]) if name.startswith("paired") else 1
        if n % rows == 0:
            fns[name] = runner(k, n // rows)
    return fns


def validate(kernels, n, seed, case):
    args, guards, ref, y = inputs(n, seed, case)
    errors = {}
    for name, fn in launchers(kernels, n).items():
        a, b = args[-2:]
        a.fill_(float("nan"))
        b.fill_(float("nan"))
        fn(*args)
        got_a, got_b = a.cpu(), b.cpu().double()
        torch.testing.assert_close(
            got_a, ref, atol=0, rtol=0, msg=lambda m: name + " " + m
        )
        torch.testing.assert_close(
            got_b, y, atol=2e-6, rtol=2e-6, msg=lambda m: name + " " + m
        )
        for buf in guards:
            assert (buf[[0, -1]] == -12345).all().item(), name
        errors[name] = (got_b - y).abs().max().item()
    return {"n": n, "seed": seed, "case": case, "max_abs_y": errors}


def capture(fn, args):
    for _ in range(5):
        fn(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(32):
            fn(*args)
    graph.replay()
    return graph


def timed(graph, count):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * begin.elapsed_time(end) / (count * 32)


def sample(graphs, names, pairs, target_ms, rng):
    # Use a common launch count within each randomized complete block.
    fastest = min(np.median([timed(graphs[k], 3) for _ in range(3)]) for k in names)
    count = max(1, math.ceil(1000 * target_ms / (fastest * 32)))
    rows = []
    for _ in range(pairs):
        order = list(names)
        rng.shuffle(order)
        rows.append({name: timed(graphs[name], count) for name in order})
    return {"repeats": 32 * count, "us": rows}


def run(args):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Select a single H100 via CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    rng = random.Random(args.seed)
    RESULTS.mkdir(exist_ok=True)
    selection = RESULTS / "selection.json"
    out = selection if args.select else RESULTS / f"run_{args.seed}.json"
    before = snapshot()
    kernels, meta = build()
    if not args.select:
        frozen = json.loads(selection.read_text())
        assert frozen["seed"] != args.seed and frozen["meta"] == meta
    cases = [
        (1, "random"),
        (16, "zero"),
        (128, "cancel"),
        (256, "random"),
        (4096, "random"),
        (32768, "random"),
    ]
    checks = [
        validate(kernels, n, args.seed + j, case) for j, (n, case) in enumerate(cases)
    ]
    print(
        f"{sum(len(x['max_abs_y']) for x in checks)} numerical checks passed",
        flush=True,
    )
    result = dict(
        seed=args.seed,
        device=before,
        torch=str(torch.__version__),
        triton=triton.__version__,
        checks=checks,
        meta=meta,
        points={},
    )
    for n in SIZES:
        data = inputs(n, args.seed + 55, "random")
        fns = launchers(kernels, n)
        graphs = {k: capture(fn, data[0]) for k, fn in fns.items()}
        # Warm steady-state measurements; all arms use the same data buffers.
        stop = perf_counter() + 0.2
        while perf_counter() < stop:
            timed(graphs["normal_w1_source"], 10)
        point = {}
        if args.select:
            names = [
                k
                for k in kernels
                if k.startswith("paired") or k.endswith(("_source", "_late"))
            ]
            tune = sample(graphs, names, 7, 3, rng)

            def best(keys):
                return min(keys, key=lambda k: np.median([r[k] for r in tune["us"]]))

            point["tune"] = tune
            point["paired"] = best([k for k in names if k.startswith("paired")])
            point["tle"] = best([k for k in names if not k.startswith("paired")])
        else:
            pick = frozen["points"][str(n)]
            point.update(paired=pick["paired"], tle=pick["tle"])
            for tag in TAGS:
                arms = [
                    tag + "_" + s
                    for s in (
                        "source",
                        "replay",
                        "adjacent",
                        "split",
                        "late",
                        "two_calls",
                    )
                ]
                arms = list(dict.fromkeys(arms + [pick["paired"], pick["tle"]]))
                point[tag] = sample(graphs, arms, PAIRS, 10, rng)
        print(n, point["paired"], point["tle"], flush=True)
        result["points"][str(n)] = point
        del graphs, data
    result["device_end"] = snapshot()
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    run(parser.parse_args())
