"""Tune only the upstream JITFunction, freeze it, and measure in new processes."""

import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import triton

from kernel import (
    COMMIT,
    configs,
    constants,
    jit,
    wrapper,
)
from reference import cpu, errors, inputs


def device():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name,uuid,driver_version,memory.free,utilization.gpu,clocks.sm,power.draw",
            "--format=csv",
        ],
        text=True,
    ).strip()


def start():
    assert os.environ["CUDA_VISIBLE_DEVICES"].isdigit()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.cuda.set_per_process_memory_fraction(0.0019)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_num_threads(4)


def metadata(out, name, kernel):
    p = out / (name + ".cubin")
    p.write_bytes(kernel.asm["cubin"])
    p.with_suffix(".ptx").write_text(kernel.asm["ptx"])
    asm = subprocess.check_output(["cuobjdump", "-sass", str(p)], text=True)
    p.with_suffix(".sass").write_text(asm)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", asm)
    assert words
    return dict(
        shared=kernel.metadata.shared,
        regs=kernel.n_regs,
        spills=kernel.n_spills,
        sass_hash=hashlib.sha256("".join(words).encode()).hexdigest(),
        ops={
            op: len(re.findall(r"\b" + op + r"\b", asm))
            for op in [
                "BAR",
                "LDG",
                "LDGSTS",
                "STS",
                "LDS",
                "LDSM",
                "STG",
                "HGMMA",
                "HMMA",
            ]
        },
    )


def graph(kernel, grid, args):
    f = kernel[grid]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(4):
            f(*args)
    g.replay()
    return g


def elapsed(g, count):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(count):
        g.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / (count * 4)


def measure(graphs, seed, duration_ms, rounds):
    rng = random.Random(seed)
    keys = list(graphs)
    for g in graphs.values():
        elapsed(g, 2)
    if duration_ms == 0:
        # Bound individual windows on a time-shared GPU. Retain every interval,
        # including preemptions. Interleave all variants in a new order each time.
        passes = 11 if rounds == 9 else 31
        rows = []
        samples = []
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(len(keys) * passes)
        ]
        for a, b in events:
            a.record()
            b.record()
        torch.cuda.synchronize()
        for _ in range(rounds):
            order = []
            for _ in range(passes):
                rng.shuffle(keys)
                order.extend(keys)
            for key, (a, b) in zip(order, events):
                a.record()
                graphs[key].replay()
                b.record()
            events[-1][1].synchronize()
            times = [
                (key, a.elapsed_time(b) * 1000 / 4)
                for key, (a, b) in zip(order, events)
            ]
            rows.append(
                {
                    key: statistics.median(v for name, v in times if name == key)
                    for key in keys
                }
            )
            samples.append(times)
        return dict(
            us=rows,
            launches_per_sample=4,
            intervals=samples,
            med={k: statistics.median(r[k] for r in rows) for k in keys},
        )
    preview = [elapsed(g, 3) for g in graphs.values()]
    count = max(1, min(600, round(1000 * duration_ms / (4 * min(preview)))))
    rows = []
    for _ in range(rounds):
        rng.shuffle(keys)
        rows.append({k: elapsed(graphs[k], count) for k in keys})
    med = {k: statistics.median(r[k] for r in rows) for k in keys}
    return dict(us=rows, launches_per_sample=count * 4, med=med)


def raw_args(xs, y, config):
    _, length, heads, k = xs[0].shape
    v = y.size(-1)
    bv = config[0]
    return (
        *xs,
        None,
        None,
        y,
        None,
        k**-0.5,
        None,
        None,
        length,
        *constants(heads, k, v, bv).values(),
    )


def launch_args(xs, y):
    return (*xs, y, xs[0].size(-1) ** -0.5, xs[0].size(1))


def grid_for(xs, bv):
    return (xs[0].shape[0] * xs[0].shape[2] * triton.cdiv(xs[3].shape[-1], bv), 1, 1)


def gpu_data(shape, seed, structured=False):
    host = inputs(*shape, seed, structured)
    expected = cpu(host)[0]
    xs = tuple(x.cuda() for x in host)
    buf = torch.full(
        (expected.numel() + 512,), -77.0, device="cuda", dtype=torch.bfloat16
    )
    return xs, buf, buf[256:-256].view_as(expected), expected


def check(kernel, grid, args, y, buf, expected, known=None):
    y.fill_(float("nan"))
    kernel[grid](*args)
    got = y.cpu()
    assert (buf[:256] == -77).all() and (buf[-256:] == -77).all()
    err = errors(got, expected)
    assert err["relative_l2"] < 0.005, err
    if known is not None:
        assert torch.equal(got.view(torch.uint8), known.view(torch.uint8)), err
    return err, got


def tune(out, shape, seed=101, ms=1.2):
    start()
    out.mkdir(exist_ok=True, parents=True)
    assert not (out / "selection.json").exists()
    result = dict(
        device=device(),
        seed=seed,
        shape=shape,
        upstream=COMMIT,
        triton=triton.__version__,
        torch=torch.__version__,
        failures={},
        errors={},
        metadata={},
    )
    b, t, h, k, v = shape
    xs, buf, y, expected = gpu_data(shape, seed)
    graphs = {}
    compiled = {}
    upstream = sorted(
        (c.kwargs["BV"], c.num_warps, c.num_stages)
        for c in wrapper.fn.configs
        if c.kwargs["BV"] <= v
    )
    assert upstream == sorted(configs(v)), upstream
    for conf in upstream:
        bv, w, s = conf
        name = f"bv{bv}_w{w}_s{s}"
        if (
            k == 128
            and bv == 64
            and w == 2
            and torch.cuda.mem_get_info()[0] < 650 * 1024**2
        ):
            result["failures"][
                name
            ] = "high-stack variant on shared GPU (<650 MiB available after context)"
            continue
        args = raw_args(xs, y, conf)
        grid = grid_for(xs, bv)
        try:
            obj = jit.warmup(*args, grid=grid, num_warps=w, num_stages=s)
            if (
                obj.metadata.shared
                > torch.cuda.get_device_properties(0).shared_memory_per_block_optin
            ):
                result["failures"][name] = f"shared={obj.metadata.shared}"
                continue
            result["errors"][name], _ = check(obj, grid, args, y, buf, expected)
            graphs[name] = graph(obj, grid, args)
            compiled[name] = obj, conf
            result["metadata"][name] = [obj.metadata.shared, obj.n_regs, obj.n_spills]
            print(name, result["metadata"][name], flush=True)
        except triton.runtime.errors.OutOfResources as exc:
            result["failures"][name] = str(exc)
    result.update(measure(graphs, seed, ms, 9))
    winner = min(graphs, key=result["med"].get)
    obj, conf = compiled[winner]
    result["chosen"] = winner
    result["config"] = conf
    result["parent"] = metadata(out, "parent", obj)
    for fmt in ("ttir", "ttgir"):
        (out / f"parent.{fmt}").write_text(obj.asm[fmt])
    result.update(device_end=device(), peak_reserved=torch.cuda.max_memory_reserved())
    (out / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    print("winner", winner, result["med"][winner], result["failures"], flush=True)


if __name__ == "__main__":
    tune(Path(sys.argv[1]), tuple(map(int, sys.argv[2:7])), ms=float(sys.argv[7]))
