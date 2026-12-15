"""Paired CUDA Graph timing for source selection and held-out comparisons."""

import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import torch
import triton

from cases import PLAN, ROOT, SOURCES, Case, configs
from reference import errors, oracle


def start():
    assert torch.cuda.device_count() == 1 and "H20" in torch.cuda.get_device_name()
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def device():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.free,utilization.gpu,clocks.sm,power.draw",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def tag(cfg):
    return "_".join(map(str, cfg))


def capture(obj, grid, args, n):
    graph = torch.cuda.CUDAGraph()
    call = obj[grid]
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(n):
            call(*args)
    graph.replay()
    return graph


def measure(graphs, seed, n, rounds, passes, flush=None):
    rng = random.Random(seed)
    keys = sorted(graphs)
    for _ in range(6):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        events = []
        row = {k: [] for k in keys}
        for _ in range(passes):
            rng.shuffle(keys)
            for k in keys:
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                if flush is not None:
                    flush.zero_()
                a.record()
                graphs[k].replay()
                b.record()
                events.append((k, a, b))
        torch.cuda.synchronize()
        for k, a, b in events:
            row[k].append(round(a.elapsed_time(b) * 1000 / n, 6))
        samples.append(row)
    med = {k: median(median(r[k]) for r in samples) for k in keys}
    return {
        "samples_us": samples,
        "med": med,
        "launches": n,
        "passes": passes,
        "seed": seed,
    }


def metadata(obj, tmp):
    path = tmp / "kernel.cubin"
    path.write_bytes(obj.asm["cubin"])
    p = subprocess.run(
        ["cuobjdump", "-sass", str(path)], text=True, capture_output=True, check=True
    )
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", p.stdout)
    assert words
    ops = (
        "BAR",
        "LDG",
        "STS",
        "LDS",
        "LDSM",
        "LDGSTS",
        "STG",
        "HMMA",
        "HGMMA",
        "SHFL",
        "MUFU",
        "LOP3",
        "ISETP",
        "SEL",
        "PRMT",
        "DEPBAR",
    )
    return {
        "regs": obj.n_regs,
        "spills": obj.n_spills,
        "shared": obj.metadata.shared,
        "sass_sha256": sha("".join(words).encode()),
        "words": len(words),
        "ops": {k: len(re.findall(r"\b" + k + r"\b", p.stdout)) for k in ops},
    }


def save(folder, name, d):
    (folder / name).write_text(
        json.dumps(d, allow_nan=False, separators=(",", ":")) + "\n"
    )


def tune(op, shape, folder, tmp, cls=Case):
    case = cls(op, shape, 101)
    expected = oracle(case)
    graphs, resources, failures, err = {}, {}, {}, {}
    n = 4 if op in ("delta", "state", "scan", "wy", "bmm", "passing") else 12
    print("select", op, shape, flush=True)
    for cfg in configs(op, shape):
        key = tag(cfg)
        try:
            obj, grid, args = case.compile(cfg)
            if (
                obj.metadata.shared
                > torch.cuda.get_device_properties(0).shared_memory_per_block_optin
            ):
                failures[key] = f"shared {obj.metadata.shared}"
                continue
            ref = case.validate(obj, grid, args)
            e = errors(ref, expected)
            if not all(z < 0.007 for z in e):
                failures[key] = "relative L2 " + str(e)
                continue
            for _ in range(2):
                case.validate(obj, grid, args, ref)
            err[key] = e
            resources[key] = [obj.n_regs, obj.n_spills, obj.metadata.shared]
            graphs[key] = capture(obj, grid, args, n)
        except (triton.runtime.errors.OutOfResources, AssertionError) as ex:
            failures[key] = type(ex).__name__ + ": " + str(ex)
    if not graphs:
        raise RuntimeError(failures)
    result = measure(graphs, 101, n, 9, 7)
    winner = min(graphs, key=result["med"].get)
    cfg = list(map(int, winner.split("_")))
    base, grid, args = case.compile(cfg)
    case.validate(base, grid, args)
    ir = base.asm["ttgir"]
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "parent.ttgir").write_text(ir)
    result.update(
        op=op,
        shape=shape,
        config=cfg,
        grid=grid,
        resources=resources,
        failures=failures,
        errors=err,
        metadata=metadata(base, tmp),
        parent_sha256=sha(ir.encode()),
        jit_sha256=SOURCES[op]["jit_sha256"],
        torch=torch.__version__,
        triton=triton.__version__,
        device=device(),
    )
    save(folder, "selection.json", result)
    print(
        folder.name,
        winner,
        round(result["med"][winner], 3),
        len(graphs),
        "valid",
        len(failures),
        "excluded",
        flush=True,
    )


def jobs(ops):
    for op in ops:
        for shape in PLAN[op]:
            yield op, shape, ROOT / op / "x".join(map(str, shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ops", nargs="*")
    parser.add_argument("--replace", action="store_true")
    a = parser.parse_args()
    start()
    with tempfile.TemporaryDirectory() as tmp:
        for op, shape, folder in jobs(a.ops or PLAN):
            if a.replace or not (folder / "selection.json").exists():
                tune(op, shape, folder, Path(tmp))
