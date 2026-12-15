"""Numerical, binary and time controls against the exact JIT source selected before rewriting."""

import json
import sys
from pathlib import Path

import torch
import triton

from bench import (
    check,
    device,
    gpu_data,
    graph,
    grid_for,
    launch_args,
    measure,
    metadata,
    raw_args,
    start,
)
from kernel import jit, recompile
from rewrite import variants


def build(out, config, shape, seed):
    source = (out / "parent.ttgir").read_text()
    bv, w, s = config
    xs, buf, y, expected = gpu_data(shape, seed)
    args = raw_args(xs, y, config)
    grid = grid_for(xs, bv)
    base = jit.warmup(*args, grid=grid, num_warps=w, num_stages=s)
    assert base.asm["ttgir"] == source
    ks = {"parent": base}
    for name, ir in variants(source).items():
        path = out / (name + ".ttgir")
        if path.exists():
            assert path.read_text() == ir
        else:
            path.write_text(ir)
        ks[name] = recompile(path, config)
    return ks, (xs, buf, y, expected)


def validate(ks, cfg, data, timed=False):
    xs, buf, y, expected = data
    known = None
    grid = grid_for(xs, cfg[0])
    errors = {}
    graphs = {}
    for name, k in ks.items():
        args = raw_args(xs, y, cfg) if name == "parent" else launch_args(xs, y)
        try:
            err, got = check(k, grid, args, y, buf, expected, known)
        except AssertionError:
            print("failed", name, xs[0].shape, flush=True)
            raise
        if known is None:
            known = got
        errors[name] = err
        if timed:
            graphs[name] = graph(k, grid, args)
    print("checked", xs[0].shape, errors["parent"], flush=True)
    return errors, graphs


def run(out, seed, ms):
    start()
    sel = json.loads((out / "selection.json").read_text())
    shape = sel["shape"]
    b, t, h, k, v = shape
    cfg = sel["config"]
    result = dict(
        seed=seed,
        config=cfg,
        shape=shape,
        device=device(),
        triton=triton.__version__,
        errors={},
    )
    ks, data = build(out, cfg, shape, seed)
    result["errors"]["main"], graphs = validate(ks, cfg, data, True)
    result["metadata"] = m = {
        name: metadata(out, name, obj) for name, obj in ks.items()
    }
    assert m["parent"] == sel["parent"] == m["replay"]
    for length, structured in [
        (1, False),
        (63, False),
        (65, False),
        (128, True),
        (257, False),
    ]:
        short = gpu_data((1, length, h, k, v), seed + length, structured)
        result["errors"][length] = validate(ks, cfg, short)[0]
        if structured:
            assert result["errors"][length]["parent"]["peak"] == 0
        del short
    result.update(
        measure(graphs, seed, ms, 15),
        device_end=device(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    (out / f"run_{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("timed", result["med"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
