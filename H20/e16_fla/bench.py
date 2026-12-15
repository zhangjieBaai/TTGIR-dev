"""H20 KDA H/O. Reuse the archived CPU oracle and E16 rewrites."""

import csv
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

import torch
import triton

from upstream import chunk_kda_fwd_kernel_h_o as jit

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parents[1] / "H100/e16_fla"
sys.path.insert(0, str(OLD))
from reference import cpu, errors, inputs

COMMIT = "dba85e970e6cc7da117a3375f0b029f481754531"
with (OLD / "kda_shapes.csv").open(encoding="utf-8-sig") as f:
    shapes = {
        r["name"]: tuple(int(r[k]) for k in ("B", "T", "H", "K", "V"))
        for r in csv.DictReader(f)
        if r["category"] == "FLA benchmark"
    }


def configs(v):
    return [
        (bv, w, s)
        for bv, w, s in itertools.product((16, 32, 64), (2, 4), (2, 3, 4))
        if bv <= v
    ]


def constants(heads, k, v, bv):
    return {
        "HV": heads,
        "K": k,
        "V": v,
        "BT": 64,
        "BV": bv,
        "USE_GK_LAST": False,
        "USE_INITIAL_STATE": False,
        "STORE_FINAL_STATE": False,
        "STATE_V_FIRST": False,
        "IS_VARLEN": False,
    }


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


def data(shape, seed):
    b, t, h, k, v = shape
    torch.manual_seed(seed)

    def draw(n, scale):
        return torch.randn((b, t, h, n), device="cuda").mul_(scale).bfloat16()

    xs = (
        draw(k, 0.25),
        draw(k, 0.0625),
        draw(k, 0.03125),
        draw(v, 0.25),
        draw(64, 0.125),
        -torch.rand((b, t, h, k), device="cuda"),
    )
    return xs, torch.empty_like(xs[3])


def capture(obj, grid, args):
    obj[grid](*args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(4):
            obj[grid](*args)
    g.replay()
    return g


def measure(graphs, seed, rounds):
    rng = random.Random(seed)
    keys = list(graphs)
    for _ in range(4):
        for g in graphs.values():
            g.replay()
    torch.cuda.synchronize()
    rows = []
    for _ in range(rounds):
        samples = {k: [] for k in keys}
        events = []
        for _ in range(5):
            rng.shuffle(keys)
            for k in keys:
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                graphs[k].replay()
                b.record()
                events.append((k, a, b))
        torch.cuda.synchronize()
        for k, a, b in events:
            samples[k].append(a.elapsed_time(b) * 250)
        rows.append(samples)
    med = {k: statistics.median(statistics.median(r[k]) for r in rows) for k in keys}
    return {"samples_us": rows, "med": med}


def compile_src(xs, y, cfg):
    bv, w, s = cfg
    args = raw_args(xs, y, cfg)
    grid = grid_for(xs, bv)
    obj = jit.warmup(*args, grid=grid, num_warps=w, num_stages=s)
    return obj, grid, args


def tune(out, shape):
    out.mkdir(exist_ok=True)
    xs, y = data(shape, 101)
    graphs, meta, failed = {}, {}, {}
    for cfg in configs(shape[-1]):
        key = "_".join(map(str, cfg))
        obj, grid, args = compile_src(xs, y, cfg)
        if (
            obj.metadata.shared
            > torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        ):
            failed[key] = obj.metadata.shared
            continue
        graphs[key] = capture(obj, grid, args)
        meta[key] = [obj.metadata.shared, obj.n_regs, obj.n_spills]
    result = measure(graphs, 101, 9)
    best = min(result["med"], key=result["med"].get)
    cfg = list(map(int, best.split("_")))
    parent = compile_src(xs, y, cfg)[0].asm["ttgir"]
    (out / "parent.ttgir").write_text(parent)
    result.update(
        shape=shape,
        config=cfg,
        resources=meta,
        shared_exceeded=failed,
        triton=triton.__version__,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        commit=COMMIT,
        seed=101,
    )
    (out / "selection.json").write_text(json.dumps(result))
    print(out, best, result["med"][best], flush=True)


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.set_num_threads(4)
    assert "H20" in torch.cuda.get_device_name()
    for name, shape in shapes.items():
        if shape[3] <= 128:
            tune(Path(name), shape)
