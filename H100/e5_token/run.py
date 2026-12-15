"""SM90 Gluon async copy controls. Runtime stride must be divisible by four."""

import hashlib
import json
import os
import random
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.ampere import async_copy

ROOT = Path(__file__).resolve().parent


@gluon.jit
def add(x, y, z, stride, HINT: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    smem: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    a = gl.allocate_shared_memory(gl.float32, [512], smem)
    b = gl.allocate_shared_memory(gl.float32, [512], smem)
    pid = gl.program_id(0)
    lane = gl.arange(0, 512, layout=layout)
    base = pid * stride
    if HINT:
        base = gl.multiple_of(base, 4)
    i = base + lane
    async_copy.async_copy_global_to_shared(a, x + i)
    async_copy.async_copy_global_to_shared(b, y + i)
    async_copy.commit_group()
    async_copy.wait_group(0)
    gl.store(z + pid * 512 + lane, a.load(layout) + b.load(layout))


def source(hint):
    src = GluonASTSource(
        add,
        signature=dict(x="*fp32", y="*fp32", z="*fp32", stride="i32", HINT="constexpr"),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
        constexprs={"HINT": hint},
    )
    return triton.compile(src, options={"num_warps": 4})


def modify(text, tokens, vec):
    outputs = []
    seen = []
    for line in text.splitlines():
        if "ttg.async_copy_global_to_local" in line:
            seen.append(line.strip().split()[0])
            if vec:
                line = line.replace(" : tensor<", " {contiguity = 4 : i32} : tensor<")
        if "ttg.async_commit_group" in line:
            assert len(seen) == 2
            group = line.strip().split()[0]
            if tokens:
                line = line.replace(
                    "ttg.async_commit_group",
                    "ttg.async_commit_group tokens " + ", ".join(seen),
                )
        if "ttg.async_wait" in line:
            if tokens:
                line = line.replace("ttg.async_wait", "ttg.async_wait " + group)
        outputs.append(line)
    return "\n".join(outputs) + "\n"


def build():
    kernels = {"gluon": source(False), "hint": source(True)}
    ir = kernels["gluon"].asm["ttgir"]
    for name, t, v in [
        ("replay", 0, 0),
        ("tokens", 1, 0),
        ("vec", 0, 1),
        ("both", 1, 1),
    ]:
        path = ROOT / f"{name}.ttgir"
        path.write_text(modify(ir, t, v))
        kernels[name] = triton.compile(str(path), options={"num_warps": 4})
    meta = {}
    for name, k in kernels.items():
        for ext in ("ttgir", "ptx"):
            (ROOT / f"{name}.{ext}").write_text(k.asm[ext])
        path = ROOT / f"{name}.cubin"
        path.write_bytes(k.asm["cubin"])
        sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
        path.with_suffix(".sass").write_text(sass)
        words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
        assert words
        k[(1, 1, 1)]
        meta[name] = dict(
            code=hashlib.sha256("".join(words).encode()).hexdigest(),
            regs=k.n_regs,
            smem=k.metadata.shared,
            copies=[
                line.strip()
                for line in k.asm["ptx"].splitlines()
                if "cp.async." in line
            ],
            ldgsts=sass.count("LDGSTS."),
        )
        print(
            name, meta[name]["code"][:8], meta[name]["ldgsts"], meta[name]["copies"][:1]
        )
    (ROOT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    assert meta["gluon"]["code"] == meta["replay"]["code"]
    return kernels


def status():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,driver_version",
            "--format=csv",
        ],
        text=True,
    ).strip()


def capture(k, args, rows):
    launch = k[(rows, 1, 1)]
    for _ in range(3):
        launch(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(32):
            launch(*args)
    return graph


def time_us(graph, count):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / (count * 32)


def run(kernels, seed, rows, stride, bench):
    assert stride >= 512 and stride % 4 == 0
    cpu = torch.randn((2, rows, stride), generator=torch.Generator().manual_seed(seed))
    expected = cpu[0, :, :512] + cpu[1, :, :512]
    x, y = cpu.cuda().unbind()
    out = torch.full((rows + 2, 512), 123.0, device="cuda")
    assert x.data_ptr() % 16 == y.data_ptr() % 16 == out.data_ptr() % 16 == 0
    graphs = {}
    errors = {}
    for name, k in kernels.items():
        extra = {"gluon": (False,), "hint": (True,)}.get(name, ())
        args = (x, y, out[1:-1], stride) + extra
        out[1:-1].fill_(float("nan"))
        k[(rows, 1, 1)](*args)
        result = out.cpu()
        assert (result[[0, -1]] == 123).all()
        torch.testing.assert_close(result[1:-1], expected, atol=0, rtol=0)
        errors[name] = (result[1:-1] - expected).abs().max().item()
        if bench:
            graphs[name] = capture(k, args, rows)
    record = dict(rows=rows, stride=stride, seed=seed, max_abs=errors)
    if not bench:
        return record
    rng = random.Random(seed + rows)
    for g in graphs.values():
        time_us(g, 50)
    count = int(np.ceil(20000 / (32 * min(time_us(g, 5) for g in graphs.values()))))
    samples = []
    for _ in range(15):
        names = list(graphs)
        rng.shuffle(names)
        samples.append({name: time_us(graphs[name], count) for name in names})
    us = {k: np.array([s[k] for s in samples]) for k in graphs}
    aa = float(np.median(abs(us["gluon"] / us["replay"] - 1)))
    summary = dict(aa=aa, median_us={k: float(np.median(v)) for k, v in us.items()})
    prng = np.random.default_rng(seed)
    for base, test in (
        ("replay", "tokens"),
        ("replay", "vec"),
        ("hint", "vec"),
        ("vec", "both"),
    ):
        r = us[base] / us[test]
        ci = np.quantile(np.median(prng.choice(r, (10000, 15)), axis=1), [0.025, 0.975])
        summary[base + "_over_" + test] = dict(
            ratio=float(np.median(r)), wins=int(sum(r > 1)), ci=ci.tolist()
        )
    print(seed, rows, summary)
    record.update(repetitions=count * 32, samples_us=samples, summary=summary)
    return record


if __name__ == "__main__":
    import sys

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    seed = int(sys.argv[1])
    torch.set_num_threads(2)
    start = status()
    torch.cuda.set_stream(torch.cuda.Stream())
    kernels = build()
    results = [
        run(kernels, seed, rows, stride, bench)
        for rows, stride, bench in [
            (1, 512, False),
            (31, 516, False),
            (1024, 528, True),
            (16384, 528, True),
        ]
    ]
    report = dict(
        start=start,
        end=status(),
        triton=triton.__version__,
        peak_bytes=torch.cuda.max_memory_reserved(),
        runs=results,
    )
    (ROOT / f"run_{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
