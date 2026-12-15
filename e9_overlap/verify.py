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
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from run import IR, ROOT, capture, inputs, time_us
from scan import multi


@gluon.jit
def port(x, y, n, M: gl.constexpr, N: gl.constexpr, L: gl.constexpr, R: gl.constexpr):
    pm = gl.program_id(0)
    pn = gl.program_id(1)
    m = pm * M + gl.arange(0, M, layout=gl.SliceLayout(1, L))
    j = pn * N + gl.arange(0, N, layout=gl.SliceLayout(0, L))
    idx = m[:, None] * (2 * n) + j[None, :]
    a = gl.load(x + idx).to(gl.float32)
    b = gl.load(x + n + idx).to(gl.float32)
    z = ((a * (1.0 / (1.0 + gl.exp(-a)))) * b).to(gl.bfloat16)
    mm = pm * M + gl.arange(0, M, layout=gl.SliceLayout(1, R))
    jj = pn * N + gl.arange(0, N, layout=gl.SliceLayout(0, R))
    gl.store(y + jj[None, :] * n + mm[:, None], gl.convert_layout(z, R))


def gluon_reg(cfg):
    m, n, w, t, o, a, b, lr, rev = cfg
    lc = 32 // lr
    wr = m // a // lr
    wc = n // b // lc

    def bits(dim, N, start):
        return [
            [0, 2**i * start] if dim else [2**i * start, 0]
            for i in range(N.bit_length() - 1)
        ]

    r = bits(0, a, 1) + bits(1, b, 1)
    lanes = bits(1, lc, b) + bits(0, lr, a)
    q = bits(1, wc, b * lc) + bits(0, wr, a * lr)
    left = gl.BlockedLayout([a, b], [lr, lc], [wr, wc], [1, 0])
    right = gl.DistributedLinearLayout(r, lanes, q, [], [m, n])
    spec = GluonASTSource(
        port,
        signature=dict(
            x="*bf16",
            y="*bf16",
            n="i32",
            M="constexpr",
            N="constexpr",
            L="constexpr",
            R="constexpr",
        ),
        constexprs=dict(M=m, N=n, L=left, R=right),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    return triton.compile(spec, options={"num_warps": w}), (m, n, left, right)


def save(k, name):
    for ext in ("ttgir", "ptx"):
        (IR / f"{name}.{ext}").write_text(k.asm[ext])
    cubin = IR / f"{name}.cubin"
    cubin.write_bytes(k.asm["cubin"])
    sass = subprocess.check_output(["cuobjdump", "-sass", str(cubin)], text=True)
    cubin.with_suffix(".sass").write_text(sass)
    words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
    assert words
    return dict(
        code=hashlib.sha256("".join(words).encode()).hexdigest(),
        regs=k.n_regs,
        smem=k.metadata.shared,
        spill=k.n_spills,
        bar=len(re.findall(r"\bBAR\.", sass)),
    )


def verify(s, seed, cache, resources):
    scores = json.loads(
        (
            ROOT
            / (
                "small.json"
                if s in (128, 256, 384, 640, 768, 896)
                else "selection.json"
            )
        ).read_text()
    )

    def select(prefix):
        return min(
            (d for name, d in scores.items() if name.startswith(prefix + "_")),
            key=lambda d: np.median(d[str(s)]),
        )["config"]

    conf = {mode: select(mode) for mode in ("tl", "reg", "post")}
    conf["parent"] = conf["reg"][:5]
    conf["replay"] = conf["parent"] + ["replay"]
    conf["gluon"] = conf["reg"]
    args, ref = inputs(s, seed)
    ref = ref.float()
    x, y, _ = args
    graphs = {}
    meta = {}
    for key, cfg in conf.items():
        m, n, w, t, o = cfg[:5]
        k, extra = gluon_reg(cfg) if key == "gluon" else multi(cfg, cache)
        grid = (s // m, s // n, 1) if o == 0 else (s // n, s // m, 1)
        call = (*args, *extra)
        y.fill_(float("nan"))
        k[grid](*call)
        got = y.cpu().float()
        torch.testing.assert_close(got, ref, rtol=0.008, atol=1e-6)
        name = ("gluon_" if key == "gluon" else "test_") + "_".join(map(str, cfg))
        if name not in resources:
            resources[name] = save(k, name)
        meta[key] = dict(
            name=name, max_abs=float((got - ref).abs().max()), **resources[name]
        )
        graphs[key] = capture(k, call, grid)
    assert meta["parent"]["code"] == meta["replay"]["code"]
    for g in graphs.values():
        time_us(g, 40)
    reps = max(
        1,
        int(
            np.ceil(
                (50000 if seed >= 903 else 12000)
                / (32 * min(time_us(g, 5) for g in graphs.values()))
            )
        ),
    )
    rng = random.Random(seed + s)
    records = []
    for _ in range(15):
        keys = list(graphs)
        rng.shuffle(keys)
        records.append({key: time_us(graphs[key], reps) for key in keys})
    us = {k: np.asarray([x[k] for x in records]) for k in graphs}
    report = dict(
        aa=float(np.median(abs(us["parent"] / us["replay"] - 1))),
        medians={k: float(np.median(v)) for k, v in us.items()},
    )
    prng = np.random.default_rng(seed)
    for b, c in (("tl", "reg"), ("tl", "post"), ("replay", "reg"), ("gluon", "reg")):
        r = us[b] / us[c]
        report[b + "_over_" + c] = dict(
            ratio=float(np.median(r)),
            wins=int(sum(r > 1)),
            ci=np.quantile(
                np.median(prng.choice(r, (10000, 15)), axis=1), [0.025, 0.975]
            ).tolist(),
        )
    print(s, conf, report, flush=True)
    return dict(config=conf, meta=meta, reps=32 * reps, samples=records, summary=report)


if __name__ == "__main__":
    assert (
        len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
        and torch.cuda.device_count() == 1
    )
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    seed = int(sys.argv[1])
    cache = {}
    resources = {}
    d = dict(seed=seed, triton=triton.__version__, results={})
    sizes = (512, 1024, 384) if seed >= 903 else (512, 1024, 2048, 3072, 384)
    if seed >= 905:
        sizes = (3072,)
    for size in sizes:
        d["results"][size] = verify(size, seed, cache, resources)
        (ROOT / f"run_{seed}.json").write_text(json.dumps(d, indent=2))
