"""Focused follow-up tackling reuse sensitivity at the selected 48 MiB working set."""

import json
import os
import random
import sys

import numpy as np
import torch
import triton
import triton.language as tl
from triton.compiler import ASTSource

from probe import ROOT, alternative, compile_file, source, together
from run import Pool, runner, sample, snapshot
from sweep import group


@triton.jit
def control(X, Z, N, M: tl.constexpr, P: tl.constexpr):
    offs = tl.program_id(0) * (M * 64) + tl.arange(0, M * 64)
    a = tl.load(X + offs, eviction_policy=P)
    b = tl.load(X + N * 64 + offs, eviction_policy=P)
    tl.store(Z + offs, a + b)


def test(seed):
    n = 131072
    rng = random.Random(seed)
    data = dict(seed=seed, device=snapshot(), points={})
    ks = {}
    for m, w in ((4, 1), (8, 2), (16, 4), (32, 4), (64, 8), (128, 4)):
        for policy in ("", "evict_first", "evict_last"):
            src = ASTSource(
                control,
                signature=dict(
                    X="*fp16", Z="*fp16", N="i32", M="constexpr", P="constexpr"
                ),
                constexprs=dict(M=m, P=policy),
                attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
            )
            ks[f"load_{m}_{w}_{policy}"] = triton.compile(
                src, options=dict(num_warps=w)
            )
    ks["serial"] = source(2, 128, 4)
    ks["merged"] = compile_file("cache_merged", group(ks["serial"].asm["ttgir"], 128))
    ks["gluon"] = alternative(together, 128, 4)
    pool = Pool(n)
    triton.set_allocator(pool)
    x = torch.randn(
        (4, 2, n, 64),
        device="cuda",
        dtype=torch.float16,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    y = torch.empty((4, n, 64), device="cuda", dtype=torch.float16)
    refs = (x[:, 0].cpu().float() + x[:, 1].cpu().float()).half()
    for length in (1, 4):
        graphs = {}
        for name, k in ks.items():
            m = int(name.split("_")[1]) if name.startswith("load_") else 128
            fn = runner(k, n // m)
            args = [(x[i], y[i], n) for i in range(length)]
            y.fill_(float("nan"))
            for arg in args:
                fn(*arg)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for i in range(32):
                    fn(*args[i % length])
            g.replay()
            torch.testing.assert_close(y[:length].cpu(), refs[:length], atol=0, rtol=0)
            graphs[name] = g
        pool.verify()
        if seed == 837:
            measures = sample(graphs, list(graphs), 5, 3, rng)
            best = min(
                [k for k in graphs if k.startswith("load_")],
                key=lambda k: np.median([r[k] for r in measures["us"]]),
            )
        else:
            best = json.loads((ROOT / "cache_837.json").read_text())["points"][
                str(length)
            ]["best"]
            graphs["aa"] = graphs["serial"]
            arms = list(
                dict.fromkeys(["serial", "aa", "merged", "gluon", "load_32_4_", best])
            )
            measures = sample(graphs, arms, 15, 50 if seed >= 840 else 10, rng)
        print(
            length,
            best,
            {
                k: round(float(np.median([r[k] for r in measures["us"]])), 4)
                for k in measures["us"][0]
            },
            flush=True,
        )
        data["points"][length] = dict(best=best, samples=measures)
    data["peak_reserved"] = torch.cuda.max_memory_reserved()
    (ROOT / f"cache_{seed}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    test(int(sys.argv[1]))
