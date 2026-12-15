import json
import sys

import numpy as np
import torch

from reg import reg
from run import ROOT, capture, compile_case, get, inputs, time_us


def multi(cfg, cache):
    if len(cfg) == 9:
        m, n, w, t, o, a, b, lr, rev = cfg
        k, _ = compile_case(cfg[:5], cache)
        return get("_linear", reg(k.asm["ttgir"], m, n, w, a, b, lr, rev), w), ()
    return compile_case(cfg, cache)


def scan():
    configs = {}
    for name in ("tune", "linear"):
        configs.update(
            {
                k: v["config"]
                for k, v in json.loads((ROOT / f"{name}.json").read_text()).items()
            }
        )
    for w in (1, 2, 4, 8):
        for m, n in (
            (16, 16),
            (16, 32),
            (32, 16),
            (32, 32),
            (32, 64),
            (64, 32),
            (64, 64),
        ):
            if 4 <= m * n // (32 * w) <= 32:
                for t, o in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                    configs[f"tl_{m}_{n}_{w}_{t}_{o}"] = [m, n, w, t, o]
    cache = {}
    small = "--small" in sys.argv
    sizes = (128, 256, 384, 640, 768, 896) if small else (512, 1024, 2048, 3072)
    ds = {size: inputs(size, 92)[0] for size in sizes}
    results = {}
    for name, cfg in configs.items():
        m, n, w, t, o = cfg[:5]
        k, tail = multi(cfg, cache)
        record = dict(config=cfg)
        for size, args in ds.items():
            grid = (size // m, size // n, 1) if o == 0 else (size // n, size // m, 1)
            graph = capture(k, (*args, *tail), grid)
            record[size] = [time_us(graph, 3) for _ in range(3)]
        results[name] = record
        if len(results) % 40 == 0:
            for size in ds:
                print(
                    len(results),
                    size,
                    [
                        (
                            key,
                            min(
                                [
                                    (round(float(np.median(v[size])), 3), n)
                                    for n, v in results.items()
                                    if n.startswith(key)
                                ],
                                default=None,
                            ),
                        )
                        for key in ("tl", "post", "reg")
                    ],
                    flush=True,
                )
    (ROOT / ("small.json" if small else "selection.json")).write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    scan()
