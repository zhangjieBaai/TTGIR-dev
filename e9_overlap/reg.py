import json

import numpy as np
import torch

from run import ROOT, blocked, capture, compile_case, get, inputs, time_us


def reg(ir, m, n, w, a, b, lr, rev):
    lc = 32 // lr
    wr = m // a // lr
    wc = n // b // lc
    assert wr * wc == w
    lines = ir.splitlines()

    def bits(dim, N, start):
        return [
            [0, 2**i * start] if dim else [2**i * start, 0]
            for i in range(N.bit_length() - 1)
        ]

    r = bits(0, a, 1) + bits(1, b, 1)
    lanes = bits(1, lc, b) + bits(0, lr, a)
    q = bits(1, wc, b * lc) + bits(0, wr, a * lr)
    if rev:
        lanes = bits(0, lr, a) + bits(1, lc, b)
        q = bits(0, wr, a * lr) + bits(1, wc, b * lc)
    linear = f"#ttg.linear<{{register = {r}, lane = {lanes}, warp = {q}, block = []}}>"
    lines[0] = "#blocked = " + blocked(a, b, lr, lc, wr, wc, 1 - rev)
    lines[1] = "#blocked1 = " + linear
    return "\n".join(lines) + "\n"


def scan():
    data = inputs(1024, 91)
    cache = {}
    scores = {}
    for a, b in [(2, 4), (4, 2), (4, 4), (8, 2), (2, 8), (8, 4), (4, 8), (8, 8)]:
        for lr in [2, 4, 8, 16]:
            for wr, wc in [(1, 1), (1, 2), (2, 1), (2, 2)]:
                m, n, w = lr * a * wr, 32 // lr * b * wc, wr * wc
                if m < 16 or n < 16 or m > 128 or n > 128:
                    continue
                conf = (m, n, w, 0, 0)
                parent, _ = compile_case(conf, cache)
                txt = reg(parent.asm["ttgir"], m, n, w, a, b, lr, 0)
                k = get("_linear", txt, w)
                graph = capture(k, data[0], (1024 // m, 1024 // n, 1))
                samples = [time_us(graph, 8) for _ in range(5)]
                key = f"reg_{m}_{n}_{w}_{a}_{b}_{lr}"
                scores[key] = dict(
                    config=conf + (a, b, lr, 0),
                    us=float(np.median(samples)),
                    samples=samples,
                    smem=k.metadata.shared,
                    regs=k.n_regs,
                )
                if scores[key]["us"] == min(d["us"] for d in scores.values()):
                    print(key, scores[key], flush=True)
    (ROOT / "linear.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    scan()
