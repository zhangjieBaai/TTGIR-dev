import json
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parent
IR = ROOT / "artifacts"
IR.mkdir(exist_ok=True)


@triton.jit
def swiglu_t(
    x,
    y,
    n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TRANS: tl.constexpr,
    ORDER: tl.constexpr,
):
    pm = tl.program_id(0 if ORDER == 0 else 1)
    pn = tl.program_id(1 if ORDER == 0 else 0)
    m = pm * BM + tl.arange(0, BM)
    j = pn * BN + tl.arange(0, BN)
    idx = m[:, None] * (2 * n) + j[None, :]
    a = tl.load(x + idx).to(tl.float32)
    b = tl.load(x + n + idx).to(tl.float32)
    z = ((a * tl.sigmoid(a)) * b).to(tl.bfloat16)
    if TRANS:
        tl.store(y + j[:, None] * n + m[None, :], tl.trans(z))
    else:
        tl.store(y + j[None, :] * n + m[:, None], z)


def source(m, n, w, t, o):
    spec = ASTSource(
        swiglu_t,
        signature=dict(
            x="*bf16",
            y="*bf16",
            n="i32",
            BM="constexpr",
            BN="constexpr",
            TRANS="constexpr",
            ORDER="constexpr",
        ),
        constexprs=dict(BM=m, BN=n, TRANS=t, ORDER=o),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(3)},
    )
    k = triton.compile(spec, options={"num_warps": w})
    return k


def blocked(a, b, ta, tb, wa, wb, order):
    return (
        f"#ttg.blocked<{{sizePerThread = [{a}, {b}], threadsPerWarp = [{ta}, {tb}], "
        f"warpsPerCTA = [{wa}, {wb}], order = [{order}, {1-order}]}}>"
    )


def rewrite(ir, m, n, w, v, u, wr):
    # Give input and output the same warp tile. Keep coalescing at both ends.
    wc = w // wr
    tc = min(32, n // wc // v)
    tr = min(32, m // wr // u)
    if min(tc, tr) < 1 or m < wr * 32 // tc or n < wc * 32 // tr:
        raise ValueError
    lines = ir.splitlines()
    assert lines[0].startswith("#blocked = ") and lines[1].startswith("#blocked1 = ")
    assert ir.count("ttg.convert_layout") == 1
    lines[0] = "#blocked = " + blocked(1, v, 32 // tc, tc, wr, wc, 1)
    lines[1] = "#blocked1 = " + blocked(u, 1, tr, 32 // tr, wr, wc, 0)
    return "\n".join(lines) + "\n"


def get(name, ir, w):
    path = IR / f"{name}.ttgir"
    path.write_text(ir)
    return triton.compile(str(path), options={"num_warps": w})


def capture(k, args, grid):
    launch = k[grid]
    for _ in range(3):
        launch(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(32):
            launch(*args)
    graph.replay()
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


def inputs(n, seed):
    cpu = torch.randn(
        (n, 2 * n), generator=torch.Generator().manual_seed(seed), dtype=torch.bfloat16
    )
    x = cpu.cuda()
    a, b = cpu.float().chunk(2, dim=1)
    expected = (a * torch.sigmoid(a) * b).bfloat16().T.contiguous()
    return (x, torch.empty((n, n), device="cuda", dtype=torch.bfloat16), n), expected


def compile_case(config, cache):
    m, n, w, t, o, *extra = config
    base = tuple(config[:5])
    if base not in cache:
        cache[base] = source(*base)
    k = cache[base]
    if extra:
        ir = k.asm["ttgir"]
        if extra[0] != "replay":
            ir = rewrite(ir, m, n, w, *extra)
        k = get("_search", ir, w)
        tail = ()
    else:
        tail = (m, n, t, o)
    return k, tail


def bench(config, cache, data, full=True):
    k, tail = compile_case(config, cache)
    m, n, w, t, o = config[:5]
    args, exp = data
    x, y, size = args
    grid = (size // m, size // n, 1) if o == 0 else (size // n, size // m, 1)
    call = (*args, *tail)
    if full:
        y.fill_(float("nan"))
        k[grid](*call)
        got = y.cpu().float()
        err = (got - exp.float()).abs().max().item()
        torch.testing.assert_close(got, exp.float(), rtol=0.008, atol=1e-6)
    else:
        err = None
    graph = capture(k, call, grid)
    return graph, dict(config=config, regs=k.n_regs, smem=k.metadata.shared, err=err)


def search():
    data = inputs(1024, 91)
    cache = {}
    all_scores = {}

    def measure(key, config):
        try:
            graph, info = bench(config, cache, data, False)
        except ValueError:
            return
        samples = [time_us(graph, 8) for _ in range(5)]
        info.update(samples=samples, us=float(np.median(samples)))
        all_scores[key] = info
        if info["us"] == min(q["us"] for q in all_scores.values()):
            print(key, info, flush=True)

    for m, n, w in [
        (16, 16, 1),
        (16, 32, 1),
        (32, 16, 1),
        (32, 32, 1),
        (16, 32, 2),
        (32, 16, 2),
        (32, 32, 2),
        (16, 64, 2),
        (64, 16, 2),
        (32, 32, 4),
        (64, 32, 4),
        (32, 64, 4),
        (64, 64, 4),
        (32, 64, 8),
        (64, 32, 8),
        (64, 64, 8),
        (128, 32, 8),
        (32, 128, 8),
    ]:
        for t, o in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            measure(f"tl_{m}_{n}_{w}_{t}_{o}", [m, n, w, t, o])
    (ROOT / "tune.json").write_text(json.dumps(all_scores, indent=2))
    print("tl done", flush=True)
    for m, n, w in [
        (16, 16, 1),
        (16, 32, 1),
        (32, 16, 1),
        (32, 32, 1),
        (32, 32, 2),
        (32, 32, 4),
        (32, 64, 4),
        (64, 32, 4),
        (64, 64, 4),
    ]:
        for wr in [1] if w == 1 else [1, 2] if w == 2 else [1, 2, 4]:
            for v, u in [
                (8, 8),
                (8, 4),
                (8, 2),
                (4, 8),
                (4, 4),
                (4, 2),
                (2, 4),
                (2, 2),
            ]:
                measure(f"post_{m}_{n}_{w}_{v}_{u}_{wr}", [m, n, w, 0, 0, v, u, wr])
    (ROOT / "tune.json").write_text(json.dumps(all_scores, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    search()
