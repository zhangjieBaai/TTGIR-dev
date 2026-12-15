"""Microbenchmark for per-program global workspace lifetime reuse, not a fast Hadamard."""

import json
import random
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from experiment import capture, sample, snapshot, timed  # noqa: E402


@triton.jit
def stages(x, y, first, second, PRIVATE: tl.constexpr):
    i = tl.arange(0, 128)
    base = tl.program_id(0) * 128
    a = tl.load(x + base + i)
    offset = 0 if PRIVATE else base
    tl.store(first + offset + i, a)
    tl.debug_barrier()
    other = tl.load(first + offset + (i ^ 1), volatile=True)
    b = tl.where(i % 2 == 0, a + other, other - a)
    tl.debug_barrier()
    tl.store(second + offset + i, b)
    tl.debug_barrier()
    peer = tl.load(second + offset + (i ^ 2), volatile=True)
    tl.store(y + base + i, tl.where((i & 2) == 0, b + peer, peer - b))


@triton.jit
def direct(x, y):
    j = tl.program_id(0) * 128 + tl.arange(0, 32) * 4
    a, b, c, d = (
        tl.load(x + j),
        tl.load(x + j + 1),
        tl.load(x + j + 2),
        tl.load(x + j + 3),
    )
    tl.store(y + j, (a + b) + (c + d))
    tl.store(y + j + 1, (a - b) + (c - d))
    tl.store(y + j + 2, (a + b) - (c + d))
    tl.store(y + j + 3, (a - b) - (c - d))


def compile_variants():
    def compile_stages(private):
        return triton.compile(
            ASTSource(
                stages,
                signature=dict(
                    x="*i32", y="*i32", first="*i32", second="*i32", PRIVATE="constexpr"
                ),
                constexprs={"PRIVATE": private},
            ),
            options=dict(num_warps=4),
        )

    # The template is never launched. The two scratch pointers must be bound first.
    text = compile_stages(True).asm["ttgir"]
    (ROOT / "template.ttgir").write_text(text)
    lines = text.splitlines()
    entry = next(i for i, l in enumerate(lines) if "tt.func public" in l)
    header = lines[entry]
    lines[entry] = (
        header.partition(", %first:")[0]
        + ") attributes"
        + header.partition(") attributes")[2]
    )
    alloc = " = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 512 : i32} : !tt.ptr<i32>"
    lines.insert(entry + 1, "    %second" + alloc)
    lines.insert(entry + 1, "    %first" + alloc)
    dual = "\n".join(lines) + "\n"
    assert dual.count("barrier") == 3 and dual.count("isVolatile = true") == 2
    single = dual.replace("    %second" + alloc + "\n", "").replace(
        "%second ", "%first "
    )
    assert "%second" not in single
    ks = {}
    for name, ir, size in [("dual", dual, 1024), ("reuse", single, 512)]:
        path = ROOT / f"{name}.ttgir"
        path.write_text(ir)
        k = triton.compile(str(path))
        assert (k.metadata.global_scratch_size, k.metadata.global_scratch_align) == (
            size,
            128,
        )
        assert k.asm["ptx"].count("bar.sync") == 3
        path.with_suffix(".ptx").write_text(k.asm["ptx"])
        ks[name] = k
    ks["workspace"] = compile_stages(False)
    ks["direct"] = triton.compile(
        ASTSource(direct, signature=dict(x="*i32", y="*i32")), options=dict(num_warps=1)
    )
    return ks


class ScratchPool:
    """Serve one resident workspace. All launches are serial on the same stream."""

    def __init__(self, nbytes):
        self.size = nbytes
        self.buf = torch.full(
            (nbytes // 4 + 128,), -10000000, dtype=torch.int32, device="cuda"
        )
        self.requests = []

    def __call__(self, size, alignment, stream):
        assert size == self.size and alignment == 128
        assert stream == torch.cuda.current_stream().cuda_stream
        self.requests.append([size, alignment])
        view = self.buf[64:-64]
        assert view.data_ptr() % alignment == 0
        return view


def test(ks, n, seed):
    cpu = torch.randint(
        -10000,
        10000,
        (n, 128),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(seed),
    )
    h = torch.tensor(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        dtype=torch.int64,
    )
    ref = (cpu.long().reshape(-1, 4) @ h).int().reshape(n, 128)
    x = cpu.cuda()
    y = torch.empty_like(x)
    pools = {
        name: ScratchPool(n * k.metadata.global_scratch_size)
        for name, k in ks.items()
        if k.metadata.global_scratch_size
    }
    w = torch.empty_like(x)
    graphs = {}
    for key, k in ks.items():
        if key in pools:
            triton.set_allocator(pools[key])
        launch = k[(n, 1, 1)]
        args = (x, y, w, w, False) if key == "workspace" else (x, y)
        for _ in range(3):
            y.fill_(-10000000)
            launch(*args)
            torch.testing.assert_close(y.cpu(), ref, atol=0, rtol=0)
        if key in pools:
            pool = pools[key]
            assert len(pool.requests) == 3
            b = pool.buf.cpu()
            assert (b[:64] == -10000000).all() and (b[-64:] == -10000000).all()
            blocks = b[64:-64].reshape(n, -1)
            if key == "dual":
                assert torch.equal(blocks[:, :128], cpu)
            pairs = cpu.reshape(-1, 2)
            stage1 = torch.stack(
                (pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]), dim=-1
            ).reshape(n, 128)
            assert torch.equal(blocks[:, -128:], stage1)
        graphs[key] = capture(launch, args)
    if n == 1:
        return dict(requests={name: p.requests[0] for name, p in pools.items()})
    triton.set_allocator(pools["dual"])
    graphs["repeat"] = capture(ks["dual"][(n, 1, 1)], (x, y))
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    if duration > 10:
        for key in graphs:
            timed(graphs[key], 200)
    result = sample(graphs, list(graphs), 15, duration, random.Random(seed + n))
    result["requests"] = {name: p.requests[0] for name, p in pools.items()}
    torch.cuda.synchronize()
    return result


def main():
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    seed = int(sys.argv[1])
    ks = compile_variants()
    out = {"seed": seed, "device": snapshot(), "points": {}}
    for n in (1, 4096, 65536):
        out["points"][n] = test(ks, n, seed)
        print(n, out["points"][n]["requests"], flush=True)
    out["device_end"] = snapshot()
    (ROOT / f"run_{seed}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
