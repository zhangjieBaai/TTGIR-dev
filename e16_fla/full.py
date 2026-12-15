"""Run the public chunk_kda API. Pin only h_o, leaving the other upstream stages intact."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from fla.ops.kda import chunk_kda, naive_recurrent_kda
from torch.nn import functional as F

from bench import device, errors, grid_for, launch_args, measure, raw_args, start
from kernel import impl, jit, recompile


def make_inputs(shape, seed):
    b, t, h, k, v = shape
    gen = torch.Generator().manual_seed(seed)

    def rand(width):
        return torch.randn((b, t, h, width), generator=gen)

    q = F.normalize(rand(k), dim=-1).bfloat16()
    key = F.normalize(rand(k), dim=-1).bfloat16()
    return (
        q,
        key,
        rand(v).bfloat16(),
        F.logsigmoid(rand(k)) / 10,
        rand(1).squeeze(-1).sigmoid().bfloat16(),
    )


class Pinned:
    def __init__(self, out):
        self.conf = json.loads((out / "selection.json").read_text())["config"]
        self.ir = (out / "parent.ttgir").read_text()
        self.cases = {
            tag: recompile(out / (tag + ".ttgir"), self.conf)
            for tag in ("replay", "tri", "both")
        }
        self.calls = 0

    def __getitem__(self, grid_fn):
        def call(**kwargs):
            bv, w, s = self.conf
            assert (
                kwargs["gk_last"] is None
                and kwargs["h0"] is None
                and kwargs["ht"] is None
            )
            assert kwargs["cu_seqlens"] is None and kwargs["chunk_offsets"] is None
            assert not kwargs["STATE_V_FIRST"] and kwargs["BT"] == 64
            xs = tuple(kwargs[name] for name in ("q", "k", "w", "u", "Aqk", "gk"))
            assert all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in xs)
            assert (
                all(t.dtype == torch.bfloat16 for t in xs[:5])
                and xs[5].dtype == torch.float32
            )
            y = kwargs["o"]
            assert kwargs["scale"] == kwargs["K"] ** -0.5 and kwargs["T"] == xs[0].size(
                1
            )
            grid = grid_for(xs, bv)
            assert grid[0] == grid_fn({"BV": bv})[0]
            if "parent" not in self.cases:
                obj = jit.warmup(
                    *raw_args(xs, y, self.conf), grid=grid, num_warps=w, num_stages=s
                )
                assert obj.asm["ttgir"] == self.ir
                self.cases["parent"] = obj
            args = (
                raw_args(xs, y, self.conf)
                if self.tag == "parent"
                else launch_args(xs, y)
            )
            self.calls += 1
            return self.cases[self.tag][grid](*args)

        return call


def run(out, seed):
    start()
    torch.cuda.set_per_process_memory_fraction(0.0025)
    shape = json.loads((out / "selection.json").read_text())["shape"]
    report = dict(
        seed=seed,
        device=device(),
        errors={},
        shape=shape,
        torch=torch.__version__,
        triton=triton.__version__,
    )
    params = make_inputs(shape, seed)
    ref = naive_recurrent_kda(*params)[0]
    args = tuple(x.cuda() for x in params)
    fixed = Pinned(out)
    graphs = {}
    pool = torch.cuda.graph_pool_handle()
    known = None

    # The node is shared. Limit the cache flush used for tuning the other FLA kernels.
    def small_cache():
        return torch.empty(
            (32 if seed != 601 else 64) * 1024**2, dtype=torch.uint8, device="cuda"
        )

    def invoke():
        return chunk_kda(*args)[0]

    with patch.object(
        triton.runtime.driver.active, "get_empty_cache_for_benchmark", small_cache
    ), patch.object(impl, "chunk_kda_fwd_kernel_h_o", fixed):
        for key in ("parent", "replay", "tri", "both"):
            fixed.tag = key
            result = invoke().cpu()
            assert fixed.calls > 0
            if known is None:
                known = result
            assert torch.equal(known.view(torch.uint8), result.view(torch.uint8))
            report["errors"][key] = err = errors(result, ref)
            print(key, err, torch.cuda.max_memory_reserved(), flush=True)
            assert err["relative_l2"] < 0.01
            graph = torch.cuda.CUDAGraph()
            before = fixed.calls
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream(), pool=pool):
                for _ in range(4):
                    y = invoke()
            assert fixed.calls == before + 4
            graph.replay()
            assert torch.equal(y.cpu().view(torch.uint8), known.view(torch.uint8))
            del y
            graphs[key] = graph
    report.update(
        measure(graphs, seed, 0, 15),
        peak_reserved=torch.cuda.max_memory_reserved(),
        device_end=device(),
    )
    (out / f"full_{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("full", shape, report["med"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
