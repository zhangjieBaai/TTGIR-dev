"""Measure two TTGIR variants on the independently tuned, already-fused parent."""

import difflib
import json
import re
import sys

import torch
import triton

from chain import ROOT, SRC, variants

sys.path.insert(0, str(SRC))
from run import BATCH, data, describe, snapshot  # noqa: E402
from tza import TARGET, compile_kernel  # noqa: E402

sys.path.insert(0, str(SRC.parent / "e12_k3_rh"))
from bench import new_graph, sample  # noqa: E402


def normalize(ir):
    return re.sub(r'loc\("[^"]*?/(kernels|tza)\.py"', 'loc("tza.py"', ir)


def run(seed):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    sel = json.loads((SRC / "run_102.json").read_text())
    parent = min(sel["med"], key=sel["med"].get)
    assert parent == "fused_8_1_1"
    original = compile_kernel(8, 1, 1, True)
    ir = (SRC / "fused.ttgir").read_text()
    assert normalize(original.asm["ttgir"]) == normalize(ir)
    programs = {"fused": original}
    for name, t in variants(ir).items():
        path = ROOT / (name + ".ttgir")
        path.write_text(t)
        programs[name] = triton.compile(
            str(path), target=TARGET, options=dict(num_warps=8, num_stages=3)
        )
        if name != "replay":
            (ROOT / (name + ".diff")).write_text(
                "".join(
                    difflib.unified_diff(
                        ir.splitlines(True),
                        t.splitlines(True),
                        fromfile="fused.ttgir",
                        tofile=path.name,
                    )
                )
            )
    x, y, tmp, out, mid, ref, delta = data(seed)
    meta = {}
    graphs = {}
    before = snapshot()
    for name, k in programs.items():
        fn = k[(BATCH, 1, 1)]
        args = (x, y, x, out[1:-1]) + ((True, 1, 1) if name == "fused" else ())
        out.fill_(-77)
        fn(*args)
        torch.testing.assert_close(out[1:-1].cpu(), ref, atol=0, rtol=0)
        assert (out[[0, -1]] == -77).all()
        meta[name] = describe(str(ROOT / name), k)
        graphs[name] = new_graph(fn, args)
    assert meta["fused"] == meta["replay"] == sel["meta"][parent]
    raw = sample(graphs, seed, False, 28)
    # Additional correctness check with dense BF16, including non-dyadic FP32 products.
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x.normal_(generator=rng)
    y.normal_(generator=rng)
    reference = None
    for name, k in programs.items():
        fn = k[(BATCH, 1, 1)]
        args = (x, y, x, out[1:-1]) + ((True, 1, 1) if name == "fused" else ())
        out.fill_(float("nan"))
        fn(*args)
        if reference is None:
            reference = out[1:-1].clone()
        assert torch.equal(reference, out[1:-1])
    d = dict(
        seed=seed,
        device=before,
        device_end=snapshot(),
        meta=meta,
        raw=raw,
        revision=parent,
        batch=BATCH,
        dense_bitwise=True,
        dyadic_exact=True,
        round_delta=delta,
    )
    (ROOT / f"run_{seed}.json").write_text(json.dumps(d, indent=2) + "\n")
    from statistics import median

    print(
        seed,
        {k: round(median(r[k] for r in raw["us"]), 3) for k in programs},
        flush=True,
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
