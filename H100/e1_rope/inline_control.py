"""Counterexample check only. Inline assembly is outside the native DSL comparison."""

import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from build import compile_source, describe, runner
from experiment import inputs


@triton.jit
def inline_exchange(x, skip, cos, sin, residual, out):
    row = tl.program_id(0)
    i = tl.arange(0, 256)
    idx = row * 256 + i
    r = tl.load(x + idx) + tl.load(skip + idx)
    tl.store(residual + idx, r)
    tl.inline_asm_elementwise(
        "barrier.cluster.arrive.aligned; mov.u32 $0, 0;",
        constraints="=r",
        dtype=tl.int32,
        is_pure=False,
        pack=1,
        args=[],
    )
    j = row * 128 + (i & 127)
    c = tl.load(cos + j)
    s = tl.load(sin + j)
    tl.inline_asm_elementwise(
        "barrier.cluster.wait.aligned; mov.u32 $0, 0;",
        constraints="=r",
        dtype=tl.int32,
        is_pure=False,
        pack=1,
        args=[],
    )
    other = tl.load(residual + row * 256 + (i ^ 128), volatile=True)
    tl.store(out + idx, r * c + tl.where(i < 128, -other, other) * s)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    meta = json.loads((root / "artifacts/meta.json").read_text())
    rows = []
    for warps in (1, 4):
        k = compile_source(inline_exchange, {}, dict(num_ctas=2, num_warps=warps))
        m = describe(f"inline_w{warps}", k)
        assert m["barriers"] == 1
        m["same_as_split"] = m["code"] == meta[f"normal_w{warps}_split"]["code"]
        m["warps"] = warps
        m["errors"] = []
        for n in (1, 256, 4096):
            a, guards, ref, y = inputs(n, 407 + n, "random")
            a[-2].fill_(float("nan"))
            a[-1].fill_(float("nan"))
            runner(k, n)(*a)
            torch.testing.assert_close(a[-2].cpu(), ref, atol=0, rtol=0)
            got = a[-1].cpu().double()
            torch.testing.assert_close(got, y, atol=2e-6, rtol=2e-6)
            m["errors"].append((got - y).abs().max().item())
        rows.append(m)
    report = json.dumps(rows, indent=2)
    print(report)
    (root / "artifacts/inline.json").write_text(report + "\n")
