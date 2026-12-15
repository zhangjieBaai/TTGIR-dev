"""Directed correctness checks, distinct from all measured shapes."""

import csv
import tempfile
from pathlib import Path

import torch

from bench import start
from cases import ROOT, Case
from further import balanced_rms
from reference import errors, oracle
from stripmine import versions
from transforms import rms_weight
from trial import compile_ir


def check(case, cfg, tmp):
    obj, grid, args = case.compile(cfg)
    if case.op == "rms":
        # Test signed zero, small exact powers, negative and positive weights.
        w = args[4]
        vals = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, 2**-20, -(2**-20), 3.0, -3.0],
            device="cuda",
            dtype=w.dtype,
        )
        w.copy_(vals.repeat(w.numel() // len(vals)))
        args[2][0].zero_()
        args[2][1].fill_(-1.0)
    ref = case.validate(obj, grid, args)
    cpu_err = max(errors(ref, oracle(case)))
    assert cpu_err < 0.007
    ir = obj.asm["ttgir"]
    if case.op == "passing":
        patches = versions(ir)
    else:
        patches = {"narrow": rms_weight(ir), "signed": balanced_rms(ir)}
    raw = tuple(
        v
        for v, ty in zip(args, obj.src.signature.values(), strict=True)
        if ty != "constexpr"
    )
    for key, code in patches.items():
        k = compile_ir(tmp, key, code, cfg)
        got = case.validate(k, grid, raw)
        for _ in range(3):
            case.validate(k, grid, raw, got)
        mismatch = sum(
            (a.view(torch.uint8) != b.view(torch.uint8)).sum().item()
            for a, b in zip(got, ref, strict=True)
        )
        peak = max(
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(got, ref, strict=True)
        )
        if key != "narrow":
            assert mismatch == 0, (case.shape, key, mismatch, peak)
        yield {
            "op": case.op,
            "shape": "x".join(map(str, case.shape)),
            "variant": key,
            "byte_differences": mismatch,
            "peak_abs": peak,
            "base_rel_l2": cpu_err,
        }


if __name__ == "__main__":
    start()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        rows = []
        for length in [2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65]:
            for dim, cfg in [(4096, (256, 4, 3)), (4080, (512, 1, 3))]:
                case = Case("passing", [2, length, 8, dim], 871)
                rows.extend(check(case, cfg, tmp))
            print("checked", length, flush=True)
        for n in [2048, 3072, 5120, 8192]:
            case = Case("rms", [256, n], 871)
            rows.extend(check(case, (4, 3), tmp))
        with (ROOT / "edges.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(len(rows), "edge comparisons")
