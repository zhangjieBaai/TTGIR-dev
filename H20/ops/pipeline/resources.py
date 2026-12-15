"""Query driver residency limits for the exact measured cubins, not achieved occupancy."""

import tempfile
from pathlib import Path

from cuda.bindings import driver as cu

from bench import start
from cases import Case
from state_pass import SHAPES, folder_for, rewrite
from summarize import read, save
from trial import compile_ir

from .policy import ROOT, sha, variants


def query(shape, tmp):
    folder = folder_for(shape)
    rec = read(ROOT / folder.name / "confirm921.json")
    cfg = rec["config"]
    case = Case("state", shape, 941)
    grid, args = case.build(*cfg[:-2])
    ir = (folder / "parent.ttgir").read_text()
    old = rewrite(ir, shape, cfg, grid, args)
    for key, code in {"old": old, **variants("confirm", old, shape)}.items():
        assert sha(code) == rec["ir_hash"][key]
        kernel = compile_ir(tmp, key, code, cfg)
        kernel[grid]  # initialize the CUDA function handle
        shared = kernel.metadata.shared
        meta = rec["metadata"][key]
        assert (kernel.n_regs, shared) == (meta["regs"], meta["shared"])
        status, n = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            cu.CUfunction(kernel.function), cfg[-2] * 32, shared
        )
        assert status == cu.CUresult.CUDA_SUCCESS
        yield {
            "shape": folder.name,
            "method": key,
            "warps": cfg[-2],
            "regs": kernel.n_regs,
            "shared_bytes": shared,
            "blocks_per_sm_limit": n,
            "warps_per_sm_limit": n * cfg[-2],
        }


if __name__ == "__main__":
    start()
    with tempfile.TemporaryDirectory() as tmp:
        results = [row for shape in SHAPES for row in query(shape, Path(tmp))]
    save("pipeline/resources", results)
