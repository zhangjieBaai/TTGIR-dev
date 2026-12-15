"""Independent seeded trials on a frozen autotune winner."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
import triton

from bench import capture, device, jobs, measure, metadata, save, sha, start
from cases import PLAN, Case
from reference import errors, oracle
from transforms import variants


def compile_ir(tmp, name, code, cfg):
    path = tmp / (name + ".ttgir")
    path.write_text(code)
    return triton.compile(
        str(path), options={"num_warps": cfg[-2], "num_stages": cfg[-1]}
    )


def build(case, folder):
    sel = json.loads((folder / "selection.json").read_text())
    cfg = sel["config"]
    assert case.shape == sel["shape"] and case.op == sel["op"]
    base, grid, args = case.compile(cfg)
    ir = (folder / "parent.ttgir").read_text()
    assert (
        list(grid) == sel["grid"]
        and ir == base.asm["ttgir"]
        and sha(ir.encode()) == sel["parent_sha256"]
    )
    signature = base.src.signature
    raw = tuple(
        v for v, t in zip(args, signature.values(), strict=True) if t != "constexpr"
    )
    return sel, cfg, base, grid, args, raw, ir


def run(op, shape, folder, tmp, seed, suite):
    case = Case(op, shape, seed)
    sel, cfg, base, grid, args, raw, ir = build(case, folder)
    ref = case.validate(base, grid, args)
    err = errors(ref, oracle(case))
    assert max(err) < 0.007, (op, shape, err)
    if suite == "run":
        patches = variants(op, ir, base.src.signature, args, shape, cfg)
    else:
        from further import candidates

        patches = candidates(suite, op, ir, base.src.signature, args, shape, cfg)
    graphs, meta, failed, digests = {}, {}, {}, {}
    objects = {"base": base}
    for key, code in dict(replay=ir, **patches).items():
        digests[key] = sha(code.encode())
        objects[key] = compile_ir(tmp, key, code, cfg)
    n = sel["launches"]
    if suite in ("control", "drain", "tail", "norm"):
        from source_control import source_control

        source = source_control(base, args, cfg, op)
        (folder / "constexpr.ttgir").write_text(source.asm["ttgir"])
        objects["constexpr"] = source
        digests["constexpr"] = sha(source.asm["ttgir"].encode())
    for key, obj in objects.items():
        launch = args if key in ("base", "constexpr") else raw
        try:
            for _ in range(5):
                case.validate(obj, grid, launch, ref)
            meta[key] = metadata(obj, tmp)
            graphs[key] = capture(obj, grid, launch, n)
            assert all(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in zip(case.outputs, ref, strict=True)
            )
        except (AssertionError, triton.runtime.errors.OutOfResources) as e:
            if key in ("base", "replay"):
                raise
            graphs.pop(key, None)
            failed[key] = "validation " + str(e)
    assert meta["base"] == meta["replay"] == sel["metadata"]
    result = measure(graphs, seed, n, 15, 13)
    result.update(
        op=op,
        shape=shape,
        config=cfg,
        grid=grid,
        errors=err,
        failures=failed,
        metadata=meta,
        ir_sha256=digests,
        device=device(),
    )
    save(folder, f"{suite}_{seed}.json", result)
    print(
        op,
        folder.name,
        seed,
        {
            k: round(result["med"]["base"] / v, 3)
            for k, v in result["med"].items()
            if k != "base"
        },
        failed,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("ops", nargs="*")
    p.add_argument("--suite", default="run")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args()
    start()
    with tempfile.TemporaryDirectory() as tmp:
        for op, shape, folder in jobs(a.ops or PLAN):
            if a.replace or not (folder / f"{a.suite}_{a.seed}.json").exists():
                run(op, shape, folder, Path(tmp), a.seed, a.suite)
