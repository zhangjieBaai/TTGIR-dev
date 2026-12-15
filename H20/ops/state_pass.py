"""Export or apply the measured, guarded Mamba-2 chunk-state transformation."""

import argparse
import hashlib
import re
import tempfile
from pathlib import Path

import torch

from cases import PLAN, ROOT, Case
from drain import partial_reductions
from summarize import read

EXTRA = read(ROOT / "extension.json")["state"]
SHAPES = PLAN["state"] + EXTRA


def folder_for(shape):
    return ROOT / "state" / "x".join(map(str, shape))


def signature(ir, names):
    header = next(x for x in ir.splitlines() if "tt.func public @" in x)
    types = dict(re.findall(r"%(\w+): ([^ ,]+)", header))
    return {k: types.get(k, "constexpr") for k in names}


def normalized(ir):
    # A checkout path is not part of the kernel semantics.
    return re.sub(r'loc\("[^"]*/generated/state.py"', 'loc("generated/state.py"', ir)


def match(args, expected):
    if len(args) != len(expected):
        return False
    buffers = set()
    devices = set()
    for value, want in zip(args, expected, strict=True):
        if isinstance(want, torch.Tensor):
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != want.dtype
                or value.shape != want.shape
                or value.stride() != want.stride()
            ):
                return False
            devices.add(value.device)
            if value.device.type != "meta":
                if not value.is_cuda or value.data_ptr() % 16:
                    return False
                storage = value.untyped_storage().data_ptr()
                if storage in buffers:
                    return False
                buffers.add(storage)
        elif type(value) is not type(want) or value != want:
            return False
    return len(devices) == 1


def rewrite(ir, shape, config, grid, args):
    """Return the original TTGIR unchanged unless all specialization guards hold.

    Supply the full argument tuple, including constexpr arguments. Recheck
    these guards when inputs change, even if a compiled artifact is cached.
    """
    shape = list(shape)
    if shape not in SHAPES:
        return ir
    folder = folder_for(shape)
    sel = read(folder / "selection.json")
    if list(config) != sel["config"] or list(grid) != sel["grid"]:
        return ir
    parent = (folder / "parent.ttgir").read_text()
    if normalized(ir) != normalized(parent):
        return ir
    # Creating a meta case must not perturb the application's RNG.
    case = Case("state", shape, None, device="meta")
    _, expected = case.build(*config[:-2])
    if not match(args, expected):
        return ir
    sig = signature(parent, case.jit.arg_names)
    code = partial_reductions("state", parent, sig, args, shape, config)[
        "fixed_interior"
    ]
    record, key = (
        ("tail_851.json", "fixed_interior")
        if shape in EXTRA
        else ("drain_821.json", "combined")
    )
    expected_hash = read(folder / record)["ir_sha256"][key]
    if hashlib.sha256(code.encode()).hexdigest() != expected_hash:
        return ir
    return code


def test(shape, cuda):
    folder = folder_for(shape)
    sel = read(folder / "selection.json")
    config = sel["config"]
    case = Case("state", shape, 891, "cuda" if cuda else "meta")
    grid, args = case.build(*config[:-2])
    ir = (folder / "parent.ttgir").read_text()
    optimized = rewrite(ir, shape, config, grid, args)
    assert optimized != ir
    assert rewrite(ir, shape[:-1] + [shape[-1] - 1], config, grid, args) == ir
    assert rewrite(ir, shape, config, [0, 1, 1], args) == ir
    assert rewrite(ir, shape, config[:-1] + [0], grid, args) == ir
    assert rewrite(ir + "\n", shape, config, grid, args) == ir + "\n"
    assert (
        rewrite(ir, shape, config, grid, (*args[:10], shape[1] - 1, *args[11:])) == ir
    )
    assert rewrite(ir, shape, config, grid, (args[0].transpose(0, 1), *args[1:])) == ir
    if cuda:
        from trial import compile_ir

        base, g, a = case.compile(config)
        assert normalized(base.asm["ttgir"]) == normalized(ir)
        target = case.validate(base, g, a)
        raw = tuple(
            x
            for x, t in zip(a, base.src.signature.values(), strict=True)
            if t != "constexpr"
        )
        with tempfile.TemporaryDirectory() as tmp:
            compiled = compile_ir(Path(tmp), "state", optimized, config)
            for _ in range(5):
                case.validate(compiled, g, raw, target)
    return optimized


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--export", action="store_true")
    opts = parser.parse_args()
    if opts.cuda:
        from bench import start

        start()
    for shape in SHAPES:
        result = test(shape, opts.cuda)
        if opts.export:
            path = ROOT / "work" / (folder_for(shape).name + ".ttgir")
            path.parent.mkdir(exist_ok=True)
            path.write_text(result)
    print(
        len(SHAPES),
        "verified patches,",
        6 * len(SHAPES),
        "fallback tests, CUDA:",
        opts.cuda,
    )
