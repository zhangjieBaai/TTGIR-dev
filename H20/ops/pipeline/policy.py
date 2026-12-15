"""Apply only the per-shape schedule selected on the two screening seeds."""

import hashlib
from pathlib import Path

from summarize import read

from . import locality, reorder, retime, staging

ROOT = Path(__file__).resolve().parent
SEEDS = {
    "screen": (911, 912),
    "stage": (913, 914),
    "order": (915, 916),
    "shift": (917, 918),
    "confirm": (921, 922),
}


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def variants(phase, old, shape):
    if phase == "screen":
        return reorder.choices(old)
    if phase == "stage":
        return staging.variants(old)
    if phase == "order":
        return locality.variants(old, shape)
    if phase == "shift":
        return retime.variants(old)
    if phase == "confirm":
        return {
            "selected": pick(old, shape),
            "uniform": retime.shift(old, "after_load"),
        }
    raise ValueError(phase)


def pick(old, shape):
    rule = read(ROOT / "selection.json").get("x".join(map(str, shape)))
    if not rule or rule["old"] != sha(old) or rule["variant"] == "old":
        return old
    assert rule["phase"] in ("screen", "stage", "order", "shift")
    code = variants(rule["phase"], old, shape)[rule["variant"]]
    return code if sha(code) == rule["selected"] else old


def rewrite(ir, shape, config, grid, args, *, uniform=False):
    """Same shape/stride/alias/IR guards as the previous state_pass entry point."""
    from state_pass import rewrite as baseline

    old = baseline(ir, shape, config, grid, args)
    if old == ir:
        return ir
    return retime.shift(old, "after_load") if uniform else pick(old, shape)
