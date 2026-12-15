"""Compare the two public LayerNorm kernels in one graph timing experiment."""

import tempfile
from pathlib import Path
from statistics import geometric_mean, median

from bench import capture, device, measure, save, sha, start
from cases import Case
from norm import norms
from reference import errors, oracle
from source_control import source_control
from summarize import ROOT, read, windows
from summarize import save as csv_save
from trial import build, compile_ir


def compare(shape, folder, seed, tmp):
    c = Case("ln", shape, seed)
    _, cfg, obj, g, args, raw, ir = build(c, folder)
    code = norms("ln", ir, obj.src.signature, args, shape)["fixed_fuse"]
    assert (
        sha(code.encode()) == read(folder / "norm_851.json")["ir_sha256"]["fixed_fuse"]
    )
    k = compile_ir(tmp, "fused", code, cfg)
    alt_case = Case("ln1", shape, seed)
    _, cfg1, obj1, g1, a1, _, _ = build(alt_case, ROOT / "ln1" / folder.name)
    # Share the exact input, affine parameters, output, mean and rstd buffers.
    a1 = (*args[:4], *a1[4:14], *args[4:6], *a1[16:])
    assert g == g1
    launch = {
        "ln": (obj, args),
        "ln_fixed": (source_control(obj, args, cfg, "ln"), args),
        "fused": (k, raw),
        "ln1": (obj1, a1),
        "ln1_fixed": (source_control(obj1, a1, cfg1, "ln1"), a1),
    }
    graphs = {}
    expected = oracle(c)
    validation = {}
    ref = c.validate(obj, g, args)
    for name, (jit, x) in launch.items():
        y = c.validate(jit, g, x)
        validation[name] = errors(y, expected)
        assert max(validation[name]) < 0.007
        for _ in range(5):
            c.validate(jit, g, x, ref if name == "fused" else y)
        graphs[name] = capture(jit, g, x, 12)
    data = measure(graphs, seed, 12, 15, 17)
    data.update(validation=validation, device=device(), config=cfg, config1=cfg1)
    save(folder, f"cross{seed}.json", data)
    print(
        folder.name,
        seed,
        round(data["med"]["ln1_fixed"] / data["med"]["fused"], 3),
        flush=True,
    )


def run(offline):
    rows = []
    plan = read(ROOT / "extension.json")
    assert plan["ln"] == plan["ln1"]
    if not offline:
        start()
    with tempfile.TemporaryDirectory() as tmp:
        for shape in plan["ln"]:
            folder = ROOT / "ln" / "x".join(map(str, shape))
            repeats = []
            for seed in (901, 902):
                path = folder / f"cross{seed}.json"
                if not offline and not path.exists():
                    compare(shape, folder, seed, Path(tmp))
                data = read(path)
                w = windows(data, 15)
                assert (
                    data["seed"] == seed
                    and max(max(x) for x in data["validation"].values()) < 0.007
                )
                row = {f"{name}_us": t for name, t in data["med"].items()}
                row.update(
                    {
                        "vs_" + name: median(x[name] / x["fused"] for x in w)
                        for name in data["med"]
                        if name != "fused"
                    }
                )
                repeats.append(row)
            rows.append(
                {
                    "shape": folder.name,
                    **{k: median(r[k] for r in repeats) for k in repeats[0]},
                }
            )
    csv_save("cross_norm", rows)
    for key in rows[0]:
        if key.startswith("vs_"):
            print(key, geometric_mean(r[key] for r in rows))


if __name__ == "__main__":
    import sys

    run("--report" in sys.argv)
