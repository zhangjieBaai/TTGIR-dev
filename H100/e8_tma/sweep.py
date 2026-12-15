"""Follow-up experiment. Optimize the same single-descriptor kernels across block sizes."""

import json
import os
import sys

import numpy as np
import torch

from probe import ROOT, alternative, compile_file, direct, source, together
from run import description, launch, sample, snapshot


def group(ir, m):
    lines = ir.splitlines()
    copies = [
        i
        for i, line in enumerate(lines)
        if "ttng.async_tma_copy_global_to_local" in line
    ]
    i, j = copies
    assert i + 9 == j
    assert "%x, %x_3, %true" in lines[i] and "%y_5, %y_6, %true" in lines[j]
    assert (
        "%y = arith.addi %row_0, %N" in lines[i + 4]
        and "%y_5 = ttg.local_alloc" in lines[i + 5]
    )
    for k in copies:
        assert f"{m}x64xf16" in lines[k] and f", {m*128}, %true" in lines[k - 1]
        assert (
            "ttng.wait_barrier" in lines[k + 1] and "ttng.inval_barrier" in lines[k + 2]
        )
        assert "ttg.local_load" in lines[k + 3]
    lines[i - 1] = lines[i - 1].replace(f", {m*128},", f", {m*256},")
    lines[slice(i, j + 4)] = [
        lines[i + 4],
        lines[i + 5],
        lines[i],
        lines[j].replace("%y_6", "%x_3"),
        *lines[slice(i + 1, i + 4)],
        lines[j + 3],
    ]
    return "\n".join(lines) + "\n"


def kernels():
    ks = {}
    for m, w in ((16, 2), (32, 2), (32, 4), (64, 4), (64, 8), (128, 4)):
        tag = f"_m{m}_w{w}"
        k = source(2, m, w)
        ks["serial" + tag] = k
        ks["merged" + tag] = compile_file("merged" + tag, group(k.asm["ttgir"], m))
        ks["direct" + tag] = alternative(direct, m, w)
        if w == 4:
            ks["gluon" + tag] = alternative(together, m, w)
    return ks


def measure(graphs, rng, n):
    if seed == 827:
        data = sample(graphs, list(graphs), 7, 3, rng)

        def best(prefix):
            return min(
                [k for k in graphs if k.startswith(prefix)],
                key=lambda k: np.median([r[k] for r in data["us"]]),
            )

        return dict(
            selection={
                key: best(key) for key in ("serial", "merged", "direct", "gluon")
            },
            timing=data,
        )
    selected = frozen["points"][str(n)]["selection"]
    order = list(selected.values())
    graphs["aa"] = graphs[selected["serial"]]
    order += ["aa", selected["merged"].replace("merged", "serial")]
    return dict(
        selection=selected,
        timing=sample(graphs, list(dict.fromkeys(order)), 15, 10, rng),
    )


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    torch.set_num_threads(3)
    torch.cuda.set_stream(torch.cuda.Stream())
    seed = int(sys.argv[1])
    result = dict(seed=seed, device=snapshot(), points={})
    ks = kernels()
    meta = {name: description(name, k) for name, k in ks.items()}
    result["meta"] = meta
    if seed != 827:
        frozen = json.loads((ROOT / "sweep_827.json").read_text())
        assert frozen["meta"] == meta
    for n in (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144):
        point = launch(ks, n, seed + n, collector=measure)
        result["points"][n] = point
        med = {
            k: round(float(np.median([r[k] for r in point["timing"]["us"]])), 4)
            for k in point["selection"].values()
        }
        print(n, med, flush=True)
    result["peak_reserved"] = torch.cuda.max_memory_reserved()
    result["end"] = snapshot()
    (ROOT / f"sweep_{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
