import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import torch
import triton

from probe import source, target

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from experiment import capture, sample, snapshot, timed  # noqa: E402


def build():
    ks = {f"stage{s}": source(s) for s in [2, 3, 4, 5]}
    base = ks["stage4"].asm["ttgir"]
    pattern = r"(ttg\.async_wait [^\n]*?\{num = )4( : i32\})"
    for depth in (4, 2, 0):
        text, count = re.subn(pattern, lambda m: m[1] + str(depth) + m[2], base)
        assert count == 1
        path = ROOT / f"wait{depth}.ttgir"
        path.write_text(text)
        ks[f"wait{depth}"] = triton.compile(
            str(path), target=target, options={"num_warps": 2, "num_stages": 4}
        )
    meta = {}
    for name, k in ks.items():
        ptx = k.asm["ptx"]
        (ROOT / f"{name}.ptx").write_text(ptx)
        path = ROOT / f"{name}.cubin"
        path.write_bytes(k.asm["cubin"])
        sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
        (ROOT / f"{name}.sass").write_text(sass)
        words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
        assert words
        k[(16, 16, 1)]
        meta[name] = dict(
            wait=re.findall(r"cp.async.wait_group\s+(\d+);", ptx),
            depbars=re.findall(r"DEPBAR[^;]*;", sass),
            code=hashlib.sha256("".join(words).encode()).hexdigest(),
            shared=k.metadata.shared,
            regs=k.n_regs,
            spills=k.n_spills,
        )
    assert meta["wait4"] == meta["stage4"]
    assert len({meta[f"wait{n}"]["code"] for n in (0, 2, 4)}) == 3
    return ks, meta


def run(seed):
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    record = dict(seed=seed, version=triton.__version__, device=snapshot())
    ks, meta = build()
    record["meta"] = meta
    torch.manual_seed(seed)
    a, b = (torch.randn((1024, 1024)).half() for _ in range(2))
    ref = a.double() @ b.double()
    x, y = a.cuda(), b.cuda()
    c = torch.empty((1024, 1024), device="cuda")
    graphs = {}
    errors = {}
    first = None
    for name, k in ks.items():
        launch = k[(16, 16, 1)]
        c.fill_(float("nan"))
        launch(x, y, c)
        cpu = c.cpu().double()
        torch.testing.assert_close(cpu, ref, rtol=1e-4, atol=1e-3)
        if first is None:
            first = cpu
        assert torch.equal(cpu, first)
        errors[name] = (cpu - ref).abs().max().item()
        graphs[name] = capture(launch, (x, y, c))
    record["max_abs"] = errors
    for graph in graphs.values():
        timed(graph, 100)
    record["raw"] = sample(graphs, list(graphs), 15, 30, random.Random(seed))
    record["device_end"] = snapshot()
    record["alloc_peak_bytes"] = torch.cuda.max_memory_reserved()
    (ROOT / f"run_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record["device"], record["device_end"], errors)
    for k, v in meta.items():
        print(k, v["wait"], v["depbars"], v["shared"], v["regs"])


if __name__ == "__main__":
    run(int(sys.argv[1]))
