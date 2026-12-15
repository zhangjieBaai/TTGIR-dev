"""Post-layout specialization for rank in a consecutive group of 32 expert IDs."""

import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import triton
from triton.compiler import ASTSource

from rank_kernel import asm_rank, asm_vote, bits, rank, serial
from vote import ballot

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "e1_rope"))
from build import runner  # noqa: E402
from experiment import capture, sample, snapshot, timed  # noqa: E402


def source(fn, b, w):
    ast = ASTSource(
        fn,
        signature=dict(x="*i32", y="*i32", B="constexpr"),
        constexprs={"B": b},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(2)},
    )
    return triton.compile(ast, options=dict(num_warps=w))


def patch(text, b):
    # Narrow recognizer deliberately tied to the rank template. Every full
    # output row must be exactly one warp, with lane i holding column i.
    expected = (
        "#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], "
        f"warpsPerCTA = [{b}, 1], order = [1, 0]}}>"
    )
    assert expected in text
    assert f'"ttg.num-warps" = {b} : i32' in text
    assert (
        text.count("tt.load ")
        == text.count("tt.store ")
        == text.count('"tt.reduce"')
        == 1
    )
    assert "arith.cmpi eq" in text and "arith.cmpi sgt" in text and "axis = 2" in text
    assert "scf." not in text
    lines = text.splitlines()
    pos = next(i for i, l in enumerate(lines) if "tt.load " in l)
    end = next(i for i, l in enumerate(lines) if "tt.splat %y " in l)
    value = lines[pos].split()[0]
    output = lines[end - 1].split()[0]
    ty = f"tensor<{b}x32xi32, #blocked>"
    assert "ttg.convert_layout %count" in lines[end - 1] and ty in lines[end - 1]
    assert "tt.store " in text and f", {output} :" in text
    # This is mixed TTGIR + NVVM MLIR, without PTX injection.
    lines[pos + 1 : end] = [
        f"""    {output} = "tt.map_elementwise"({value}) <{{pack = 1 : i32}}> ({{
    ^bb0(%id: i32):
      %all = arith.constant -1 : i32
      %peers = nvvm.match.sync any %all, %id : i32 -> i32
      %low = nvvm.read.ptx.sreg.lanemask.lt : i32
      %m = arith.andi %peers, %low : i32
      %cnt = math.ctpop %m : i32
      tt.map_elementwise.return %cnt : i32
    }}) : ({ty}) -> {ty}"""
    ]
    return "\n".join(lines) + "\n"


def build():
    ks = {}
    for b in (1, 2, 4, 8, 16, 32):
        for w in (1, 2, 4, 8):
            if b < w or b > w * 8:
                continue
            for fn in (rank, bits, serial):
                if fn == rank and b > w * 2:
                    continue
                name = f"{fn.__name__}_{b}_{w}"
                k = source(fn, b, w)
                ks[name] = (b, k)
                if fn == rank and w == b and b >= 2:
                    ir = k.asm["ttgir"]
                    for mode, t in [
                        ("replay", ir),
                        ("match", patch(ir, b)),
                        ("vote", ballot(patch(ir, b))),
                    ]:
                        p = ROOT / f"{mode}_{b}_{w}.ttgir"
                        p.write_text(t)
                        ks[p.stem] = (b, triton.compile(str(p)))
                    asm = source(asm_rank, b, w)
                    assert (
                        "sizePerThread = [1], threadsPerWarp = [32]" in asm.asm["ttgir"]
                    )
                    ks[f"inline_{b}_{w}"] = (b, asm)
                    ks[f"asmvote_{b}_{w}"] = (b, source(asm_vote, b, w))
    return ks


def describe(ks, names):
    out = {}
    for name in names:
        b, k = ks[name]
        for ext in ("ttgir", "ptx"):
            (ROOT / f"{name}.{ext}").write_text(k.asm[ext])
        path = ROOT / f"{name}.cubin"
        path.write_bytes(k.asm["cubin"])
        sass = subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)
        path.with_suffix(".sass").write_text(sass)
        words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", sass)
        assert words
        out[name] = dict(
            shared=k.metadata.shared,
            regs=k.n_regs,
            spill=k.n_spills,
            votes=k.asm["ptx"].count("vote.sync.ballot"),
            match=k.asm["ptx"].count("match.any.sync"),
            code=hashlib.sha256("".join(words).encode()).hexdigest(),
        )
    return out


def validate(ks, n, seed):
    # CPU comparison in chunks. Use row signatures and difficult duplicate patterns.
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 256, (n, 32), dtype=torch.int32, generator=g)
    x[::7] %= 8
    x[0] = 255
    x[1] = torch.arange(32)
    x[2] = torch.arange(32) % 2
    x[3] = 0
    ref = torch.cat(
        [
            torch.tril(t[:, :, None] == t[:, None, :], diagonal=-1).sum(
                2, dtype=torch.int32
            )
            for t in x.split(4096)
        ]
    )
    x = x.cuda()
    buf = torch.full((n + 2, 32), -300, dtype=torch.int32, device="cuda")
    y = buf[1:-1]
    for name, (b, k) in ks.items():
        assert n % b == 0
        y.fill_(-99)
        runner(k, n // b)(x, y)
        torch.testing.assert_close(y.cpu(), ref, atol=0, rtol=0, msg=lambda m: name + m)
        assert (buf[[0, -1]] == -300).all()
    return x, y, buf


def run(seed):
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    d = dict(seed=seed, device=snapshot(), points={}, version=triton.__version__)
    rng = random.Random(seed)
    ks = build()
    print("built", len(ks))
    select = seed == 100
    if not select:
        frozen = json.loads((ROOT / "run_100.json").read_text())
        wanted = set().union(*(p["selected"] for p in frozen["points"].values()))
        ks = {name: v for name, v in ks.items() if name in wanted}
    for n in [8192, 65536, 524288]:
        x, y, guard = validate(ks, n, seed + n)
        graphs = {
            name: capture(runner(k, n // b), (x, y)) for name, (b, k) in ks.items()
        }
        print("verified", n)
        for g in graphs.values():
            timed(g, 4)
        if select:
            data = sample(graphs, list(graphs), 5, 2, rng)

            def best(prefix):
                return min(
                    [k for k in ks if k.split("_")[0] in prefix],
                    key=lambda k: np.median([r[k] for r in data["us"]]),
                )

            sources = [best([p]) for p in ["rank", "bits", "serial"]]
            best_tl = best(["rank", "bits", "serial"])
            best_ir = best(["vote"])
            suffix = best_ir[4:]
            chosen = list(
                dict.fromkeys(
                    [
                        *sources,
                        best_ir,
                        "rank" + suffix,
                        "replay" + suffix,
                        "inline" + suffix,
                        "match" + suffix,
                        "asmvote" + suffix,
                    ]
                )
            )
        else:
            point = frozen["points"][str(n)]
            chosen = point["selected"]
            best_tl = point["best_tl"]
            best_ir = point["best_ir"]
            data = sample(graphs, chosen, 15, 12, rng)
        d["points"][n] = dict(
            raw=data, selected=chosen, best_tl=best_tl, best_ir=best_ir, checked=len(ks)
        )
        print(
            n,
            {k: round(float(np.median([r[k] for r in data["us"]])), 3) for k in chosen},
        )
    if select:
        names = set().union(*(p["selected"] for p in d["points"].values()))
        meta = describe(ks, sorted(names))
        (ROOT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    d["device_end"] = snapshot()
    (ROOT / f"run_{seed}.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
