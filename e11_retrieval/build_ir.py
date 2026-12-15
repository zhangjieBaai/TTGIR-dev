from pathlib import Path

import triton

from patch import materialize, vector_read
from score import scan, source, target, workspace

ROOT = Path(__file__).resolve().parent
N = 65536


def build(wanted=None):
    kernels = {}
    for b, w in [
        (128, 4),
        (256, 4),
        (256, 8),
        (512, 4),
        (512, 8),
        (512, 16),
        (1024, 4),
        (1024, 8),
        (1024, 16),
        (2048, 8),
        (2048, 16),
        (1024, 32),
        (2048, 32),
        (4096, 16),
        (4096, 32),
    ]:
        for st in (1, 3):
            tag = f"{b}_{w}_{st}"
            if wanted and tag not in {s.split("_", 1)[1] for s in wanted}:
                continue
            opts = dict(num_warps=w, num_stages=st)
            sk = source(scan, N, b, w, st)
            kernels[f"scan_{tag}"] = (b, sk)
            if not wanted:
                continue
            kernels[f"workspace_{tag}"] = (b, source(workspace, N, b, w, st))
            ir = sk.asm["ttgir"]
            if ir != (ROOT / "parent.ttgir").read_text():
                raise ValueError(
                    "Selected TTGIR changed. Rerun source selection in this environment."
                )
            cached = materialize(ir, N, b)
            variants = [("replay", ir), ("private", cached)]
            if "vec_" + tag in wanted:
                variants.append(("vec", vector_read(cached, b, w)))
            for label, text in variants:
                path = ROOT / f"{label}_{tag}.ttgir"
                path.write_text(text)
                kernel = triton.compile(str(path), options=opts, target=target)
                assert kernel.metadata.global_scratch_size == (
                    4 * N if label != "replay" else 0
                )
                kernels[path.stem] = (b, kernel)
    if wanted:
        return {name: kernels[name] for name in wanted}
    return kernels


if __name__ == "__main__":
    print(len(build()))
