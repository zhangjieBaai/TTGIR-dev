import json

import triton

from k3 import ROOT, TARGET, source
from patch import fold

# Keep the exact 4 x 16-row algorithm. Only change launch / compiler options.
PARENTS = [
    (w, u, s, False, 128)
    for w in (1, 2, 4, 8, 16, 32)
    for u, s in [(1, 1), (1, 3), (2, 2), (4, 1)]
]
CONTROLS = [
    (w, u, 1, True, d) for d in (32, 64, 128) for w in (1, 2, 4, 8) for u in (1, 4)
]


def compile_file(path, config):
    return triton.compile(
        str(path),
        target=TARGET,
        options={"num_warps": config[0], "num_stages": config[2]},
    )


if __name__ == "__main__":
    meta = []
    for cfg in PARENTS + CONTROLS:
        k = source(*cfg)
        m = {
            "cfg": cfg,
            "shared": k.metadata.shared,
            "gathers": k.asm["ttgir"].count("tt.gather"),
        }
        if not cfg[3]:
            path = ROOT / "check.ttgir"
            path.write_text(fold(k.asm["ttgir"]))
            ck = compile_file(path, cfg)
            m["narrow_shared"] = ck.metadata.shared
        print(m, flush=True)
        meta.append(m)
    path.unlink()
    (ROOT / "preflight.json").write_text(json.dumps(meta, indent=2))
