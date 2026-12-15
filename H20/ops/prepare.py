"""Extract pinned JIT functions. Keep downloaded sources local and unmodified."""

import ast
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
OUT = ROOT / "generated"
SELECT = {
    "ln": ("LayerNorm", []),
    "ln1": ("LayerNorm one-pass", []),
    "qk": ("QK RMSNorm + RoPE + Gate", []),
    "merge": ("Decode attention merge", []),
    "bmm": ("SSD chunk BMM", []),
    "passing": ("SSD state passing", []),
    "wy": ("KDA WY forward", []),
    "delta": ("Gated Delta Rule state", []),
    "state": ("Mamba-2 chunk state", []),
    "scan": ("Mamba-2 chunk scan", []),
    "rope": ("RoPE", []),
    "rms": ("RMSNorm", []),
    "swiglu": ("SwiGLU", ["silu"]),
}
HEAD = """import triton
import triton.language as tl
"""
EXTRA = {
    "delta": """
@triton.jit
def exp2(x): return tl.math.exp2(x.to(tl.float32))
""",
    "rms": """
from triton.language.math import rsqrt
_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)
""",
}


EXTRA["wy"] = EXTRA["delta"]
EXTRA["qk"] = "from triton.language.extra.cuda import libdevice\n"


def fetch(row):
    path = CACHE / row["source_sha256"]
    if not path.exists():
        url = (
            "https://raw.githubusercontent.com/"
            + row["repo"]
            + "/"
            + row["commit"]
            + "/"
            + row["file"]
        )
        raw = subprocess.check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                url,
            ]
        )
        assert hashlib.sha256(raw).hexdigest() == path.name
        path.write_bytes(raw)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == path.name
    return raw.decode()


def extract(text, name):
    tree = ast.parse(text)
    (node,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    decorator = node.decorator_list[-1]
    assert ast.unparse(decorator).startswith("triton.jit")
    return "\n".join(
        text.splitlines()[decorator.lineno - 1 : node.end_lineno]
    ) + "\n", node


def build():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with (ROOT.parents[1] / "public_baselines/baselines.csv").open(
        encoding="utf-8-sig"
    ) as fp:
        rows = {r["operator"]: r for r in csv.DictReader(fp)}
    manifest = {}
    for op, (key, helpers) in SELECT.items():
        row = rows[key]
        text = fetch(row)
        code = HEAD + EXTRA.get(op, "")
        for func in [*helpers, row["kernel"]]:
            body, node = extract(text, func)
            code += "\n" + body
        # Read upstream lists without running third-party package initialization.
        configs = []
        if op in ("scan", "state", "bmm"):
            for call in ast.walk(node.decorator_list[0]):
                if (
                    isinstance(call, ast.Call)
                    and ast.unparse(call.func) == "triton.Config"
                ):
                    kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
                    configs.append(
                        [
                            *ast.literal_eval(call.args[0]).values(),
                            kw["num_warps"],
                            kw["num_stages"],
                        ]
                    )
            assert len(configs) == (11 if op == "scan" else 9)
        (OUT / f"{op}.py").write_text(code)
        manifest[op] = {
            k: row[k]
            for k in ("repo", "commit", "file", "kernel", "source", "source_sha256")
        }
        manifest[op].update(
            jit_sha256=hashlib.sha256(code.encode()).hexdigest(), configs=configs
        )
    (ROOT / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    build()
