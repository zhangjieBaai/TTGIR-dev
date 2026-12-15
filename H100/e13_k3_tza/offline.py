"""Compile-only preflight. No GPU launch, no timing or selection."""

import itertools
import tempfile
from pathlib import Path

import triton

from patch import variants
from tza import TARGET, compile_kernel

if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
        for w, p, t in itertools.product((2, 4, 8), (1, 2), (0, 1)):
            k = compile_kernel(w, p, t, False)
            compile_kernel(w, p, t, True)
            print(w, p, t, flush=True)
            for name, text in variants(k.asm["ttgir"], p).items():
                path = Path(d) / f"{name}.ttgir"
                path.write_text(text)
                variant = triton.compile(
                    str(path), target=TARGET, options=dict(num_warps=w, num_stages=3)
                )
                print(
                    name, variant.metadata.shared, variant.asm["ptx"].count("st.global")
                )
