"""Warm non-graph launches with a fresh caching-allocator request on each call."""

import json
import random
import sys
from time import perf_counter_ns

import numpy as np
import torch
import triton

from build_ir import ROOT, N, build
from run import ROWS, inputs, snapshot


def run(seed):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    stream = torch.cuda.current_stream()
    frozen = json.loads((ROOT / "run_101.json").read_text())
    names = frozen["chosen"][:3]
    assert names[0] == min(frozen["med"], key=frozen["med"].get)
    programs = build(names)
    before = snapshot()
    calls = 0

    def allocator(size, alignment, stream_id):
        nonlocal calls
        assert (
            size == ROWS * N * 4
            and alignment == 128
            and stream_id == stream.cuda_stream
        )
        calls += 1
        tmp = torch.empty(size, dtype=torch.uint8, device="cuda")
        assert tmp.data_ptr() % alignment == 0
        return tmp

    triton.set_allocator(allocator)
    x, q, ref, _ = inputs(seed)
    out = torch.empty(ROWS, dtype=torch.int32, device="cuda")
    launches = {}
    for name, (b, program) in programs.items():
        fn = program[(ROWS, 1, 1)]
        args = (x, q, out) + ((N, b) if name == names[0] else ())
        out.fill_(-1)
        for _ in range(8):
            fn(*args)
        assert torch.equal(out.cpu(), ref)
        launches[name] = (fn, args)
    # Check FP16 values with arbitrary mantissas against the parent, too.
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x.normal_(generator=rng)
    q.normal_(generator=rng)
    outputs = []
    for fn, args in launches.values():
        out.fill_(-1)
        fn(*args)
        outputs.append(out.cpu())
    assert all(torch.equal(t, outputs[0]) for t in outputs)
    repeats = 96
    rows = []
    order = names.copy()
    chooser = random.Random(seed)
    stream.synchronize()
    for _ in range(15):
        chooser.shuffle(order)
        row = {}
        for name in order:
            fn, args = launches[name]
            start = perf_counter_ns()
            for _ in range(repeats):
                fn(*args)
            stream.synchronize()
            row[name] = (perf_counter_ns() - start) * 1e-3 / repeats
        rows.append(row)
    assert calls == 8 + 1 + 15 * repeats
    d = dict(
        seed=seed,
        chosen=names,
        version=triton.__version__,
        device=before,
        device_end=snapshot(),
        allocator_calls=calls,
        normal_outputs_match=True,
        raw=dict(us=rows, repeats=repeats),
    )
    (ROOT / f"eager_{seed}.json").write_text(json.dumps(d, indent=2) + "\n")
    print(
        seed,
        calls,
        {key: np.median([r[key] for r in rows]) for key in names},
        flush=True,
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
