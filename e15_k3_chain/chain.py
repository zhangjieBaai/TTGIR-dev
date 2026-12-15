"""Test the second product in transposed form on the fastest fused E13 parent."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "e13_k3_tza"


def chain(ir, register):
    # This fixed parent already computes A @ ZB.T = TZA.T before BF16 conversion.
    assert "ttng.warp_group_dot %mat_23, %mid_26, %cst_1" in ir
    assert "ttng.warp_group_dot %d, %mid_30, %cst_1" in ir
    assert ir.count("ttng.warp_group_dot ") == 2 and ir.count("tt.store ") == 1
    start = ir.index("    %mid_28 = tt.trans %mid_27 ")
    end = ir.index("    %0 = tt.splat %dak")
    ty = "!ttg.memdesc<64x64xbf16, #shared, #smem>"
    dot = "tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>"
    dst = "tensor<64x64xf32, #mma>"
    bf = "tensor<64x64xbf16, #mma>"
    # Do not change the rounding point. Swap the order of multiplicands,
    # accumulate over the same K and transpose back before the final store.
    ops = [f"    %tzaT = arith.truncf %mid_27 : {dst} to {bf}"]
    if register:
        ops += [
            f"    %left = ttg.convert_layout %tzaT : {bf} -> {dot}",
            f"    tle.wgmma_shared_operand_fence %mat_23 {{bCluster = false}} : {ty}",
        ]
    else:
        ops += [
            f"    %left = ttg.local_alloc %tzaT : ({bf}) -> {ty}",
            f"    tle.wgmma_shared_operand_fence %left, %mat_23 {{bCluster = false}} : {ty}, {ty}",
        ]
    ops += [
        f"    %dakT = ttng.warp_group_dot %left, %mat_23, %cst_1 : {dot if register else ty} * {ty} -> {dst}",
        f"    %d_31 = tt.trans %dakT {{order = array<i32: 1, 0>}} : {dst} -> tensor<64x64xf32, #linear>",
    ]
    out = ir[:start] + "\n".join(ops) + "\n" + ir[end:]
    out = out.replace(
        "%d_31 : tensor<64x64xf32, #mma>", "%d_31 : tensor<64x64xf32, #linear>"
    )
    return re.sub("    %d = ttg.memdesc_trans %mat_23 [^\\n]+\\n", "", out)


def variants(ir):
    return dict(replay=ir, shared=chain(ir, False), reg=chain(ir, True))


if __name__ == "__main__":
    import triton
    from triton.backends.compiler import GPUTarget

    for name, ir in variants((SRC / "fused.ttgir").read_text()).items():
        path = ROOT / (name + ".ttgir")
        path.write_text(ir)
        k = triton.compile(
            str(path),
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": 8, "num_stages": 3},
        )
        print(
            name, k.metadata.shared, k.asm["ptx"].count("wgmma.mma_async"), flush=True
        )
