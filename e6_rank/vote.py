def ballot(ir):
    lines = [
        "      %z = arith.constant 0 : i32",
        "      %prefix0 = nvvm.read.ptx.sreg.lanemask.lt : i32",
    ]
    for k in range(8):
        lines.extend(
            [
                f"      %bit{k} = arith.constant {1 << k} : i32",
                f"      %v{k} = arith.andi %id, %bit{k} : i32",
                f"      %p{k} = arith.cmpi ne, %v{k}, %z : i32",
                f"      %yes{k} = nvvm.vote.sync ballot %all, %p{k} -> i32",
                f"      %no{k} = arith.xori %yes{k}, %all : i32",
                f"      %equal{k} = arith.select %p{k}, %yes{k}, %no{k} : i32",
                f"      %prefix{k+1} = arith.andi %prefix{k}, %equal{k} : i32",
            ]
        )
    return (
        ir[: ir.index("      %peers =")]
        + "\n".join(lines)
        + "\n"
        + ir[ir.index("      %cnt =") :].replace(
            "math.ctpop %m ", "math.ctpop %prefix8 "
        )
    )
