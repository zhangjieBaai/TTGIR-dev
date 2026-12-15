"""Small, independent CPU oracle for the FLA chunk KDA fused H/O stage."""

import torch

BT = 64


def inputs(batch, length, heads, k, v, seed, structured=False):
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, length, heads)

    def draw(width, power):
        if structured:
            z = torch.randint(-2, 3, (*shape, width), generator=gen).float()
            return (z / (2**power)).bfloat16()
        return (torch.randn((*shape, width), generator=gen) / (2**power)).bfloat16()

    q, kg, w, u, a = draw(k, 2), draw(k, 3), draw(k, 4), draw(v, 2), draw(BT, 3)
    # A comes from KDA's intra-chunk kernel. The upper triangle is masked
    # inside h_o, so leave random values there as a check.
    gate = -torch.rand((*shape, k), generator=gen)
    if structured:
        gate.fill_(-1)
        # A known sparse recurrence: first chunk writes H, second reads it.
        w.zero_()
        a.zero_()
        kg.zero_()
        kg[:, ::BT, :, 0] = 1
        q[:, :, :, 0] = 1
    return q, kg, w, u, a, gate


def cpu(xs):
    q, kg, w, u, a, gate = (z.transpose(1, 2).float() for z in xs)
    b, h, t, k = q.shape
    v = u.size(-1)
    out = torch.empty_like(u, dtype=torch.bfloat16)
    state = torch.zeros((b, h, k, v))
    for i in range(0, t, BT):
        s = slice(i, min(i + BT, t))
        vv = u[:, :, s].clone()
        oo = torch.zeros_like(vv)
        for j in range(0, k, 64):
            r = slice(j, j + 64)
            st = state[:, :, r].bfloat16().float()
            vv -= w[:, :, s, r] @ st
            oo += q[:, :, s, r] @ st
        vv = vv.bfloat16().float()
        out[:, :, s] = oo * k**-0.5 + a[:, :, s, : vv.size(2)].tril() @ vv
        state = (
            state * gate[:, :, s.stop - 1].exp2().unsqueeze(-1)
            + kg[:, :, s].transpose(-1, -2) @ vv
        )
    return out.transpose(1, 2).contiguous(), state


def errors(y, target):
    assert y.shape == target.shape and y.dtype == target.dtype
    delta = (y.cpu().float() - target.float()).abs()
    return dict(
        peak=delta.max().item(),
        relative_l2=(delta.norm() / target.float().norm().clamp_min(1e-12)).item(),
    )
