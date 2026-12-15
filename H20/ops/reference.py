"""Independent PyTorch forward equations. No original or patched JIT calls."""

import torch


def oracle(case):
    from cases import configs

    op, shape = case.op, case.shape
    _, a = case.build(*configs(op, shape)[0][:-2])
    if op in ("qk", "bmm", "wy", "passing", "merge"):
        from extra import more_reference

        return more_reference(op, shape, a)
    if op == "swiglu":
        return [torch.nn.functional.silu(a[0].float()).bfloat16() * a[1]]
    if op in ("ln", "ln1"):
        x = a[0].float()
        mean = x.mean(-1)
        diff = x - mean[:, None]
        inv = torch.rsqrt(diff.square().mean(-1) + 1.0e-5)
        return [
            (diff * inv[:, None] * a[2].float() + a[3].float()).bfloat16(),
            mean,
            inv,
        ]
    if op == "rms":
        x = a[2].float()
        inv = torch.rsqrt(x.square().mean(-1) + 1e-5)
        return [(x * inv[:, None]).bfloat16() * a[4], inv]
    if op == "rope":
        x = a[1].float()
        cos, sin = a[2].float()[None, :, None, :], a[3].float()[None, :, None, :]
        even, odd = x[..., ::2], x[..., 1::2]
        return [
            torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
            .flatten(-2)
            .bfloat16()
        ]
    if op == "delta":
        b, t, h, k, v = shape
        keys, values, w, _, g = a[:5]
        state = torch.zeros((b, h, k, v), device=keys.device)
        new, states = [], []
        for i in range(0, t, 64):
            j = min(i + 64, t)
            states.append(state.bfloat16())
            proj = w[:, i:j].transpose(1, 2).float() @ state.bfloat16().float()
            residual = values[:, i:j].transpose(1, 2).float() - proj
            new.append(residual.transpose(1, 2).bfloat16())
            last = g[:, j - 1]
            decayed = (
                residual
                * torch.exp2(last[:, :, None] - g[:, i:j].transpose(1, 2))[..., None]
            )
            state = (
                state * torch.exp2(last)[:, :, None, None]
                + keys[:, i:j].permute(0, 2, 3, 1).float() @ decayed.bfloat16().float()
            )
        return [torch.cat(new, 1), torch.stack(states, 1)]
    b, t, h, groups, d, _n, c = shape
    assert t % c == 0

    def chunk(x):
        return x.reshape(b, t // c, c, x.size(2), -1).transpose(2, 3).float()

    if op == "state":
        x, B, _, dt, da = a[:5]
        factor = ((da[..., -1:] - da).clamp_max(0).exp() * dt).transpose(1, 2)
        scaled = chunk(B).repeat_interleave(h // groups, dim=2) * factor[..., None]
        return [chunk(x).transpose(-1, -2) @ scaled.bfloat16().float()]
    assert op == "scan"
    cb, x, _, _, _, dt, da, _, C, prev, D = a[:11]
    # Work one mini-batch at a time to bound the C x C intermediate.
    out = []
    for i in range(b):
        g = da[i].transpose(0, 1)
        mask = (g[..., None] - g[..., None, :]).clamp_max(0).exp().tril()
        weighted = (
            cb[i].float().repeat_interleave(h // groups, dim=1)
            * mask
            * dt[i].transpose(0, 1)[..., None, :]
        )
        cur = chunk(x)[i]
        acc = (
            chunk(C)[i].repeat_interleave(h // groups, dim=1)
            @ prev[i].transpose(-1, -2).float()
        )
        y = (
            acc * g.exp()[..., None]
            + weighted.bfloat16().float() @ cur
            + cur * D[:, None, None]
        )
        out.append(y.transpose(1, 2).reshape(t, h, d).bfloat16())
    return [torch.stack(out)]


def errors(outputs, expected):
    return [
        float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12))
        for x, y in zip(outputs, expected, strict=True)
    ]
