"""Second batch: SGLang JITs and the WY preparation kernel from FLA."""

import itertools

import torch
import triton
import triton.language as tl


def more_configs(op, shape, src):
    if op == "qk":
        return [(w, 3) for w in (1, 2, 4, 8)]
    if op == "merge":
        # Include the upstream CUDA serial path and the tree path.
        return list(itertools.product([0, 1], [1, 2, 4, 8], [2, 3]))
    if op == "bmm":
        return [
            c for c in src["configs"] if max(c[:2]) <= shape[-1] and c[2] <= shape[-2]
        ]
    if op == "passing":
        return list(
            itertools.product([64, 128, 256, 512, 1024, 2048], [1, 2, 4, 8], [3])
        )
    if op == "wy":
        return [
            (k, v, w, s)
            for k, v, w, s in itertools.product([64, 128], [64, 128], [2, 4, 8], [2, 3])
            if k <= shape[-2] and v <= shape[-1] and (w >= 4 or k == v == 64)
        ]
    raise ValueError(op)


def setup(case, rand):
    op = case.op
    if op == "qk":
        t, h, hk, d, r = case.shape
        qg = rand(t, h, 2, d)
        k = rand(t, hk, d)
        qo = case.output(t, h, d)
        ko = case.output(t, hk, d)
        gate = case.output(t, h, d)
        qw = rand(d)
        kw = rand(d)
        phase = torch.rand(t, r // 2, device=case.device) * 6.28
        cache = torch.cat((phase.cos(), phase.sin()), 1).bfloat16()
        positions = torch.arange(t, dtype=torch.int64, device=case.device)
        args = (
            qg,
            k,
            qo,
            ko,
            gate,
            qw,
            kw,
            cache,
            positions,
            None,
            qg.stride(0),
            k.stride(0),
            qo.stride(0),
            ko.stride(0),
            gate.stride(0),
            cache.stride(0),
            1,
            h,
            hk,
            d,
            r,
            r // 2,
            d,
            r // 2,
            1.0e-6,
            False,
            r < d,
            True,
            False,
            False,
            1.0,
            False,
        )
        case.build = lambda: ((t, h + hk, 1), args)
    elif op == "merge":
        b, h, s, d = case.shape
        mid = torch.randn(b, h, s, d, device=case.device)
        lse = torch.randn(b, h, s, device=case.device) * 2.0
        out = case.output(b, h, d)
        splits = torch.randint(
            s // 2, s + 1, (b,), device=case.device, dtype=torch.int32
        )
        lengths = torch.randint(
            s * 48, s * 128, (b,), device=case.device, dtype=torch.int32
        )
        indptr = torch.cat(
            [
                torch.zeros(1, device=case.device, dtype=torch.int32),
                lengths.cumsum(0, dtype=torch.int32),
            ]
        )
        args = (
            mid,
            lse,
            out,
            1.0,
            indptr,
            splits,
            None,
            *mid.stride()[:3],
            *out.stride()[:2],
            s,
            32,
            d,
            d,
            False,
            False,
            0,
            False,
            None,
            0,
            None,
            None,
            0,
            0,
        )
        case.build = lambda tree: ((b, h, 1), (*args, bool(tree), s))
    elif op == "passing":
        b, n, h, d = case.shape
        x = torch.randn(b, n, h, d, device=case.device) * 0.1
        out = case.output(b, n, h, d)
        final = case.output(b, h, d, dtype=torch.float32)
        da = -torch.rand(b, h, n, 128, device=case.device).mul_(0.02).cumsum(-1)
        args = (
            x,
            out,
            final,
            da,
            None,
            None,
            None,
            0,
            d,
            n,
            0,
            128,
            *x.stride(),
            *out.stride(),
            *final.stride(),
            da.stride(0),
            da.stride(2),
            da.stride(1),
            1,
            0,
            0,
            0,
            0,
            0,
            False,
            False,
            False,
        )
        case.build = lambda block: ((triton.cdiv(d, block), b, h), (*args, block))
    elif op == "bmm":
        b, t, g, k, c = case.shape
        a = rand(b, t, g, k)
        y = rand(b, t, g, k)
        out = case.output(b, t // c, g, c, c)
        args = (
            a,
            y,
            out,
            None,
            t,
            c,
            k,
            g,
            *a.stride(),
            *y.stride(),
            *out.stride(),
            0,
            0,
            False,
            tl.bfloat16,
            False,
        )
        case.build = lambda m, n, bk: (
            (triton.cdiv(c, m) * triton.cdiv(c, n), b, t // c * g),
            (*args, m, n, bk),
        )
    elif op == "wy":
        b, t, h, k, v = case.shape
        q = rand(b, t, h, k)
        key = rand(b, t, h, k)
        qg = case.output(b, t, h, k)
        kg = case.output(b, t, h, k)
        val = rand(b, t, h, v)
        beta = torch.rand(b, t, h, device=case.device)
        w = case.output(b, t, h, k)
        u = case.output(b, t, h, v)
        A = (
            rand(b, t // 64, 64, h, 64)
            .transpose(2, 3)
            .tril()
            .transpose(2, 3)
            .contiguous()
            .view(b, t, h, 64)
        )
        g = (
            -torch.rand(b, t // 64, 64, h, k, device=case.device)
            .mul_(0.05)
            .cumsum(2)
            .view(b, t, h, k)
        )
        args = (q, key, qg, kg, val, beta, w, u, A, g, None, None, t, h, h, k, v, 64)
        case.build = lambda bk, bv: (
            (t // 64, b * h, 1),
            (*args, bk, bv, True, True, False, False),
        )
    else:
        raise ValueError(op)


def more_reference(op, shape, a):
    if op == "qk":
        t, h, _hk, _d, r = shape

        def norm(x, w):
            x = x.float()
            return (
                (
                    x
                    * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-6)
                    * (1 + w.float())
                )
                .bfloat16()
                .float()
            )

        def rotate(z):
            x, y = z[..., :r].chunk(2, -1)
            cos, sin = a[7][a[8]].float()[:, None, :].chunk(2, -1)
            return torch.cat(
                (x * cos - y * sin, y * cos + x * sin, z[..., r:]), -1
            ).bfloat16()

        return [
            rotate(norm(a[0][:, :, 0], a[5])),
            rotate(norm(a[1], a[6])),
            a[0][:, :, 1],
        ]
    if op == "merge":
        b, h, s, _d = shape
        lengths = a[4].diff()
        step = ((lengths + a[5] - 1) // a[5] + 31) // 32 * 32
        valid = step[:, None] * torch.arange(s, device="cuda") < lengths[:, None]
        probs = a[1].masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
        return [(a[0] * probs[..., None]).sum(-2).bfloat16()]
    if op == "passing":
        state = torch.zeros_like(a[0][:, 0])
        states = []
        for i in range(shape[1]):
            states.append(state.bfloat16())
            state = state * a[3][:, :, i, -1:].exp() + a[0][:, i]
        return [torch.stack(states, 1), state]
    if op == "bmm":
        b, t, g, k, c = shape

        def matrix(x):
            return x.view(b, t // c, c, g, k).transpose(2, 3).float()

        return [(matrix(a[0]) @ matrix(a[1]).transpose(-1, -2)).bfloat16()]
    assert op == "wy"
    b, t, h, k, _v = shape
    q, key, _, _, val, beta, _, _, A, g = a[:10]
    e = g.exp2()
    last = g.view(b, t // 64, 64, h, k)[:, :, -1:]
    rel = (last - g.view(b, t // 64, 64, h, k)).exp2().reshape_as(g)

    def apply(x):
        def chunk(y):
            return y.view(b, t // 64, 64, h, -1).transpose(2, 3).float()

        return (chunk(A) @ chunk(x.bfloat16())).transpose(2, 3).reshape_as(x).bfloat16()

    return [
        (q * e).bfloat16(),
        (key * rel).bfloat16(),
        apply(key * beta[..., None] * e),
        apply(val * beta[..., None]),
    ]
