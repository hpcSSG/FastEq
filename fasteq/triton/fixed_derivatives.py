"""Fixed-layout FP32 derivatives with respect to the main input only.

Weights and graph topology are constants. The graph case requires sorted
groups of eight edges. The norm uses scalar centering and epsilon 1e-5.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm2(X, V, G, W, H, J, ATT: tl.constexpr, B: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, B)
    p = n * B + k
    x = tl.load(X + p)
    v = tl.load(V + p)
    # Attention centers each head. Equivariant norm centers scalar channels only.
    mask = k < 32
    z = x - tl.where(mask, tl.sum(tl.where(mask, x, 0.0), 0) / 32.0, 0.0)
    u = v - tl.where(mask, tl.sum(tl.where(mask, v, 0.0), 0) / 32.0, 0.0)
    if ATT:
        c = tl.full((B,), 0.03125, tl.float32)
    else:
        c = tl.load(W + k // 32) / 32.0
    r = 1.0 / tl.sqrt(tl.sum(c * z * z, 0) + 1.0e-5)
    dr = -r * r * r * tl.sum(c * z * u, 0)
    a = z * r
    da = u * r + z * dr
    if ATT:
        w = tl.load(W + (n % 4) * 32 + k)
        s = tl.sigmoid(a)
        t = s * (1.0 - s)
        d = s + a * t
        dd = t * (2.0 + a * (1.0 - 2.0 * s))
        g = tl.load(G + n) * w
        b = g * d
        db = g * dd * da
        tl.store(J + n, tl.sum(w * d * da, 0))
    else:
        b = tl.load(G + p)
        db = tl.full((B,), 0.0, tl.float32)
        tl.store(J + p, da)
    # Differentiate the normalization VJP at fixed upstream gradient.
    q = tl.sum(b * z, 0)
    dq = tl.sum(b * u + db * z, 0)
    h = dr * b + r * db - c * (3.0 * r * r * dr * z * q + r * r * r * (u * q + z * dq))
    h = h - tl.where(mask, tl.sum(tl.where(mask, h, 0.0), 0) / 32.0, 0.0)
    tl.store(H + p, h)


@triton.jit
def _gate2(X, V, G, W, H, J):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(X + p)
    v = tl.load(V + p)
    s = tl.sigmoid(x)
    t = s * (1.0 - s)
    scalar = p % 128 < 32
    w = tl.load(W + p // 128 * 32 + p % 32)
    tl.store(J + p, v * tl.where(scalar, s + x * t, tl.sigmoid(w)))
    tl.store(
        H + p,
        tl.where(scalar, v * tl.load(G + p) * t * (2.0 + x * (1.0 - 2.0 * s)), 0.0),
    )


@triton.jit
def _grid2(X, V, G, A, B, H, J):
    n = tl.program_id(0)
    k = tl.arange(0, 4)
    l = tl.arange(0, 16)
    p = n // 32 * 128 + k * 32 + n % 32
    a = tl.load(A + l[:, None] * 4 + k[None, :])
    b = tl.load(B + l[:, None] + k[None, :] * 16)
    z = tl.sum(a * tl.load(X + p)[None, :], 1)
    u = tl.sum(a * tl.load(V + p)[None, :], 1)
    g = tl.sum(b * tl.load(G + p)[None, :], 1)
    s = tl.sigmoid(z)
    t = s * (1.0 - s)
    tl.store(H + p, tl.sum(a * (g * u * t * (2.0 + z * (1.0 - 2.0 * s)))[:, None], 0))
    tl.store(J + p, tl.sum(b * (u * (s + z * t))[:, None], 0))


@triton.jit
def _rotate2(V, E, W, R, J, N: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, 4)
    c = tl.arange(0, 32)
    src = tl.load(E + n)
    dst = tl.load(E + N + n)
    off = k[:, None] * 32 + c[None, :]
    u = (
        tl.load(V + src * 128 + off) * tl.load(W + n * 64 + c)[None, :]
        + tl.load(V + dst * 128 + off) * tl.load(W + n * 64 + 32 + c)[None, :]
    )
    for j in tl.static_range(4):
        r = tl.load(R + n * 16 + j * 4 + k)
        tl.store(J + n * 128 + j * 32 + c, tl.sum(r[:, None] * u, 0))


@triton.jit
def _soft2(P, V, G, H, J):
    # Sorted groups of eight edges, eight heads, both graph layouts.
    n = tl.program_id(0)
    off = n // 8 * 64 + tl.arange(0, 8) * 8 + n % 8
    p = tl.load(P + off)
    v = tl.load(V + off)
    g = tl.load(G + off)
    j = p * (v - tl.sum(p * v, 0))
    tl.store(J + off, j)
    tl.store(H + off, j * (g - tl.sum(p * g, 0)) - p * tl.sum(j * g, 0))


@triton.jit
def _linear(X, W, Y, TRANS: tl.constexpr):
    # ir_mul order: one scalar block and three vector components.
    pid = tl.program_id(0)
    k = tl.arange(0, 16)
    row = pid % 4
    p = pid * 16 + k
    base = tl.where(row == 0, 0, 16)
    if TRANS:
        mat = tl.load(W + (base + k[None, :]) * 64 + base + k[:, None])
    else:
        mat = tl.load(W + (base + k[:, None]) * 64 + base + k[None, :])
    tl.store(Y + p, tl.sum(tl.load(X + p)[:, None] * mat, 0))


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        out = torch.empty_like(x)
        _linear[(x.shape[0] * 4,)](x.contiguous(), w, out, False)
        return out

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        out = torch.empty_like(g.contiguous())
        _linear[(g.shape[0] * 4,)](g.contiguous(), w, out, True)
        return out, None


class _Second(torch.autograd.Function):
    """VJP derivative for the benchmark's fixed layouts. dx is the original VJP."""

    @staticmethod
    def forward(ctx, x, up, dx, y, i, f):
        ctx.keys = tuple(f)
        ctx.save_for_backward(x, up, y, *f.values())
        ctx.i = i
        return dx

    @staticmethod
    def backward(ctx, v):
        x, g, y, *params = ctx.saved_tensors
        i, a = ctx.i, dict(zip(ctx.keys, params))
        x, g, v = x.contiguous(), g.contiguous(), v.contiguous()
        h = torch.empty_like(x)
        j = torch.empty_like(g)
        n = x.shape[0]
        if i == "so3_linear":
            _linear[(n * 4,)](v, a["matrix"], j, False)
            return None, j, None, None, None, None
        if i == "so2_linear":
            from fasteq.triton.so2_m_linear import so2m_linear

            return None, so2m_linear(v, a["w"]), None, None, None, None
        assert x.dtype == torch.float32 and x.shape[1:] == (
            (8,) if i == "graph_softmax" else (4, 32)
        )
        if i == "attention":
            _norm2[(n * 4,)](x, v, g, a["w"], h, j, True, 32)
        elif i == "layer_norm":
            _norm2[(n,)](x, v, g, a["coeff"], h, j, False, 128)
        elif i == "gate_activation":
            _gate2[(n,)](x, v, g, a["g"], h, j)
        elif i == "so3_grid":
            _grid2[(n * 32,)](x, v, g, a["a"], a["b"], h, j)
        elif i == "so3_rotate":
            _rotate2[(n,)](v, a["e"], a["w"], a["r"], j, n)
            h = None  # linear in x, fixed edge weights and rotations
        elif i == "graph_softmax":
            _soft2[(n,)](y.contiguous(), v, g, h, j)
        else:
            raise ValueError(i)
        return h, j, None, None, None, None


def _validate(x, shape, device):
    if (
        x.shape != shape
        or x.device != device
        or not x.is_cuda
        or x.dtype != torch.float32
        or not x.is_contiguous()
    ):
        raise ValueError(f"expected contiguous accelerator FP32 {shape} on {device}")


def so3_linear_16(x, matrix):
    """Apply the block diagonal 16x0e + 16x1o map in ir_mul order."""
    _validate(x, (len(x), 64), x.device)
    _validate(matrix, (64, 64), x.device)
    return _Linear.apply(x, matrix)


def input_vjp(op, x, y, upstream, **params):
    """Return a differentiable VJP using the original first backward.

    y must be the live output of the matching operator on x. Supply the
    fixed tensors from that forward. Graph softmax uses eight consecutive
    edges per node, eight heads and no dropout. Rotations use add merge.
    """
    n = len(x)
    layout = {
        "so3_linear": ((64,), dict(matrix=(64, 64))),
        "so2_linear": ((2, 32), dict(w=(64, 32))),
        "attention": ((4, 32), dict(w=(4, 32))),
        "layer_norm": ((4, 32), dict(coeff=(4,))),
        "gate_activation": ((4, 32), dict(g=(n, 32))),
        "so3_grid": ((4, 32), dict(a=(16, 4), b=(4, 16))),
        "so3_rotate": ((4, 32), dict(e=(2, n), w=(n, 1, 64), r=(n, 4, 4))),
        "graph_softmax": ((8,), {}),
    }
    shape, required = layout[op]
    if not n or (op == "graph_softmax" and n % 8) or params.keys() != required.keys():
        raise ValueError(f"invalid input count or parameters for {op}")
    _validate(x, (n, *shape), x.device)
    out_shape = (n, 4) if op == "attention" else x.shape
    _validate(y, out_shape, x.device)
    _validate(upstream, out_shape, x.device)
    for key, dims in required.items():
        t = params[key]
        if key == "e":
            if (
                t.shape != dims
                or t.device != x.device
                or t.dtype != torch.int64
                or not t.is_contiguous()
            ):
                raise ValueError("expected contiguous int64 edge index [2,N]")
        else:
            _validate(t, dims, x.device)
    (dx,) = torch.autograd.grad(y, x, upstream.detach(), retain_graph=True)
    return _Second.apply(x, upstream, dx.detach(), y.detach(), op, params)
