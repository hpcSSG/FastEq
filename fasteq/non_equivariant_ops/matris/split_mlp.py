"""Tiled input VJP for the frozen MatRIS line-graph GatedMLP.

The first affine map is split by input role. Project each bond (twice, for
the two directions) and atom just once per phase. In reverse, accumulate
gradients in projection space across tiles before applying the transposes.
The caller controls matmul precision and owns the attention probabilities.
"""

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _combine(Z, B, H, Bias, Src, Dst, Centers, Hidden, n,
                 D: tl.constexpr, REFINE: tl.constexpr, SAVE: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, 2 * D)
        a = i * (2 * D) + j
        s = tl.load(Src + i)
        t = tl.load(Dst + i)
        x = tl.load(Z + a)
        if REFINE:
            c = tl.load(Centers + i)
            x += tl.load(H + c * (2 * D) + j)
        x += tl.load(B + t * (4 * D) + j)
        x += tl.load(B + s * (4 * D) + 2 * D + j)
        x += tl.load(Bias + j)
        if SAVE:
            # Z is a private GEMM output, never a view of the angle features.
            tl.store(Z + a, x)
        out = ((j // D) * n + i) * D + j % D
        tl.store(Hidden + out, x * tl.sigmoid(x))


    @triton.jit
    def _combine_vjp(Z, Grad, Src, Dst, Centers, DB, DH, DZ, n,
                     D: tl.constexpr, REFINE: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, 2 * D)
        a = i * (2 * D) + j
        s = tl.load(Src + i)
        t = tl.load(Dst + i)
        x = tl.load(Z + a)
        g = tl.load(Grad + ((j // D) * n + i) * D + j % D)
        sig = tl.sigmoid(x)
        dz = g * sig * (1.0 + x * (1.0 - sig))
        tl.store(DZ + a, dz)
        tl.atomic_add(DB + t * (4 * D) + j, dz, sem='relaxed')
        tl.atomic_add(DB + s * (4 * D) + 2 * D + j, dz, sem='relaxed')
        if REFINE:
            c = tl.load(Centers + i)
            tl.atomic_add(DH + c * (2 * D) + j, dz, sem='relaxed')


    @triton.jit
    def _tail(X, Bias, CW, CB, GW, GB, Dy, Out, n, eps,
              D: tl.constexpr, BACKWARD: tl.constexpr):
        # One warp normalizes both branches of a message. In reverse only
        # the two input derivatives are needed, no parameter reductions.
        j = tl.arange(0, D)
        k = tl.program_id(0) * D + j
        c = tl.load(X + k) + tl.load(Bias + j)
        g = tl.load(X + n * D + k) + tl.load(Bias + D + j)
        c -= tl.sum(c, axis=0) / D
        g -= tl.sum(g, axis=0) / D
        rc = tl.rsqrt(tl.sum(c * c, axis=0) / D + eps)
        rg = tl.rsqrt(tl.sum(g * g, axis=0) / D + eps)
        uc = c * rc
        ug = g * rg
        wc = tl.load(CW + j)
        wg = tl.load(GW + j)
        core = uc * wc + tl.load(CB + j)
        gate = ug * wg + tl.load(GB + j)
        sc = tl.sigmoid(core)
        sg = tl.sigmoid(gate)
        if BACKWARD:
            dy = tl.load(Dy + k)
            dc = dy * sg * sc * (1.0 + core * (1.0 - sc)) * wc
            dg = dy * core * sc * sg * (1.0 - sg) * wg
            dc = (dc - (tl.sum(dc, 0) + uc * tl.sum(dc * uc, 0)) / D) * rc
            dg = (dg - (tl.sum(dg, 0) + ug * tl.sum(dg * ug, 0)) / D) * rg
            tl.store(Out + k, dc)
            tl.store(Out + n * D + k, dg)
        else:
            tl.store(Out + k, core * sc * sg)


class SplitMLP:
    """Use one instance for a forward sweep and a fresh one for reverse."""

    @torch.no_grad()
    def __init__(self, module, bonds, atoms=None, *, reverse_only=False):
        self.d = d = bonds.size(1)
        self.refine = atoms is not None
        self.cuda = (triton is not None and bonds.is_cuda and
                     bonds.dtype == torch.float32 and d == 128)
        self.cn, self.gn = module.core_norm, module.gate_norm
        if not (isinstance(self.cn, nn.LayerNorm) and isinstance(self.gn, nn.LayerNorm)
                and self.cn.eps == self.gn.eps and isinstance(module.activation_gate, nn.Sigmoid)
                and isinstance(module.activation_func, nn.SiLU)):
            raise ValueError("Expected SiLU / sigmoid gates with matching LayerNorm")
        c, g = module.mlp_core.layers, module.mlp_gate.layers
        for layers in (c, g):
            if not (len(layers) == 4 and isinstance(layers[0], nn.Linear)
                    and layers[1].__class__.__name__.lower() in ('silu', 'fusedsilu')
                    and isinstance(layers[2], nn.Dropout) and layers[2].p == 0
                    and isinstance(layers[3], nn.Linear)
                    and layers[0].weight.shape == (d, (3 + self.refine) * d)
                    and layers[3].weight.shape == (d, d)
                    and layers[0].bias is not None and layers[3].bias is not None):
                raise ValueError("Expected MatRIS two-layer, equal-width line-graph MLP")
        # Each block packs core followed by gate. Pack both bond roles into
        # the same GEMM, keeping separate gradient slots even for self-edges.
        def pack(k):
            return torch.cat((c[0].weight[:, k:k+d], g[0].weight[:, k:k+d]))
        self.wa = pack(0)
        self.wb = torch.cat((pack((1 + self.refine) * d), pack((2 + self.refine) * d)))
        self.b = None if reverse_only else F.linear(bonds, self.wb)
        self.h = None
        if self.refine:
            self.wh = pack(d)
            if not reverse_only:
                self.h = F.linear(atoms, self.wh)
        self.bias = torch.cat((c[0].bias, g[0].bias))
        self.w2 = torch.stack((c[3].weight, g[3].weight))
        self.bias2 = torch.stack((c[3].bias, g[3].bias))[:, None, :]
        self.db = self.dh = None
        if reverse_only:
            # Saved tile activations make all feature projections unnecessary.
            self.db = bonds.new_zeros((len(bonds), 4*d))
            if self.refine:
                self.dh = atoms.new_zeros((len(atoms), 2*d))

    def _tail_op(self, x, dy=None):
        if self.cuda and x.size(1):
            out = torch.empty_like(x if dy is not None else x[0])
            _tail[(x.size(1),)](x, self.bias2, self.cn.weight, self.cn.bias,
                                self.gn.weight, self.gn.bias, dy, out, x.size(1),
                                self.cn.eps, self.d, dy is not None, num_warps=1)
            return out
        x = x + self.bias2
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        r = torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.cn.eps)
        u = centered * r
        c = u[0] * self.cn.weight + self.cn.bias
        g = torch.sigmoid(u[1] * self.gn.weight + self.gn.bias)
        if dy is None:
            return F.silu(c) * g
        dc = torch.ops.aten.silu_backward(dy * g, c) * self.cn.weight
        dg = dy * F.silu(c) * g * (1 - g) * self.gn.weight
        dx = torch.stack((dc, dg))
        return r * (dx - dx.mean(-1, keepdim=True) - u * (u * dx).mean(-1, keepdim=True))

    @torch.no_grad()
    def _run(self, angles, src, dst, centers, save):
        if self.refine != (centers is not None):
            raise ValueError("Center indices and atom features must be supplied together")
        n, d = angles.shape
        z = F.linear(angles, self.wa)
        src, dst = src.contiguous(), dst.contiguous()
        if self.refine:
            centers = centers.contiguous()
        if self.cuda and n:
            hidden = z.new_empty((2, n, d))
            _combine[(n,)](z, self.b, self.h, self.bias, src, dst, centers, hidden,
                           n, d, self.refine, save, num_warps=2)
        else:
            if self.refine:
                z.add_(self.h.index_select(0, centers))
            z.add_(self.b[:, :2*d].index_select(0, dst))
            z.add_(self.b[:, 2*d:].index_select(0, src))
            z.add_(self.bias)
            hidden = F.silu(z.view(n, 2, d)).transpose(0, 1)
        x = torch.bmm(hidden, self.w2.transpose(1, 2))
        value = self._tail_op(x)
        if save:
            return value, (z, x, src, dst, centers)
        return value

    def forward(self, angles, src, dst, centers=None):
        return self._run(angles, src, dst, centers, False)

    def replay(self, angles, src, dst, centers=None):
        return self._run(angles, src, dst, centers, True)

    @torch.no_grad()
    def vjp(self, cache, dvalue):
        z, x, src, dst, centers = cache
        n, d = z.size(0), self.d
        if self.db is None:
            self.db = torch.zeros_like(self.b)
            if self.refine:
                self.dh = torch.zeros_like(self.h)
        grad = torch.bmm(self._tail_op(x, dvalue.contiguous()), self.w2)
        if self.cuda and n:
            dz = torch.empty_like(z)
            _combine_vjp[(n,)](z, grad, src, dst, centers, self.db, self.dh, dz,
                               n, d, self.refine, num_warps=2)
        else:
            dz = torch.ops.aten.silu_backward(grad.transpose(0, 1).reshape(n, 2*d), z)
            self.db[:, :2*d].index_add_(0, dst, dz)
            self.db[:, 2*d:].index_add_(0, src, dz)
            if self.refine:
                self.dh.index_add_(0, centers, dz)
        return dz @ self.wa

    @torch.no_grad()
    def finish(self):
        if self.db is None:
            return (self.b.new_zeros((len(self.b), self.d)),
                    self.h.new_zeros((len(self.h), self.d)) if self.refine else None)
        return self.db @ self.wb, self.dh @ self.wh if self.refine else None
