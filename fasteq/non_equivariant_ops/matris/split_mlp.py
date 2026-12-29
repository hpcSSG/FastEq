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
                     D: tl.constexpr, REFINE: tl.constexpr, PACK: tl.constexpr):
        i = tl.program_id(0)
        j = tl.arange(0, 2 * D)
        a = i * (2 * D) + j
        s = tl.load(Src + i)
        t = tl.load(Dst + i)
        x = tl.load(Z + a)
        g = tl.load(Grad + ((j // D) * n + i) * D + j % D)
        sig = tl.sigmoid(x)
        dz = g * sig * (1.0 + x * (1.0 - sig))
        tl.store(DZ + i * (4 * D if PACK else 2 * D) + j, dz)
        tl.atomic_add(DB + t * (4 * D) + j, dz, sem='relaxed')
        tl.atomic_add(DB + s * (4 * D) + 2 * D + j, dz, sem='relaxed')
        if REFINE:
            c = tl.load(Centers + i)
            tl.atomic_add(DH + c * (2 * D) + j, dz, sem='relaxed')


    @triton.jit
    def _tail(X, Bias, CW, CB, GW, GB, Dy, Out, n, eps,
              D: tl.constexpr, BACKWARD: tl.constexpr, ATTN: tl.constexpr, args, Stats):
        # One warp normalizes both branches of a message. In reverse only
        # the two input derivatives are needed, no parameter reductions.
        j = tl.arange(0, D)
        k = tl.program_id(0) * D + j
        c = tl.load(X + k) + tl.load(Bias + j)
        g = tl.load(X + n * D + k) + tl.load(Bias + D + j)
        row = tl.program_id(0) * 4
        if BACKWARD and Stats is not None:
            c -= tl.load(Stats + row)
            g -= tl.load(Stats + row + 1)
            rc = tl.load(Stats + row + 2)
            rg = tl.load(Stats + row + 3)
        else:
            mc = tl.sum(c, axis=0) / D
            mg = tl.sum(g, axis=0) / D
            c -= mc
            g -= mg
            rc = tl.rsqrt(tl.sum(c * c, axis=0) / D + eps)
            rg = tl.rsqrt(tl.sum(g * g, axis=0) / D + eps)
            if Stats is not None:
                tl.store(Stats + row, mc)
                tl.store(Stats + row + 1, mg)
                tl.store(Stats + row + 2, rc)
                tl.store(Stats + row + 3, rg)
        uc = c * rc
        ug = g * rg
        wc = tl.load(CW + j)
        wg = tl.load(GW + j)
        core = uc * wc + tl.load(CB + j)
        gate = ug * wg + tl.load(GB + j)
        sc = tl.sigmoid(core)
        sg = tl.sigmoid(gate)
        if ATTN:
            i = tl.program_id(0)
            s = tl.load(args[0] + i) * D + j
            t = tl.load(args[1] + i) * D + j
            sa = tl.load(args[2] + k)
            ta = tl.load(args[3] + k)
            v = core * sc * sg
            if BACKWARD:
                gs = sa * tl.load(args[6] + s)
                gt = ta * tl.load(args[7] + t)
                dy = gs + gt + tl.load(Dy + k)
                # The first 2D columns are filled by _combine_vjp.
                off = i * (4 * D) + 2 * D + j
                tl.store(args[8] + off, gs * (v - tl.load(args[4] + s)))
                tl.store(args[8] + off + D, gt * (v - tl.load(args[5] + t)))
            else:
                tl.atomic_add(args[4] + s, sa * v, sem='relaxed')
                tl.atomic_add(args[5] + t, ta * v, sem='relaxed')
                tl.store(Out + k, v + tl.load(args[6] + k) * tl.load(args[7] + j))
        if BACKWARD:
            if not ATTN:
                dy = tl.load(Dy + k)
            dc = dy * sg * sc * (1.0 + core * (1.0 - sc)) * wc
            dg = dy * core * sc * sg * (1.0 - sg) * wg
            dc = (dc - (tl.sum(dc, 0) + uc * tl.sum(dc * uc, 0)) / D) * rc
            dg = (dg - (tl.sum(dg, 0) + ug * tl.sum(dg * ug, 0)) / D) * rg
            tl.store(Out + k, dc)
            tl.store(Out + n * D + k, dg)
        elif not ATTN:
            tl.store(Out + k, core * sc * sg)


def _pack(c, g, d, refine):
    def pack(k):
        return torch.cat((c[0].weight[:, k:k+d], g[0].weight[:, k:k+d]))
    wa = pack(0)
    wb = torch.cat((pack((1 + refine) * d), pack((2 + refine) * d)))
    wh = pack(d) if refine else None
    bias = torch.cat((c[0].bias, g[0].bias))
    w2 = torch.stack((c[3].weight, g[3].weight))
    bias2 = torch.stack((c[3].bias, g[3].bias))[:, None, :]
    return wa, wb, wh, bias, w2, bias2


class FrozenPack:
    """One layer, no activation references. Refresh after load, move or parameter replacement."""
    def __init__(self, layer, refine):
        self.layer, self.refine = layer, refine
        self.key = None
        self.get()

    @torch.no_grad()
    def get(self):
        m = self.layer.edge_nonlinear_update
        c, g = m.mlp_core.layers, m.mlp_gate.layers
        params = (c[0].weight, g[0].weight, c[0].bias, g[0].bias,
                  c[3].weight, g[3].weight, c[3].bias, g[3].bias)
        if not self.refine:
            params += (self.layer.source_weight_linear.weight, self.layer.target_weight_linear.weight)
        stream = torch.cuda.current_stream(params[0].device) if params[0].is_cuda else None
        key = (stream, tuple((id(p), p._version, p.device, p.dtype) for p in params))
        if self.key != key:
            packed = _pack(c, g, 128, self.refine)
            project = None if self.refine else torch.cat((packed[0], *params[-2:]))
            self.data = packed, project
            self.key = key
        return self.data


class SplitMLP:
    """Use one instance for a forward sweep and a fresh one for reverse."""

    @torch.no_grad()
    def __init__(self, module, bonds, atoms=None, *, reverse_only=False, epilogue=False,
                 fuse_tail=False, grad_mode=None, packed=None, derivative=False):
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
        self.stats = None
        if packed is None:
            weights, self.project = _pack(c, g, d, self.refine), None
        else:
            weights, self.project = packed.get()
        self.wa, self.wb, self.wh, self.bias, self.w2, self.bias2 = weights
        self.b = None if reverse_only else F.linear(bonds, self.wb)
        self.h = F.linear(atoms, self.wh) if self.refine and not reverse_only else None
        self.db = self.dh = None
        self.fused_mlp = None
        self.grad_mode = grad_mode
        if grad_mode:
            from cutlass_grad import extension as grad_extension
            self.grad_kernel = grad_extension(first=grad_mode == 'first_grad', derivative=derivative).run
        self.fused_tail = None
        if fuse_tail:
            from cutlass_tail import extension as tail_extension
            self.fused_tail = tail_extension().run
        if epilogue:
            from cutlass_mlp import extension
            self.fused_mlp = extension(derivative=derivative).run
        if reverse_only:
            # Saved tile activations make all feature projections unnecessary.
            self.db = bonds.new_zeros((len(bonds), 4*d))
            if self.refine:
                self.dh = atoms.new_zeros((len(atoms), 2*d))

    def _tail_op(self, x, dy=None, *, out=None):
        if self.cuda and x.size(1):
            if out is None:
                out = torch.empty_like(x if dy is not None else x[0])
            _tail[(x.size(1),)](x, self.bias2, self.cn.weight, self.cn.bias,
                                self.gn.weight, self.gn.bias, dy, out, x.size(1),
                                self.cn.eps, self.d, dy is not None, False, None, self.stats, num_warps=1)
            return out
        x = x + self.bias2
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        r = torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.cn.eps)
        u = centered * r
        c = u[0] * self.cn.weight + self.cn.bias
        g = torch.sigmoid(u[1] * self.gn.weight + self.gn.bias)
        if dy is None:
            value = F.silu(c) * g
            return value if out is None else out.copy_(value)
        dc = torch.ops.aten.silu_backward(dy * g, c) * self.cn.weight
        dg = dy * F.silu(c) * g * (1 - g) * self.gn.weight
        dx = torch.stack((dc, dg))
        return r * (dx - dx.mean(-1, keepdim=True) - u * (u * dx).mean(-1, keepdim=True))

    @torch.no_grad()
    def _run(self, angles, src, dst, centers, save, out=None, *, project_only=False):
        if self.refine != (centers is not None):
            raise ValueError("Center indices and atom features must be supplied together")
        n, d = angles.shape
        value_out, z_out, x_out = out if out is not None else (None, None, None)
        src, dst = src.contiguous(), dst.contiguous()
        if self.refine:
            centers = centers.contiguous()
        if self.fused_mlp is not None:
            hidden = angles.new_empty((2, n, d))
            # z stores preactivations or their SiLU derivatives, depending on the paired kernels.
            z = z_out if z_out is not None else (
                angles.new_empty((n, 2*d)) if save else angles.new_empty(0))
            self.fused_mlp(angles, self.wa, self.b, self.h if self.refine else self.b,
                           self.bias, src, dst, centers if self.refine else src[:0], hidden, z)
        else:
            z = (F.linear(angles, self.wa) if z_out is None else
                 torch.mm(angles, self.wa.T, out=z_out))
        if self.fused_mlp is None and self.cuda and n:
            hidden = z.new_empty((2, n, d))
            _combine[(n,)](z, self.b, self.h, self.bias, src, dst, centers, hidden,
                           n, d, self.refine, save, num_warps=2)
        elif self.fused_mlp is None:
            if self.refine:
                z.add_(self.h.index_select(0, centers))
            z.add_(self.b[:, :2*d].index_select(0, dst))
            z.add_(self.b[:, 2*d:].index_select(0, src))
            z.add_(self.bias)
            hidden = F.silu(z.view(n, 2, d)).transpose(0, 1)
        if self.fused_tail is not None and not save and not project_only and n >= 32768:
            result = hidden.new_empty((n,d))
            self.fused_tail(64,hidden,self.w2,self.bias2,self.cn.weight,self.cn.bias,
                            self.gn.weight,self.gn.bias,self.cn.eps,result)
            return result
        x = torch.bmm(hidden, self.w2.transpose(1, 2), out=x_out)
        if project_only:
            return z if save else None, x, src, dst
        value = self._tail_op(x, out=value_out)
        if save:
            return value, (z, x, src, dst, centers)
        return value

    def forward(self, angles, src, dst, centers=None):
        return self._run(angles, src, dst, centers, False)

    def replay(self, angles, src, dst, centers=None, *, out=None):
        return self._run(angles, src, dst, centers, True, out)

    @torch.no_grad()
    def vjp(self, cache, dvalue):
        z, x, src, dst, centers = cache
        n, d = z.size(0), self.d
        if self.db is None:
            self.db = torch.zeros_like(self.b)
            if self.refine:
                self.dh = torch.zeros_like(self.h)
        if self.grad_mode and self.refine and n:
            if self.grad_mode == 'first_grad':
                grad = torch.bmm(self._tail_op(x, dvalue.contiguous()), self.w2)
                result = z.new_empty((n, d))
                self.grad_kernel(grad, z, self.wa, src.contiguous(), dst.contiguous(),
                                 centers.contiguous(), self.db, self.dh, result)
                return result
            dz = torch.empty_like(z)
            if self.grad_mode == 'gate_grad':
                params = [self.bias2, self.cn.weight, self.cn.bias, self.gn.weight,
                          self.gn.bias, dvalue.contiguous()]
                dx = x
            else:
                params = []
                dx = self._tail_op(x, dvalue.contiguous())
            self.grad_kernel(dx, self.w2, z, src.contiguous(), dst.contiguous(),
                             centers.contiguous(), self.db, self.dh, dz, params, self.cn.eps)
            return dz @ self.wa
        grad = torch.bmm(self._tail_op(x, dvalue.contiguous()), self.w2)
        if self.cuda and n:
            dz = torch.empty_like(z)
            _combine_vjp[(n,)](z, grad, src, dst, centers, self.db, self.dh, dz,
                               n, d, self.refine, False, num_warps=2)
        else:
            dz = torch.ops.aten.silu_backward(grad.transpose(0, 1).reshape(n, 2*d), z)
            self.db[:, :2*d].index_add_(0, dst, dz)
            self.db[:, 2*d:].index_add_(0, src, dz)
            if self.refine:
                self.dh.index_add_(0, centers, dz)
        return dz @ self.wa

    @torch.no_grad()
    def attention(self, angles, src, dst, sa, ta, so, to, scale, out, *,
                  dn=None, dso=None, dto=None, weights=None, project=None, cache=None):
        """Consume gate values and their adjoints inside the LayerNorm kernel."""
        reverse = dn is not None
        n, d = sa.shape
        if reverse and cache is not None:
            z, x = cache
            src, dst = src.contiguous(), dst.contiguous()
        else:
            buffers = None if cache is None else (None, *cache)
            z, x, src, dst = self._run(angles, src, dst, None, reverse or cache is not None,
                                       out=buffers, project_only=True)
        args = (src, dst, sa, ta, so, to)
        if reverse:
            packed = x.new_empty((n, 4*d))
            args += (dso, dto, packed)
            tail_out = torch.empty_like(x)
        else:
            args += (angles, scale)
            tail_out = out
        _tail[(n,)](x, self.bias2, self.cn.weight, self.cn.bias, self.gn.weight,
                    self.gn.bias, dn, tail_out, n, self.cn.eps, d, reverse, True,
                    args, self.stats, num_warps=1)
        if reverse:
            if self.db is None:
                self.db = torch.zeros_like(self.b)
            if self.grad_mode in ('scatter_grad', 'gate_grad'):
                self.grad_kernel(tail_out, self.w2, z, src, dst, src[:0],
                                 self.db, self.db, packed, [], self.cn.eps)
            else:
                grad = torch.bmm(tail_out, self.w2)
                _combine_vjp[(n,)](z, grad, src, dst, None, self.db, None, packed,
                                   n, d, False, True, num_warps=2)
            # One projection of [dz, ds, dt] replaces three angle GEMMs.
            if project is None:
                torch.mm(packed, weights, out=out)
                out.addcmul_(dn, scale)
            else:
                project(packed, weights, dn, scale, out)

    @torch.no_grad()
    def finish(self):
        if self.db is None:
            return (self.b.new_zeros((len(self.b), self.d)),
                    self.h.new_zeros((len(self.h), self.d)) if self.refine else None)
        return self.db @ self.wb, self.dh @ self.wh if self.refine else None
