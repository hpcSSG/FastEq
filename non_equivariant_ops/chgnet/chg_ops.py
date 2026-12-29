"""Tiled CHGNet 0.3.0 BondConv and AngleUpdate, frozen one-derivative inference.

The common first linear map operates on [bond_i, bond_j, angle, atom].
Project the two bond roles and the central atom once per sweep. In reverse,
sum their gradients in projection space before applying transposed weights.
A graph row is [central atom, recipient bond, other bond], in arbitrary order.
"""

from weakref import WeakKeyDictionary

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _sum_roles(Z, B, H, Bias, row, i, j, h, col, D: tl.constexpr):
        z = tl.load(B + i * (4 * D) + col)
        z += tl.load(B + j * (4 * D) + 2 * D + col)
        z += tl.load(Z + row * (2 * D) + col)
        z += tl.load(H + h * (2 * D) + col)
        return z + tl.load(Bias + col)


    @triton.jit
    def _scatter_roles(DZ, DB, DH, row, i, j, h, col, grad, D: tl.constexpr):
        tl.store(DZ + row * (2 * D) + col, grad)
        tl.atomic_add(DB + i * (4 * D) + col, grad, sem='relaxed')
        tl.atomic_add(DB + j * (4 * D) + 2 * D + col, grad, sem='relaxed')
        tl.atomic_add(DH + h * (2 * D) + col, grad, sem='relaxed')


    @triton.jit
    def _hidden(Z, B, H, Bias, Graph, X, DZ, DB, DH, n,
                D: tl.constexpr, SAVE: tl.constexpr, REVERSE: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, 2 * D)
        h = tl.load(Graph + row * 3)
        i = tl.load(Graph + row * 3 + 1)
        j = tl.load(Graph + row * 3 + 2)
        # First projection is [n, 2D], the second GEMM expects [2, n, D].
        hold = row * (2 * D) + col
        k = ((col // D) * n + row) * D + col % D
        if REVERSE:
            x = tl.load(Z + hold)
            s = tl.sigmoid(x)
            dz = tl.load(X + k) * s * (1.0 + x * (1.0 - s))
            _scatter_roles(DZ, DB, DH, row, i, j, h, col, dz, D)
        else:
            x = _sum_roles(Z, B, H, Bias, row, i, j, h, col, D)
            if SAVE:
                tl.store(Z + hold, x)
            tl.store(X + k, x * tl.sigmoid(x))


    @triton.jit
    def _gate(X, B, H, Bias, Graph, CW, CB, GW, GB, W, Out, DY, DW, DB, DH,
              n, eps, D: tl.constexpr, BOND: tl.constexpr,
              REVERSE: tl.constexpr, CACHED: tl.constexpr):
        # One warp per triple. One row of each LayerNorm is fully local.
        row = tl.program_id(0)
        col = tl.arange(0, D)
        k = row * D + col
        h = tl.load(Graph + row * 3)
        i = tl.load(Graph + row * 3 + 1)
        j = tl.load(Graph + row * 3 + 2)
        if BOND:
            c = tl.load(X + k) + tl.load(Bias + col)
            g = tl.load(X + n * D + k) + tl.load(Bias + D + col)
        else:
            # AngleUpdate has no hidden layer. The gate consumes first
            # projections directly, or reads cached sums in the reverse pass.
            offset = row * 2 * D + col
            if REVERSE and CACHED:
                c = tl.load(X + offset)
                g = tl.load(X + offset + D)
            else:
                c = _sum_roles(X, B, H, Bias, row, i, j, h, col, D)
                g = _sum_roles(X, B, H, Bias, row, i, j, h, col + D, D)
                if CACHED:
                    tl.store(X + offset, c)
                    tl.store(X + offset + D, g)
        c -= tl.sum(c, 0) / D
        g -= tl.sum(g, 0) / D
        rc = tl.rsqrt(tl.sum(c * c, 0) / D + eps)
        rg = tl.rsqrt(tl.sum(g * g, 0) / D + eps)
        uc, ug = c * rc, g * rg
        wc, wg = tl.load(CW + col), tl.load(GW + col)
        core = uc * wc + tl.load(CB + col)
        gate = ug * wg + tl.load(GB + col)
        sc, sg = tl.sigmoid(core), tl.sigmoid(gate)
        value = core * sc * sg
        if BOND:
            left, right = i * D + col, j * D + col
            wi, wj = tl.load(W + left), tl.load(W + right)
            if REVERSE:
                grad = tl.load(DY + left)
                tl.atomic_add(DW + left, (grad * wj) * value, sem='relaxed')
                tl.atomic_add(DW + right, grad * (value * wi), sem='relaxed')
                dy = (grad * wj) * wi
            else:
                tl.atomic_add(Out + left, (value * wi) * wj, sem='relaxed')
        else:
            if REVERSE:
                dy = tl.load(DY + k)
            else:
                tl.store(Out + k, value + tl.load(W + k))
        if REVERSE:
            dc = dy * sg * sc * (1.0 + core * (1.0 - sc)) * wc
            dg = dy * core * sc * sg * (1.0 - sg) * wg
            dc = (dc - (tl.sum(dc, 0) + uc * tl.sum(dc * uc, 0)) / D) * rc
            dg = (dg - (tl.sum(dg, 0) + ug * tl.sum(dg * ug, 0)) / D) * rg
            if BOND:
                tl.store(Out + k, dc)
                tl.store(Out + n * D + k, dg)
            else:
                _scatter_roles(Out, DB, DH, row, i, j, h, col, dc, D)
                _scatter_roles(Out, DB, DH, row, i, j, h, col + D, dg, D)


_D = 64
_packed = WeakKeyDictionary()


class _Pack:
    def __init__(self, layer, bond):
        m = layer.twoBody_bond
        c, g = m.mlp_core.layers, m.mlp_gate.layers
        if (m.training or any(p.requires_grad for p in m.parameters())
                or not isinstance(m.activation, nn.SiLU) or not isinstance(m.sigmoid, nn.Sigmoid)
                or not isinstance(m.bn1, nn.LayerNorm) or not isinstance(m.bn2, nn.LayerNorm)
                or m.bn1.eps != m.bn2.eps):
            raise ValueError('Expected frozen CHGNet 0.3.0 SiLU/LayerNorm GatedMLP in eval mode')
        self.bond, self.eps = bond, m.bn1.eps
        self.norm = m.bn1.weight, m.bn1.bias, m.bn2.weight, m.bn2.bias
        for seq in (c, g):
            if (len(seq) != (4 if bond else 2) or not isinstance(seq[-2], nn.Dropout)
                    or not isinstance(seq[-1], nn.Linear)
                    or (bond and not isinstance(seq[1], nn.SiLU))
                    or seq[0 if bond else 1].weight.shape != (_D, 4 * _D)
                    or (bond and seq[3].weight.shape != (_D, _D))):
                raise ValueError('Expected 64-wide CHGNet BondConv/AngleUpdate')
        first = 0 if bond else 1
        def role(i):
            block = slice(i * _D, (i + 1) * _D)
            return torch.cat((c[first].weight[:, block], g[first].weight[:, block]))
        self.wb = torch.cat((role(0), role(1)))
        self.wa, self.wh = role(2), role(3)
        self.bias = torch.cat((c[first].bias, g[first].bias))
        if bond:
            self.w2 = torch.stack((c[3].weight, g[3].weight))
            self.bias2 = torch.cat((c[3].bias, g[3].bias))


def _weights(layer, bond):
    # The benchmark freezes weights. Repack after a reload or a device move.
    key = tuple((id(p), p.device, p.dtype, p._version) for p in layer.twoBody_bond.parameters())
    item = _packed.get(layer)
    if item is None or item[0] != key:
        item = _packed[layer] = (key, _Pack(layer, bond))
    return item[1]


def _first(p, b, h, angle, graph, save):
    z = F.linear(angle, p.wa)
    if not p.bond:
        return z, z
    n = len(graph)
    hidden = z.new_empty((2, n, _D))
    _hidden[(n,)](z, b, h, p.bias, graph, hidden, None, None, None, n,
                  _D, save, False, num_warps=1)
    return z, torch.bmm(hidden, p.w2.transpose(1, 2))


def _tiles(n, tile):
    for start in range(0, n, tile):
        yield slice(start, min(start + tile, n))


class _Triples(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, atom, bond, weight, angle, graph, tile, cached):
        b = F.linear(bond, p.wb)
        h = F.linear(atom, p.wh)
        out = torch.zeros_like(bond) if p.bond else torch.empty_like(angle)
        saved = []
        for rows in _tiles(len(graph), tile):
            r, a = graph[rows], angle[rows]
            z, x = _first(p, b, h, a, r, cached)
            _gate[(len(r),)](x, b, h, p.bias2 if p.bond else p.bias, r, *p.norm,
                             weight if p.bond else a, out if p.bond else out[rows],
                             None, None, None, None, len(r), p.eps,
                             _D, p.bond, False, cached, num_warps=1)
            if cached:
                saved.append(z)
                if p.bond:
                    saved.append(x)
            del z, x
        ctx.options = p, tile, cached, len(atom), len(bond)
        ctx.save_for_backward(graph, weight, *(saved if cached else (atom, bond, angle)))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        p, tile, cached, na, nb = ctx.options
        graph, weight, *saved = ctx.saved_tensors
        grad = grad.contiguous()
        if cached:
            states = iter(saved)
            b = h = None
        else:
            atom, bond, angle = saved
            b, h = F.linear(bond, p.wb), F.linear(atom, p.wh)
        db, dh = grad.new_zeros((nb, 4 * _D)), grad.new_zeros((na, 2 * _D))
        da = grad.new_empty((len(graph), _D))
        dw = torch.zeros_like(weight) if p.bond else None
        for rows in _tiles(len(graph), tile):
            r = graph[rows]
            n = len(r)
            if cached:
                z = next(states)
                x = next(states) if p.bond else z
            else:
                z, x = _first(p, b, h, angle[rows], r, True)
            dx = torch.empty_like(x)
            _gate[(n,)](x, b, h, p.bias2 if p.bond else p.bias, r, *p.norm,
                         weight, dx, grad if p.bond else grad[rows], dw, db, dh,
                         n, p.eps, _D, p.bond, True, cached, num_warps=1)
            if p.bond:
                hidden_grad = torch.bmm(dx, p.w2)
                dz = torch.empty_like(z)
                _hidden[(n,)](z, None, None, None, r, hidden_grad, dz, db, dh, n,
                              _D, False, True, num_warps=1)
                torch.mm(dz, p.wa, out=da[rows])
                del hidden_grad, dz
            else:
                torch.addmm(grad[rows], dx, p.wa, out=da[rows])
            del z, x, dx
        return None, dh @ p.wh, db @ p.wb, dw, da, None, None, None


def _torch_split(p, atom, bond, weight, angle, graph, tile):
    """Differentiable CPU reference for the projection split and graph layout."""
    b, h = F.linear(bond, p.wb), F.linear(atom, p.wh)
    out = torch.zeros_like(bond) if p.bond else torch.empty_like(angle)
    cw, cb, gw, gb = p.norm
    for rows in _tiles(len(graph), tile):
        k, i, j = graph[rows].unbind(1)
        z = b[i, :2*_D] + b[j, 2*_D:] + F.linear(angle[rows], p.wa) + h[k] + p.bias
        if p.bond:
            hidden = F.silu(z.view(-1, 2, _D)).transpose(0, 1)
            x = torch.bmm(hidden, p.w2.transpose(1, 2)) + p.bias2.view(2, 1, _D)
            c, g = x.unbind(0)
        else:
            c, g = z.chunk(2, dim=1)
        value = F.silu(F.layer_norm(c, (_D,), cw, cb, p.eps))
        value = value * torch.sigmoid(F.layer_norm(g, (_D,), gw, gb, p.eps))
        if p.bond:
            out.index_add_(0, i, value * weight[i] * weight[j])
        else:
            out[rows] = value + angle[rows]
    return out


def _run(layer, atom, bond, weight, angle, graph, tile, cached):
    if tile < 1 or graph.shape != (len(angle), 3) or graph.dtype not in (torch.int32, torch.int64):
        raise ValueError('Expected positive tile and integer [T,3] bond graph')
    if layer.training or (weight is None and not layer.resnet):
        raise ValueError('Expected frozen CHGNet 0.3.0 with angle residual')
    p = _weights(layer, weight is not None)
    features = (atom, bond, angle) if weight is None else (atom, bond, angle, weight)
    if (any(x.ndim != 2 or x.size(1) != _D or x.device != graph.device for x in features)
            or (p.bond and weight.shape != bond.shape)):
        raise ValueError('Expected 64-wide features on the graph device')
    if not graph.is_cuda:
        return _torch_split(p, atom, bond, weight, angle, graph, tile)
    if triton is None or any(x.dtype != torch.float32 for x in features) or torch.is_autocast_enabled():
        raise ValueError('The CUDA triple path requires Triton and FP32')
    return _Triples.apply(p, atom, bond.contiguous(), weight.contiguous() if p.bond else None,
                          angle.contiguous(), graph.contiguous(), tile, cached)


def bond_conv(layer, atom_feas, bond_feas, bond_weights, angle_feas, bond_graph, tile, cached=False):
    """Finish aggregation across every tile before the residual and output MLP."""
    out = _run(layer, atom_feas, bond_feas, bond_weights, angle_feas, bond_graph, tile, cached)
    if layer.use_mlp_out:
        out = layer.mlp_out(out)
    if layer.resnet:
        out = out + bond_feas
    return layer.bond_norm(out) if layer.bond_norm is not None else out


def angle_update(layer, atom_feas, bond_feas, angle_feas, bond_graph, tile, cached=False):
    """Use the just-updated bond table and the old angle table."""
    out = _run(layer, atom_feas, bond_feas, None, angle_feas, bond_graph, tile, cached)
    return layer.angle_norm(out) if layer.angle_norm is not None else out
