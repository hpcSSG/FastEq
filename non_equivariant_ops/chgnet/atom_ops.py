"""Frozen CHGNet 0.3.0 AtomConv for the standalone CUDA benchmark.

Each atom has separate center and neighbor projections. Both directions of a
bond use the same projected bond. The two remaining linears use a batched
matrix multiplication over core and gate branches.
"""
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
    def _first(H, B, Edges, IDs, Z, Y, DH, DB, n, D: tl.constexpr,
               BWD: tl.constexpr, SAVE: tl.constexpr):
        # H columns are [center core, center gate, neighbor core, neighbor gate].
        i = tl.program_id(0)
        j = tl.arange(0, 2 * D)
        c = tl.load(Edges + 2 * i)
        a = tl.load(Edges + 2 * i + 1)
        b = tl.load(IDs + i)
        ci = c * (4 * D) + j
        ai = a * (4 * D) + 2 * D + j
        bi = b * (2 * D) + j
        zi = i * (2 * D) + j
        yi = ((j // D) * n + i) * D + j % D
        if BWD:
            z = tl.load(Z + zi)
            s = tl.sigmoid(z)
            dz = tl.load(Y + yi) * s * (1.0 + z * (1.0 - s))
            if DH is not None:
                tl.atomic_add(DH + ci, dz, sem='relaxed')
                tl.atomic_add(DH + ai, dz, sem='relaxed')
            tl.atomic_add(DB + bi, dz, sem='relaxed')
        else:
            z = tl.load(H + ci) + tl.load(B + bi) + tl.load(H + ai)
            if SAVE:
                tl.store(Z + zi, z)
            tl.store(Y + yi, z * tl.sigmoid(z))


    @triton.jit
    def _second(X, Bias, CW, CB, GW, GB, W, Edges, IDs, Out,
                DOut, DX, DW, eps, n, D: tl.constexpr, BWD: tl.constexpr):
        # One warp owns both normalizations of a directed edge.
        i = tl.program_id(0)
        j = tl.arange(0, D)
        k = i * D + j
        ck = tl.load(Edges + 2 * i) * D + j
        bk = tl.load(IDs + i) * D + j
        x = tl.load(X + k) + tl.load(Bias + j)
        y = tl.load(X + n * D + k) + tl.load(Bias + D + j)
        x -= tl.sum(x, 0) / D
        y -= tl.sum(y, 0) / D
        rx = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        ry = tl.rsqrt(tl.sum(y * y, 0) / D + eps)
        u = x * rx
        v = y * ry
        cw = tl.load(CW + j)
        gw = tl.load(GW + j)
        core = u * cw + tl.load(CB + j)
        gate = v * gw + tl.load(GB + j)
        sc = tl.sigmoid(core)
        sg = tl.sigmoid(gate)
        msg = core * sc * sg
        w = tl.load(W + bk)
        if BWD:
            df = tl.load(DOut + ck)
            if DW is not None:
                tl.atomic_add(DW + bk, df * msg, sem='relaxed')
            dm = df * w
            dc = dm * sg * sc * (1.0 + core * (1.0 - sc)) * cw
            dg = dm * msg * (1.0 - sg) * gw
            dx = (dc - (tl.sum(dc, 0) + u * tl.sum(dc * u, 0)) / D) * rx
            dy = (dg - (tl.sum(dg, 0) + v * tl.sum(dg * v, 0)) / D) * ry
            tl.store(DX + k, dx)
            tl.store(DX + n * D + k, dy)
        else:
            tl.atomic_add(Out + ck, msg * w, sem='relaxed')


@torch.no_grad()
def _pack(module):
    # No module weights change in the benchmark. Repack if a parameter has
    # been replaced, moved to a new device or updated in place.
    tag = tuple((id(p), p._version, p.device, p.dtype) for p in module.parameters())
    old = getattr(module, '_atom_packed', None)
    if old is not None and old[0] == tag:
        return old[1]
    c = module.mlp_core.layers
    g = module.mlp_gate.layers
    cn, gn = module.bn1, module.bn2
    if (module.training or any(p.requires_grad for p in module.parameters())
            or not isinstance(module.activation, nn.SiLU)
            or not isinstance(module.sigmoid, nn.Sigmoid)
            or not isinstance(cn, nn.LayerNorm) or not isinstance(gn, nn.LayerNorm)
            or cn.eps != gn.eps or cn.normalized_shape != (64,)
            or gn.normalized_shape != (64,)):
        raise ValueError('Expected a frozen CHGNet 0.3.0 SiLU/LayerNorm atom gate')
    for seq in (c, g):
        if (len(seq) != 4 or not isinstance(seq[1], nn.SiLU)
                or not isinstance(seq[2], nn.Dropout) or seq[0].weight.shape != (64, 192)
                or seq[3].weight.shape != (64, 64)
                or seq[0].bias is None or seq[3].bias is None):
            raise ValueError('Expected 192->64->64 gate branches')
    center, bonds, nbr = torch.cat((c[0].weight, g[0].weight)).chunk(3, dim=-1)
    packed = (torch.cat((center, nbr)), bonds.contiguous(),
              torch.cat((c[0].bias, g[0].bias)),
              torch.stack((c[3].weight, g[3].weight)),
              torch.cat((c[3].bias, g[3].bias)), cn.weight, cn.bias, gn.weight, gn.bias, cn.eps)
    module._atom_packed = tag, packed
    return packed


def _hidden(h, b, edges, ids, w2, save, cuda):
    n = len(ids)
    if cuda:
        z = h.new_empty((n, 128)) if save else None
        y = h.new_empty((2, n, 64))
        _first[(n,)](h, b, edges, ids, z, y, None, None, n, 64, False, save, num_warps=1)
    else:
        z = h[edges[:, 0], :128] + b[ids] + h[edges[:, 1], 128:]
        y = F.silu(z.view(n, 2, 64)).transpose(0, 1)
    return z, torch.bmm(y, w2.transpose(1, 2))


def _tail(packed, x, w, edges, ids, out, cuda, dout=None, dw=None):
    b2, cw, cb, gw, gb, eps = packed[4:]
    if cuda:
        dx = torch.empty_like(x) if dout is not None else None
        _second[(len(ids),)](x, b2, cw, cb, gw, gb, w, edges, ids, out, dout,
                             dx, dw, eps, len(ids), 64, dout is not None, num_warps=1)
        return dx
    x = x + b2.view(2, 1, 64)
    x = x - x.mean(-1, keepdim=True)
    r = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    u = x * r
    core = u[0] * cw + cb
    gate = torch.sigmoid(u[1] * gw + gb)
    msg = F.silu(core) * gate
    if dout is None:
        out.index_add_(0, edges[:, 0], msg * w[ids])
        return None
    df = dout[edges[:, 0]]
    if dw is not None:
        dw.index_add_(0, ids, df * msg)
    dm = df * w[ids]
    dc = torch.ops.aten.silu_backward(dm * gate, core) * cw
    dg = dm * msg * (1 - gate) * gw
    d = torch.stack((dc, dg))
    return (d - d.mean(-1, keepdim=True) - u * (u * d).mean(-1, keepdim=True)) * r


class _Messages(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, atoms, bonds, w, edges, ids, tile, cached):
        cuda = triton is not None and atoms.is_cuda and atoms.dtype == torch.float32
        ctx.info = packed, tile, cached, cuda
        wa, wb, bias, w2 = packed[:4]
        h, b = F.linear(atoms, wa), F.linear(bonds, wb, bias)
        out = torch.zeros_like(atoms)
        saved = []
        for i in range(0, len(ids), tile):
            e, u = edges[i:i+tile], ids[i:i+tile]
            z, x = _hidden(h, b, e, u, w2, cached, cuda)
            _tail(packed, x, w, e, u, out, cuda)
            if cached:
                saved.extend((z, x))
            del z, x
        ctx.save_for_backward(atoms, bonds, w, edges, ids, *saved)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        packed, tile, cached, cuda = ctx.info
        atoms, bonds, w, edges, ids, *saved = ctx.saved_tensors
        wa, wb, bias, w2 = packed[:4]
        dout = dout.contiguous()
        dh = atoms.new_zeros((len(atoms), 256)) if ctx.needs_input_grad[1] else None
        db = bonds.new_zeros((len(bonds), 128))
        dw = torch.zeros_like(w) if ctx.needs_input_grad[3] else None
        if not cached:
            h, b = F.linear(atoms, wa), F.linear(bonds, wb, bias)
        states = iter(saved)
        for i in range(0, len(ids), tile):
            e, u = edges[i:i+tile], ids[i:i+tile]
            if cached:
                z, x = next(states), next(states)
            else:
                z, x = _hidden(h, b, e, u, w2, True, cuda)
            dx = _tail(packed, x, w, e, u, None, cuda, dout, dw)
            dy = torch.bmm(dx, w2)
            if cuda:
                _first[(len(u),)](None, None, e, u, z, dy, dh, db, len(u), 64,
                                  True, False, num_warps=1)
            else:
                dz = torch.ops.aten.silu_backward(dy.transpose(0, 1).reshape(-1, 128), z)
                if dh is not None:
                    dh[:, :128].index_add_(0, e[:, 0], dz)
                    dh[:, 128:].index_add_(0, e[:, 1], dz)
                db.index_add_(0, u, dz)
            del z, x, dx, dy
        da = dh @ wa if dh is not None else None
        return None, da, db @ wb, dw, None, None, None, None


def atom_conv(layer, atom_feas, bond_feas, bond_weights, atom_graph, directed2undirected,
              tile, cached=False):
    """Apply the full frozen 64-wide AtomConv. Tile is in directed edges."""
    if (layer.training or tile < 1 or atom_feas.shape[1:] != (64,)
            or bond_feas.shape[1:] != (64,) or bond_weights.shape != bond_feas.shape
            or atom_graph.shape != (directed2undirected.numel(), 2)):
        raise ValueError('Expected eval mode, a positive tile and CHGNet 0.3.0 feature shapes')
    packed = _pack(layer.twoBody_atom)
    out = _Messages.apply(packed, atom_feas.contiguous(), bond_feas.contiguous(),
                          bond_weights.contiguous(), atom_graph.contiguous(),
                          directed2undirected.reshape(-1).contiguous(), tile, cached)
    if layer.use_mlp_out:
        out = layer.mlp_out(out)
    if layer.resnet:
        out = out + atom_feas
    if layer.atom_norm is not None:
        out = layer.atom_norm(out)
    return out
