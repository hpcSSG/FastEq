"""Frozen CHGNet 0.3.0 E/F/S. The official graph builder and readout stay intact."""
import math
import torch
from torch.autograd.function import once_differentiable
from chgnet.model.model import BatchedGraph
from chg_ops import bond_conv, angle_update
from atom_ops import atom_conv


class _Angular(torch.autograd.Function):
    """Bound the Fourier basis workspace. Its frequencies are learned."""
    @staticmethod
    def forward(ctx, left, right, freq, weight, tile):
        ctx.tile = tile
        ctx.save_for_backward(left, right, freq, weight)
        out = left.new_empty((len(left), weight.size(0)))
        for start in range(0, len(left), tile):
            r = slice(start, start + tile)
            c = (left[r] * right[r]).sum(-1, keepdim=True) * (1 - 1e-6)
            x = c.acos() * freq
            basis = torch.cat((torch.full_like(c, 1 / math.sqrt(2)), x.sin(), x.cos()), 1)
            torch.mm(basis / math.sqrt(math.pi), weight.t(), out=out[r])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        left, right, freq, weight = ctx.saved_tensors
        dl, dr = torch.empty_like(left), torch.empty_like(right)
        for start in range(0, len(left), ctx.tile):
            r = slice(start, start + ctx.tile)
            c = (left[r] * right[r]).sum(-1, keepdim=True) * (1 - 1e-6)
            x = c.acos() * freq
            ds, dc = ((grad[r] @ weight)[:, 1:] / math.sqrt(math.pi)).chunk(2, 1)
            da = ((ds * x.cos() - dc * x.sin()) * freq).sum(1, keepdim=True)
            dot_grad = -da * torch.rsqrt(1 - c.square()) * (1 - 1e-6)
            dl[r] = dot_grad * right[r]
            dr[r] = dot_grad * left[r]
        return dl, dr, None, None, None


def _compact(graph):
    # Every inactive bond receives exactly a zero update for the bias-free
    # residual layers of this checkpoint. Keep those rows in the atom graph.
    ids, inv = torch.unique(graph[:, 1:], sorted=True, return_inverse=True)
    return ids.long(), torch.cat((graph[:, :1], inv), 1).contiguous()


def stream_efs(model, graphs, variant='stream', tile=65536):
    """joint = one EFS VJP, triples = tiled three-body updates, stream = both graphs.

    cached uses the same schedule as stream and retains extra intermediate
    activations for backward. Requires eval mode, fixed FP32 weights and a
    CHGNet 0.3.0 graph. Only first-order energy derivatives are returned.
    """
    if variant not in ('joint', 'triples', 'stream', 'cached') or tile < 1:
        raise ValueError('Unsupported configuration')
    if (model.training or not torch.is_grad_enabled() or torch.is_autocast_enabled()
            or not model.mlp_first or not model.is_intensive
            or any(p.requires_grad for p in model.parameters())
            or model.bond_embedding.weight.dtype != torch.float32):
        raise ValueError('Expected a frozen 0.3.0 FP32 eval model with autograd enabled')
    packed = variant != 'joint'
    full = variant in ('stream', 'cached')
    cached = variant == 'cached'
    reference = model.composition_model(graphs)

    def angular(left, right):
        return _Angular.apply(left, right, model.angle_basis_expansion.fourier_expansion.frequencies,
                              model.angle_embedding.weight, tile)

    g = BatchedGraph.from_graphs(graphs, bond_basis_expansion=model.bond_basis_expansion,
                                 angle_basis_expansion=angular if packed else model.angle_basis_expansion,
                                 compute_stress=True)
    count = torch.bincount(g.atom_owners)
    h = model.atom_embedding(g.atomic_numbers - 1)
    b = model.bond_embedding(g.bond_bases_ag)
    wa, wb = model.bond_weights_ag(g.bond_bases_ag), model.bond_weights_bg(g.bond_bases_bg)
    has_angle = bool(len(g.angle_bases))
    if has_angle:
        a = g.angle_bases if packed else model.angle_embedding(g.angle_bases)
        graph = g.batched_bond_graph
        if packed:
            ids, graph = _compact(graph)
            wb = wb.index_select(0, ids)

    for i, layer in enumerate(model.atom_conv_layers):
        args = (h, b, wa, g.batched_atom_graph, g.directed2undirected)
        h = atom_conv(layer, *args, tile, cached) if full else layer(*args)
        if i >= len(model.bond_conv_layers) or not has_angle:
            continue
        bond, angle = model.bond_conv_layers[i], model.angle_layers[i]
        if not packed:
            b = bond(h, b, wb, a, graph)
            a = angle(h, b, a, graph)
            continue
        if (not bond.resnet or bond.bond_norm is not None or not bond.use_mlp_out
                or len(bond.mlp_out.layers) != 2 or bond.mlp_out.layers[-1].bias is not None):
            raise ValueError('Compact graph requires a bias-free output and bond residual')
        active = bond_conv(bond, h, b.index_select(0, ids), wb, a, graph, tile, cached)
        b = b.index_copy(0, ids, active)
        # All active bonds must be reduced before updating angles. The last
        # angle output has no consumer in the final atom-only readout.
        if i + 1 < len(model.bond_conv_layers):
            a = angle_update(angle, h, active, a, graph, tile, cached)

    energy = model.pooling(model.mlp(model.readout_norm(h)), g.atom_owners).view(-1)
    grad = torch.autograd.grad(energy.sum(), (*g.atom_positions, *g.strains),
                               create_graph=False, retain_graph=False)
    k = len(graphs)
    return dict(e=energy.detach() / count + reference, f=[-v for v in grad[:k]],
                s=[s * scale for s, scale in zip(grad[k:], 1 / g.volumes * 160.21766208, strict=True)],
                atoms_per_graph=count)
