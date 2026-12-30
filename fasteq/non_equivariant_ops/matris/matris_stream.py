"""Bounded-size line-graph workspaces for frozen MatRIS potentials.

Keep both attention probability tensors for the backward pass. Only the
tile-local feature transforms are replayed. The global softmax groups are
undirected bond IDs, not center atoms or tiles. See README.md.
"""

from functools import partial

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from matris.model.functions import linear, scale_res


def _tiles(n, size):
    for first in range(0, n, size):
        yield slice(first, min(first + size, n))


def _mlp(module, x, opts):
    if isinstance(module, nn.Sequential):
        return module[1](module[0](x, **opts))
    return module(x, **opts)


def _leaf(x):
    # Local independent inputs avoid a graph-sized gather backward per tile.
    return x.detach().requires_grad_(True)


def _embed(module, vectors, fast):
    # Invoke MatRIS' own basis (including its learned frequencies and acos guard)
    # on a small local graph containing only the two directions of each angle.
    k = vectors.shape[0] // 2
    ids = torch.arange(k, device=vectors.device)
    graph = dict(unit_edge_vectors=vectors,
                 line_graph_dict=dict(target_DE_index=ids, source_DE_index=ids + k))
    return module(graph, fast=fast)


class _Embed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, module, size, fast, vectors, target, source):
        ctx.params = module, size, fast
        ctx.save_for_backward(vectors, target, source)
        out = vectors.new_empty((len(target), module.angle_embedding.out_features))
        for tile in _tiles(len(target), size):
            ids = torch.cat((target[tile], source[tile]))
            out[tile] = _embed(module, vectors.index_select(0, ids), fast)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        module, size, fast = ctx.params
        vectors, target, source = ctx.saved_tensors
        dv = torch.zeros_like(vectors)
        for tile in _tiles(len(target), size):
            ids = torch.cat((target[tile], source[tile]))
            v = _leaf(vectors.index_select(0, ids))
            with torch.enable_grad():
                out = _embed(module, v, fast)
            dv.index_add_(0, ids, torch.autograd.grad(out, v, grad[tile])[0])
        return None, None, None, dv, None, None


def _normalize_in_place(projection, angles, index, num_bonds, size, opts):
    """Use the final probability buffer as scratch for logits then exponentials."""
    alpha = torch.empty_like(angles)
    maximum = angles.new_full((num_bonds, angles.shape[1]), -torch.inf)
    for tile in _tiles(len(angles), size):
        scores = linear(angles[tile], projection.weight, projection.bias, **opts)
        alpha[tile].copy_(scores)
        maximum.scatter_reduce_(0, index[tile, None].expand_as(scores), scores, 'amax')
    denominator = torch.zeros_like(maximum)
    for tile in _tiles(len(angles), size):
        rows = index[tile]
        alpha[tile].sub_(maximum.index_select(0, rows)).exp_()
        denominator.index_add_(0, rows, alpha[tile])
    for tile in _tiles(len(angles), size):
        alpha[tile].div_(denominator.index_select(0, index[tile]))
    return alpha


def _message_input(angles, bonds, src, dst, atoms=None):
    parts = [angles]
    if atoms is not None:
        parts.append(atoms)
    parts.extend((bonds.index_select(0, dst), bonds.index_select(0, src)))
    return torch.cat(parts, dim=1)


class _Attention(torch.autograd.Function):
    """Tiled messages, global per-channel source and target softmax."""

    @staticmethod
    def forward(ctx, layer, size, opts, bonds, angles, source, target):
        sa = _normalize_in_place(layer.source_weight_linear, angles, source, len(bonds), size, opts)
        ta = _normalize_in_place(layer.target_weight_linear, angles, target, len(bonds), size, opts)
        so = angles.new_zeros((len(bonds), angles.shape[1]))
        to = torch.zeros_like(so)
        next_angles = torch.empty_like(angles)
        for tile in _tiles(len(angles), size):
            s, t = source[tile], target[tile]
            x = _message_input(angles[tile], bonds, s, t)
            value = _mlp(layer.edge_nonlinear_update, x, opts)
            so.index_add_(0, s, sa[tile] * value)
            to.index_add_(0, t, ta[tile] * value)
            next_angles[tile] = scale_res(value, angles[tile], layer.edge_res_weight,
                                          fast=opts['fast'])
        ctx.params = layer, size, opts
        ctx.save_for_backward(bonds, angles, source, target, sa, ta, so, to)
        return so, to, next_angles

    @staticmethod
    @once_differentiable
    def backward(ctx, dso, dto, dnext):
        layer, size, opts = ctx.params
        bonds, angles, source, target, sa, ta, so, to = ctx.saved_tensors
        db = torch.zeros_like(bonds)
        da = torch.empty_like(angles)
        for tile in _tiles(len(angles), size):
            s, t = source[tile], target[tile]
            x = _leaf(_message_input(angles[tile], bonds, s, t))
            with torch.enable_grad():
                value = _mlp(layer.edge_nonlinear_update, x, opts)
            # For each direction, dlogit = alpha * dout * (value - pooled).
            # The linear VJP needs only its weight. No scores or probabilities
            # are recomputed here, even when one group spans many tiles.
            gs = sa[tile] * dso.index_select(0, s)
            gt = ta[tile] * dto.index_select(0, t)
            ds = gs * (value - so.index_select(0, s))
            dt = gt * (value - to.index_select(0, t))
            dx, = torch.autograd.grad(value, x, gs + gt + dnext[tile])
            a, bt, bs = dx.split([angles.size(1), bonds.size(1), bonds.size(1)], dim=-1)
            db.index_add_(0, t, bt)
            db.index_add_(0, s, bs)
            da[tile] = (a + dnext[tile] * layer.edge_res_weight
                        + linear(ds, layer.source_weight_linear.weight.t(), **opts)
                        + linear(dt, layer.target_weight_linear.weight.t(), **opts))
        return None, None, None, db, da, None, None


class _Refinement(torch.autograd.Function):
    """Only the bond reduction uses envelopes. The angle FFN takes raw messages."""

    @staticmethod
    def forward(ctx, layer, size, opts, keep_angles, atoms, bonds, angles, env,
                centers, source, target):
        out = angles.new_zeros((len(bonds), angles.shape[1]))
        next_angles = torch.empty_like(angles) if keep_angles else None
        for tile in _tiles(len(angles), size):
            s, t = source[tile], target[tile]
            x = _message_input(angles[tile], bonds, s, t, atoms.index_select(0, centers[tile]))
            msg = _mlp(layer.edge_nonlinear_update, x, opts)
            weight = env.index_select(0, s) * env.index_select(0, t)
            out.index_add_(0, t, msg * weight)
            if keep_angles:
                next_angles[tile] = scale_res(layer.edge_FFN(msg, **opts), angles[tile],
                                              layer.edge_res_weight, fast=opts['fast'])
        ctx.params = layer, size, opts
        ctx.save_for_backward(atoms, bonds, angles, env, centers, source, target)
        return out, next_angles

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dnext):
        layer, size, opts = ctx.params
        atoms, bonds, angles, env, centers, source, target = ctx.saved_tensors
        dh, db, de = (torch.zeros_like(v) for v in (atoms, bonds, env))
        da = torch.empty_like(angles)
        for tile in _tiles(len(angles), size):
            c, s, t = centers[tile], source[tile], target[tile]
            x = _leaf(_message_input(angles[tile], bonds, s, t, atoms.index_select(0, c)))
            with torch.enable_grad():
                msg = _mlp(layer.edge_nonlinear_update, x, opts)
                if dnext is not None:
                    updated = layer.edge_FFN(msg, **opts)
            es, et = env.index_select(0, s), env.index_select(0, t)
            g = dout.index_select(0, t)
            de.index_add_(0, s, (g * msg) * et)
            de.index_add_(0, t, (g * msg) * es)
            dm = g * (es * et)
            if dnext is not None:
                dx, = torch.autograd.grad((msg, updated), x, (dm, dnext[tile]))
            else:
                dx, = torch.autograd.grad(msg, x, dm)
            a, h, bt, bs = dx.split([angles.size(1), atoms.size(1), bonds.size(1),
                                     bonds.size(1)], dim=-1)
            da[tile] = a if dnext is None else a + dnext[tile] * layer.edge_res_weight
            dh.index_add_(0, c, h)
            db.index_add_(0, t, bt)
            db.index_add_(0, s, bs)
        return None, None, None, None, dh, db, da, de, None, None, None


def _bond_embedding(edge, graph, active):
    # MatRIS creates two directed copies of each bond, then averages their
    # identical pointwise transforms. Evaluate that transform just once.
    r = graph['edge_lengths'].index_select(0, graph['undirected2directed'])
    pair = edge.pairwise_rbf_expansion(r, fast=True)
    radial = edge.threebody_rbf_expansion(
        r if active is None else r.index_select(0, active), fast=True)
    weight = edge.edge_linear2.weight @ edge.edge_linear1.weight
    bonds = edge.swish_layer(edge.edge_init_norm(nn.functional.linear(pair, weight)))
    return bonds, pair, radial


def _angle_embedding(module, vectors, indices):
    left = vectors.index_select(0, indices['target_DE_index'])
    right = vectors.index_select(0, indices['source_DE_index'])
    cosine = (left * right).sum(1)
    basis = module.expansion(torch.acos(cosine * (1 - 1e-6)))
    weight = module.swish_layer.linear.weight @ module.angle_embedding.weight
    return module.swish_layer.act(nn.functional.linear(basis, weight))


def _stream_core(model, size, batch_graph, tf32=False, *, fast=False,
                 training=False, activation_checkpoint=False, operators=None,
                 compiled_ops=None, fold=False, bond_plan=None):
    if training or model.training or activation_checkpoint:
        raise ValueError('Streamed MatRIS needs eval mode and activation_checkpoint=False')
    opts = dict(fast=fast, training=False, tf32=tf32)
    line = batch_graph['line_graph_dict']
    src, dst = line['source_index'], line['target_index']
    attention, refinement = ((_Attention.apply, _Refinement.apply)
                             if operators is None else operators)
    h = (model.atom_embedding(batch_graph['atomic_numbers'] - 1) if bond_plan is None
         else bond_plan.table.index_select(0, batch_graph['atom_graph_dict']['four'][4]))
    vectors = batch_graph['unit_edge_vectors']
    active = line.get('active')
    if fold:
        bonds, pair, radial = _bond_embedding(model.edge_embedding, batch_graph, active)
    else:
        bonds, weights = model.edge_embedding(graphs=batch_graph, fast=fast)
        pair, radial = weights['atom graph'], weights['line graph']
        if active is not None:
            radial = radial.index_select(0, active)
    if fold:
        angles = _angle_embedding(model.three_body_embedding, vectors, line.get('unique_pairs', line))
    elif 'unique_pairs' in line:
        # Native autograd saves the embedding intermediates for its VJP.
        # Restore directed rows before any direction-dependent operation.
        angles = model.three_body_embedding(
            dict(unit_edge_vectors=vectors, line_graph_dict=line['unique_pairs']), fast=fast)
    elif compiled_ops is None:
        angles = _Embed.apply(model.three_body_embedding, size, fast, vectors,
                              line['target_DE_index'], line['source_DE_index'])
    else:
        angles = compiled_ops(-1, vectors, line['target_DE_index'], line['source_DE_index'])[0]
    if 'unique_pairs' in line:
        angles = angles.index_select(0, line['angle_inverse'])
    atom_args = dict(graph=batch_graph['atom_graph_dict'],
                     directed2undirected=batch_graph['directed2undirected'], **opts)
    for i, block in enumerate(model.interaction_block):
        attn = block.attn_block_line_graph
        if compiled_ops is None:
            so, to, angles = attention(attn, size, opts, bonds, angles, src, dst)
        else:
            sl, tl = line['softmax_layout']
            b = bonds if active is None else bonds.index_select(0, active)
            so, to, angles = compiled_ops(2*i, b, angles, src, dst, *sl, *tl)
            if active is not None:
                so = torch.zeros_like(bonds).index_copy_(0, active, so)
                to = torch.zeros_like(bonds).index_copy_(0, active, to)
        fused = torch.cat((bonds, to, so), dim=1)
        bonds = scale_res(_mlp(attn.node_nonlinear_update, fused, opts), bonds,
                          attn.node_res_weight, fast=fast)

        # MatRIS needs all updated bonds before atom attention, and all updated
        # atoms before line refinement. Neither step can be moved inside a tile.
        atom_attn, atom_refine = ((block.attn_block_atom_graph, block.refine_block_atom_graph)
                                  if bond_plan is None else bond_plan.layers[i])
        h, bonds = atom_attn(node_feat=h, edge_feat=bonds, **atom_args)
        refine = block.refine_block_line_graph
        env = linear(radial, refine.learnable_envelope.weight,
                     refine.learnable_envelope.bias, **opts)
        keep = i + 1 < len(model.interaction_block)
        if compiled_ops is None:
            reduced, angles = refinement(refine, size, opts, keep, h, bonds, angles, env,
                                         line['atom_list'], src, dst)
        else:
            b = bonds if active is None else bonds.index_select(0, active)
            result = compiled_ops(2*i+1, h, b, angles, env, line['atom_list'], src, dst)
            reduced, angles = result[0], result[1] if keep else None
            if active is not None:
                reduced = torch.zeros_like(bonds).index_copy_(0, active, reduced)
        bonds = scale_res(refine.node_FFN(reduced, **opts), bonds,
                          refine.node_res_weight, fast=fast)
        h, bonds = atom_refine(
            node_feat=h, edge_feat=bonds, smooth_weight=pair, **atom_args)
    h = model.readout_norm(h)
    energy = model.energy_head(batch_graph=batch_graph, node_feat=h, fast=fast, training=False)
    return h, bonds, energy


def _inference_only(model, args, kwargs):
    training = args[2] if len(args) > 2 else kwargs.get('is_training', False)
    if model.training or training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Streamed MatRIS requires a frozen model in eval mode')
    if kwargs.get('activation_checkpoint', False):
        raise ValueError('Disable activation_checkpoint to retain both attention probabilities')


def enable_streaming(model, tile_size=8192):
    """Opt in on one frozen MatRIS instance. Keep original graph and E/F/S code.

    The scheduler remains eager, including on CUDA, to avoid a compiler graph
    unrolled for every tile count. Fast mode still dispatches native CUDA ops.
    """
    if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError('tile_size must be a positive integer')
    _inference_only(model, (), {})
    if not hasattr(model, '_compiled_forward') or not hasattr(model, 'forward_core'):
        raise TypeError('Expected MatRIS with forward_core and _compiled_forward (bd6307b)')
    if (model.charge_spin_embedding is not None or len(model.long_range_layers)
            or any(block.smooth_attention for block in model.interaction_block)):
        raise NotImplementedError('Streaming supports standard short-range MatRIS without '
                                  'smooth_attention or charge/spin conditioning')
    if not hasattr(model, '_stream_original'):
        hook = model.register_forward_pre_hook(_inference_only, with_kwargs=True)
        model._stream_original = (model.forward_core, model._compiled_forward, hook)
    model.forward_core = partial(_stream_core, model, tile_size)
    model._compiled_forward = model.forward_core
    return model


def disable_streaming(model):
    """Restore the original dispatcher and any previously compiled forward."""
    if hasattr(model, '_stream_original'):
        model.forward_core, model._compiled_forward, hook = model._stream_original
        hook.remove()
        del model._stream_original
    return model
