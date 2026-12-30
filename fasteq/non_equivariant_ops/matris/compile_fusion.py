"""Opt-in Inductor compilation of a frozen MatRIS core with tiled CUDA operators.

The three-body loops remain bounded, opaque calls in the captured graph.
Backward consumes the exact probabilities and optional tile activations
produced by the corresponding forward. No per-call global activation cache.
"""
from itertools import count
from types import SimpleNamespace

import torch

import matris_stream as stream
from matris_fusion import _CudaAttention, _CudaRefinement, _CACHED, _SPEED, _SPLIT, enable_fusion

_ids = count()


class _State(SimpleNamespace):
    def save_for_backward(self, *values):
        self.saved_tensors = values


def _register(model, size, variant, prepack, derivative, stats):
    # The operator namespace is scoped to this frozen model. A layer is
    # identified by its position in the unrolled network, never a data value.
    layers = tuple(layer for block in model.interaction_block
                   for layer in (block.attn_block_line_graph, block.refine_block_line_graph))
    last = len(layers) - 1
    embed = model.three_body_embedding
    cached = variant in _CACHED
    options = dict(fast=True, tf32=False, training=False)
    # Inductor persists compiled graphs across processes. The order in which
    # instances are created cannot identify a cache layout or a final layer.
    packs = [None] * len(layers)
    if prepack:
        from split_mlp import FrozenPack
        packs = [FrozenPack(layer, bool(i % 2)) for i, layer in enumerate(layers)]
    if derivative:
        from cutlass_mlp import extension as mlp
        from cutlass_grad import extension as grad
        mlp(derivative=True)
        grad(first=False, derivative=True)
    flags = f'{int(prepack)}{int(derivative)}{int(stats)}'
    namespace = f'fasteq_matris_v3_{variant}_{flags}_{len(layers)}_{next(_ids)}'
    lib = torch.library.Library(namespace, 'DEF')
    lib.define('run(int slot, Tensor[] inputs) -> Tensor[]')
    lib.define('vjp(int slot, Tensor[] saved, Tensor[] gradients) -> Tensor[]')

    def run(slot, inputs):
        state = _State(pack=packs[slot], derivative=derivative)
        if slot == -1:
            return [stream._Embed.forward(state, embed, size, True, *inputs)]
        if stats:
            a = inputs[1 + slot % 2]
            state.stats = a.new_empty((len(a), 4))
        if slot % 2 == 0:
            b, a, s, t, sp, si, tp, ti = inputs
            values = _CudaAttention.forward(state, variant, ((sp, si), (tp, ti)),
                                            layers[slot], size, options, b, a, s, t)
            # The public results are followed by the two probability tensors
            # and the optional packed activation buffer.
            saved = state.saved_tensors
            result = [*values, saved[4], saved[5]]
        else:
            out, angles = _CudaRefinement.forward(state, variant, layers[slot], size, options,
                                                   slot != last, *inputs)
            result = [out] if slot == last else [out, angles]
        if cached:
            result.append(state.saved_tensors[-1])
        if stats:
            result.append(state.stats)
        return result

    def vjp(slot, saved, gradients):
        state = _State(variant=variant, pack=packs[slot], derivative=derivative)
        if slot == -1:
            state.params = embed, size, True
            state.saved_tensors = tuple(saved)
            return [stream._Embed.backward(state, gradients[0])[3]]
        state.params = layers[slot], size, options
        if stats:
            state.stats = saved.pop()
        if cached:
            saved[1 if slot % 2 == 0 else 2] = None
        state.saved_tensors = tuple(saved)
        if slot % 2 == 0:
            return list(_CudaAttention.backward(state, *gradients)[5:7])
        dn = None if slot == last else gradients[1]
        return list(_CudaRefinement.backward(state, gradients[0], dn)[5:9])

    def fake_run(slot, inputs):
        if slot == -1:
            return [inputs[0].new_empty((inputs[1].shape[0], 128))]
        if slot % 2 == 0:
            b, a = inputs[:2]
            result = [torch.empty_like(t) for t in (b, b, a, a, a)]
        else:
            b, a = inputs[1:3]
            result = [torch.empty_like(b)]
            if slot != last:
                result.append(torch.empty_like(a))
        if cached:
            width = 5
            if variant in _SPEED:
                width = 4 if slot % 2 == 0 else (5 if slot == last else 6)
            result.append(a.new_empty((a.size(0), width * a.size(1))))
        if stats:
            result.append(a.new_empty((a.size(0), 4)))
        return result

    def fake_vjp(slot, saved, gradients):
        if slot == -1:
            return [torch.empty_like(saved[0])]
        if slot % 2 == 0:
            return [torch.empty_like(saved[0]), torch.empty_like(saved[4])]
        return [torch.empty_like(saved[0]), torch.empty_like(saved[1]),
                saved[1].new_empty((saved[5].shape[0], 128)), torch.empty_like(saved[3])]

    for name, real, meta in [('run', run, fake_run), ('vjp', vjp, fake_vjp)]:
        lib.impl(name, real, 'CUDA')
        lib.impl(name, meta, 'Meta')
    ops = getattr(torch.ops, namespace)
    forward_op, backward_op = ops.run.default, ops.vjp.default

    class Tiled(torch.autograd.Function):
        @staticmethod
        def forward(ctx, slot, *data):
            ctx.slot = slot
            result = forward_op(slot, list(data))
            if slot == -1:
                ctx.save_for_backward(*data)
                return (result[0],)
            if slot % 2 == 0:
                b, a, s, t = data[:4]
                so, to, na, sa, ta = result[:5]
                ctx.save_for_backward(b, b.new_empty(0) if cached else a, s, t, sa, ta,
                                      so, to, *result[5:])
                return so, to, na
            h, b, a, env, centers, s, t = data
            nout = 1 if slot == last else 2
            ctx.save_for_backward(h, b, b.new_empty(0) if cached else a, env, centers,
                                  s, t, *result[nout:])
            return tuple(result[:nout])

        @staticmethod
        def backward(ctx, *grads):
            result = backward_op(ctx.slot, list(ctx.saved_tensors), list(grads))
            if ctx.slot == -1:
                return None, result[0], None, None
            if ctx.slot % 2 == 0:
                return None, result[0], result[1], None, None, None, None, None, None
            return None, *result, None, None, None

    return lib, Tiled.apply


def _prepare_line(batch, compact, unique):
    # Data-dependent sizes stay outside Dynamo. Rebuild for every topology,
    # sharing the maps across all interactions, never across unrelated frames.
    line = batch['line_graph_dict'].copy()
    if compact and line['source_index'].numel():
        (sp, _), (tp, _) = line['softmax_layout']
        used = (sp[1:] != sp[:-1]) | (tp[1:] != tp[:-1])
        active = used.nonzero().flatten()
        rank = used.cumsum(0, dtype=torch.int64) - 1
        line['active'] = active
        for role in ('source_index', 'target_index'):
            line[role] = rank.index_select(0, line[role])
        # Removing empty segments preserves both order permutations.
        line['softmax_layout'] = tuple(
            (torch.cat((p.index_select(0, active), p[-1:])), order)
            for p, order in line['softmax_layout'])
    if unique and line['source_index'].numel():
        # Directed vector IDs distinguish periodic images. Do not assume
        # adjacent reverse pairs, equal multiplicities or a particular order.
        a, b = line['target_DE_index'], line['source_DE_index']
        n = batch['unit_edge_vectors'].size(0)
        key = torch.minimum(a, b).long() * n + torch.maximum(a, b)
        pairs, line['angle_inverse'] = torch.unique(key, return_inverse=True)
        line['unique_pairs'] = dict(target_DE_index=pairs // n, source_DE_index=pairs % n)
    return dict(batch, line_graph_dict=line)


def enable_compiled_fusion(model, tile_size=65536, variant='optimized', *, backend='inductor',
                           compact=False, unique=False, fold=False, prepack=False,
                           derivative_cache=False, norm_cache=False, shared_bonds=False):
    """Compile forward_core. Call matris_stream.disable_streaming to restore it."""
    if (prepack or derivative_cache or norm_cache) and variant != 'scatter_grad':
        raise ValueError('Static packs and derivative caches require scatter_grad')
    if variant not in _SPLIT:
        raise ValueError(f'Unsupported compiled MatRIS variant {variant}')
    if unique and model.three_body_embedding.three_body_expansion not in ('fourier', 'legendre'):
        raise ValueError('Unique angles require a symmetric angular basis')
    if fold:
        edge, angle = model.edge_embedding, model.three_body_embedding
        if (edge.smooth_attention or angle.three_body_expansion != 'fourier'
                or any(layer.bias is not None for layer in (
                    edge.edge_linear1, edge.edge_linear2, angle.angle_embedding, angle.swish_layer.linear))):
            raise ValueError('Folding requires bias-free MatRIS Fourier and unsmoothed bond embeddings')
    bond_plan = None
    if shared_bonds:
        from shared_bonds import BondPlan
        bond_plan = BondPlan(model)
    enable_fusion(model, tile_size, variant)
    lib, apply = _register(model, tile_size, variant, prepack, derivative_cache, norm_cache)

    def core(batch_graph, tf32=False, *, fast=False, training=False, activation_checkpoint=False):
        if tf32 or not fast or torch.is_autocast_enabled():
            raise ValueError('Compiled inference requires FP32 fast mode')
        return stream._stream_core(model, tile_size, batch_graph, tf32, fast=fast,
                                   training=training, activation_checkpoint=activation_checkpoint,
                                   compiled_ops=apply, fold=fold, bond_plan=bond_plan)

    compiled = torch.compile(core, backend=backend, fullgraph=True, dynamic=True)
    compiled._tile_library = lib
    def dispatch(batch_graph, *args, **kwargs):
        if bond_plan is not None:
            batch_graph = bond_plan.prepare(model, batch_graph)
        return compiled(_prepare_line(batch_graph, compact, unique), *args, **kwargs)

    model._compiled_forward = dispatch if compact or unique or shared_bonds else compiled
    return model
