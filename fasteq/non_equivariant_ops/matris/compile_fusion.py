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


def _register(model, size, variant):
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
    namespace = f'fasteq_matris_v2_{variant}_{len(layers)}_{next(_ids)}'
    lib = torch.library.Library(namespace, 'DEF')
    lib.define('run(int slot, Tensor[] inputs) -> Tensor[]')
    lib.define('vjp(int slot, Tensor[] saved, Tensor[] gradients) -> Tensor[]')

    def run(slot, inputs):
        state = _State()
        if slot == -1:
            return [stream._Embed.forward(state, embed, size, True, *inputs)]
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
        return result

    def vjp(slot, saved, gradients):
        state = _State(variant=variant)
        if slot == -1:
            state.params = embed, size, True
            state.saved_tensors = tuple(saved)
            return [stream._Embed.backward(state, gradients[0])[3]]
        state.params = layers[slot], size, options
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


def enable_compiled_fusion(model, tile_size=65536, variant='optimized', *, backend='inductor'):
    """Compile forward_core. Call matris_stream.disable_streaming to restore it."""
    if variant not in _SPLIT:
        raise ValueError(f'Unsupported compiled MatRIS variant {variant}')
    enable_fusion(model, tile_size, variant)
    lib, apply = _register(model, tile_size, variant)

    def core(batch_graph, tf32=False, *, fast=False, training=False, activation_checkpoint=False):
        if tf32 or not fast or torch.is_autocast_enabled():
            raise ValueError('Compiled inference requires FP32 fast mode')
        return stream._stream_core(model, tile_size, batch_graph, tf32, fast=fast,
                                   training=training, activation_checkpoint=activation_checkpoint,
                                   compiled_ops=apply)

    compiled = torch.compile(core, backend=backend, fullgraph=True, dynamic=True)
    compiled._tile_library = lib
    model._compiled_forward = compiled
    return model
