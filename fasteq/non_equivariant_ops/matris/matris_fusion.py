"""CUDA FP32 short-range MatRIS 4M inference with saved attention probabilities.

'fused' changes the forward only. 'backward' changes the VJP only. 'both'
combines them. 'optimized' also factors the gated MLP projections and uses
analytic input VJPs for the gated MLP and the angle FFN. 'cached' trades
additional memory for eliminating replay of the two gated MLPs.
"""

from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from matris.model.functions import linear
import matris_stream as stream


@lru_cache(None)
def _extension():
    from torch.utils.cpp_extension import load
    source = Path(__file__).resolve().with_name('fusion_kernels.cu')
    return load(name='matris_tiles_' + sha256(source.read_bytes()).hexdigest()[:12],
                sources=[str(source)], extra_cuda_cflags=['-O3', '-lineinfo'])


def _probabilities(projection, angles, layout, opts):
    # The GEMM writes directly to the persistent alpha buffer. Its temporary
    # contents are logits only until the following in-place segmented softmax.
    alpha = linear(angles, projection.weight, projection.bias, **opts)
    _extension().normalize_(alpha, *layout)
    return alpha


def _split(variant, layer, bonds, atoms=None, *, reverse=False):
    if variant in ('optimized', 'cached'):
        from split_mlp import SplitMLP
        return SplitMLP(layer.edge_nonlinear_update, bonds, atoms,
                        reverse_only=reverse and variant == 'cached')
    return None


def _split_forward(split, saved, a, s, t, c=None):
    if saved is None:
        return split.forward(a, s, t, c)
    value, (z, x, *_) = split.replay(a, s, t, c)
    saved.extend((value, z, x))
    return value


def _split_reverse(split, saved, angles, rows, s, t, c=None):
    if angles is not None:
        return split.replay(angles[rows], s, t, c)
    return next(saved), (next(saved), next(saved), s, t, c)


class _CudaAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, variant, layout, layer, size, opts, bonds, angles, source, target):
        ctx.variant = variant
        if variant == 'backward':
            return stream._Attention.forward(ctx, layer, size, opts, bonds, angles, source, target)
        kernel = _extension()
        sa = _probabilities(layer.source_weight_linear, angles, layout[0], opts)
        ta = _probabilities(layer.target_weight_linear, angles, layout[1], opts)
        so = torch.zeros_like(bonds)
        to = torch.zeros_like(bonds)
        next_angles = torch.empty_like(angles)
        split = _split(variant, layer, bonds)
        saved = [] if variant == 'cached' else None
        for rows in stream._tiles(len(angles), size):
            a, s, t = angles[rows], source[rows], target[rows]
            if split is None:
                x = stream._message_input(a, bonds, s, t)
                value = stream._mlp(layer.edge_nonlinear_update, x, opts)
                del x
            else:
                value = _split_forward(split, saved, a, s, t)
            kernel.attention(s, t, sa[rows], ta[rows], value, a, layer.edge_res_weight,
                             so, to, next_angles[rows])
            del value
        ctx.params = layer, size, opts
        ctx.save_for_backward(bonds, angles if saved is None else None, source, target,
                              sa, ta, so, to, *(saved or ()))
        return so, to, next_angles

    @staticmethod
    @once_differentiable
    def backward(ctx, dso, dto, dnext):
        if ctx.variant == 'fused':
            return (None, None) + stream._Attention.backward(ctx, dso, dto, dnext)
        kernel = _extension()
        layer, size, opts = ctx.params
        bonds, angles, source, target, sa, ta, so, to, *tiles = ctx.saved_tensors
        saved = iter(tiles)
        split = _split(ctx.variant, layer, bonds, reverse=True)
        db = torch.zeros_like(bonds) if split is None else None
        da = torch.empty_like(sa)
        dso, dto = dso.contiguous(), dto.contiguous()
        for rows in stream._tiles(len(source), size):
            s, t, dn = source[rows], target[rows], dnext[rows].contiguous()
            if split is None:
                x = stream._leaf(stream._message_input(angles[rows], bonds, s, t))
                with torch.enable_grad():
                    value = stream._mlp(layer.edge_nonlinear_update, x, opts)
            else:
                value, cache = _split_reverse(split, saved, angles, rows, s, t)
            dv, ds, dt = (torch.empty_like(value) for _ in range(3))
            kernel.attention_grad(s, t, sa[rows], ta[rows], value, so, to,
                                  dso, dto, dn, dv, ds, dt)
            if split is None:
                dx, = torch.autograd.grad(value, x, dv)
                kernel.scatter(s, t, None, dx.contiguous(), dn, layer.edge_res_weight,
                               da[rows], db, None)
                del x, dx
            else:
                torch.addcmul(split.vjp(cache, dv), dn, layer.edge_res_weight, out=da[rows])
                del cache
            # Both GEMMs accumulate directly into the angle gradient tile.
            da[rows].addmm_(ds, layer.source_weight_linear.weight)
            da[rows].addmm_(dt, layer.target_weight_linear.weight)
            del value, dv, ds, dt
        if split is not None:
            db, _ = split.finish()
        return None, None, None, None, None, db, da, None, None


def _add_ffn_grad_(dm, ffn, msg, dn):
    # Frozen Linear -> SiLU -> Dropout(eval) -> Linear: the second linear
    # output and its bias are irrelevant for the input derivative.
    first, _, _, last = ffn.layers
    pre = F.linear(msg, first.weight, first.bias)
    grad = torch.ops.aten.silu_backward(dn @ last.weight, pre)
    dm.addmm_(grad, first.weight)


class _CudaRefinement(torch.autograd.Function):
    @staticmethod
    def forward(ctx, variant, layer, size, opts, keep, atoms, bonds, angles, env,
                centers, source, target):
        ctx.variant = variant
        if variant == 'backward':
            return stream._Refinement.forward(ctx, layer, size, opts, keep, atoms, bonds,
                                              angles, env, centers, source, target)
        kernel = _extension()
        out = torch.zeros_like(bonds)
        next_angles = torch.empty_like(angles) if keep else None
        split = _split(variant, layer, bonds, atoms)
        saved = [] if variant == 'cached' else None
        for rows in stream._tiles(len(angles), size):
            a, c, s, t = angles[rows], centers[rows], source[rows], target[rows]
            if split is None:
                x = stream._message_input(a, bonds, s, t, atoms.index_select(0, c))
                msg = stream._mlp(layer.edge_nonlinear_update, x, opts)
                del x
            else:
                msg = _split_forward(split, saved, a, s, t, c)
            update = layer.edge_FFN(msg, **opts) if keep else None
            kernel.refine(s, t, env, msg, out, a, layer.edge_res_weight, update,
                          next_angles[rows] if keep else None)
            del msg, update
        ctx.params = layer, size, opts
        ctx.save_for_backward(atoms, bonds, angles if saved is None else None, env,
                              centers, source, target, *(saved or ()))
        return out, next_angles

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dnext):
        if ctx.variant == 'fused':
            return (None,) + stream._Refinement.backward(ctx, dout, dnext)
        kernel = _extension()
        layer, size, opts = ctx.params
        atoms, bonds, angles, env, centers, source, target, *tiles = ctx.saved_tensors
        saved = iter(tiles)
        split = _split(ctx.variant, layer, bonds, atoms, reverse=True)
        if split is None:
            db, dh = torch.zeros_like(bonds), torch.zeros_like(atoms)
        de = torch.zeros_like(env)
        da = bonds.new_empty((len(source), bonds.size(1)))
        dout = dout.contiguous()
        for rows in stream._tiles(len(source), size):
            c, s, t = centers[rows], source[rows], target[rows]
            dn = dnext[rows].contiguous() if dnext is not None else None
            if split is None:
                x = stream._leaf(stream._message_input(angles[rows], bonds, s, t, atoms.index_select(0, c)))
                with torch.enable_grad():
                    msg = stream._mlp(layer.edge_nonlinear_update, x, opts)
                    if dn is not None:
                        updated = layer.edge_FFN(msg, **opts)
            else:
                msg, cache = _split_reverse(split, saved, angles, rows, s, t, c)
            dm = torch.empty_like(msg)
            kernel.refine_grad(s, t, env, msg, dout, dm, de)
            if split is None:
                if dn is not None:
                    dx, = torch.autograd.grad((msg, updated), x, (dm, dn))
                    del updated
                else:
                    dx, = torch.autograd.grad(msg, x, dm)
                kernel.scatter(s, t, c, dx.contiguous(), dn, layer.edge_res_weight,
                               da[rows], db, dh)
                del x, dx
            else:
                if dn is not None:
                    _add_ffn_grad_(dm, layer.edge_FFN, msg, dn)
                grad = split.vjp(cache, dm)
                if dn is None:
                    da[rows].copy_(grad)
                else:
                    torch.addcmul(grad, dn, layer.edge_res_weight, out=da[rows])
                del cache, grad
            del msg, dm
        if split is not None:
            db, dh = split.finish()
        return None, None, None, None, None, dh, db, da, de, None, None, None


def _core(model, size, variant, batch_graph, tf32=False, *, fast=False,
          training=False, activation_checkpoint=False):
    line = batch_graph['line_graph_dict']
    if tf32 or not fast or 'softmax_layout' not in line or torch.is_autocast_enabled():
        raise ValueError('CUDA fusion requires mode="fast", FP32, no TF32 and no autocast')
    operators = (partial(_CudaAttention.apply, variant, line['softmax_layout']),
                 partial(_CudaRefinement.apply, variant))
    return stream._stream_core(model, size, batch_graph, tf32, fast=fast, training=training,
                               activation_checkpoint=activation_checkpoint, operators=operators)


def enable_fusion(model, tile_size=65536, variant='optimized'):
    """Install on one frozen CUDA model. Undo with matris_stream.disable_streaming."""
    if variant not in ('fused', 'backward', 'both', 'optimized', 'cached'):
        raise ValueError(f'Unsupported variant {variant}')
    p = next(model.parameters())
    if not p.is_cuda or p.dtype != torch.float32:
        raise ValueError('CUDA FP32 weights required')
    for block in model.interaction_block:
        refine = block.refine_block_line_graph
        if any(layer.edge_res_weight.numel() != 128 or layer.node_res_weight.numel() != 128
               for layer in (block.attn_block_line_graph, refine)):
            raise ValueError('Expected 128-wide MatRIS 4M')
        if variant in ('optimized', 'cached'):
            layers = refine.edge_FFN.layers
            if (len(layers) != 4 or not isinstance(layers[1], torch.nn.SiLU)
                    or not isinstance(layers[2], torch.nn.Dropout)):
                raise ValueError('Expected MatRIS SiLU edge FFN')
    _extension()
    stream.enable_streaming(model, tile_size)
    model.forward_core = partial(_core, model, tile_size, variant)
    model._compiled_forward = model.forward_core
    return model
