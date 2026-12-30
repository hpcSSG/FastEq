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


_GRAD = ('scatter_grad', 'gate_grad', 'first_grad')
_SPEED = ('speed', *_GRAD)
_CACHED = ('cached', *_SPEED)
_EPILOGUES = ('epilogue', 'epilogue_replay', 'tail', *_SPEED)
_CUTLASS = ('cutlass', *_EPILOGUES)
_GATED = ('gate', *_CUTLASS)
_SPLIT = ('optimized', 'cached', *_GATED)


def _split(variant, layer, bonds, atoms=None, *, reverse=False, ctx=None):
    if variant in _SPLIT:
        from split_mlp import SplitMLP
        return SplitMLP(layer.edge_nonlinear_update, bonds, atoms,
                        packed=getattr(ctx, 'pack', None), derivative=getattr(ctx, 'derivative', False),
                        grad_mode=variant if reverse and variant in _GRAD else None,
                        epilogue=variant in _EPILOGUES and (not reverse or variant != 'epilogue'),
                        fuse_tail=variant == 'tail' and atoms is not None and not reverse,
                        reverse_only=reverse and variant in _CACHED)
    return None


def _activation_views(saved, rows):
    # Pack each tile as value [n,d], preactivation [n,2d], projection [2,n,d].
    # One allocation per layer keeps the operator output count independent of
    # the input shape. All three buffers are contiguous, including the tail.
    n = rows.stop - rows.start
    block = saved[rows].view(-1, n, 128)[:5]
    return block[0], block[1:3].view(n, -1), block[3:]


def _attention_views(saved, rows):
    if saved is None:
        return None
    n = rows.stop - rows.start
    tile = saved[rows].view(4, n, 128)
    return tile[:2].view(n, 256), tile[2:]


def _ffn_buffer(saved, rows):
    return saved[rows].view(6, rows.stop - rows.start, 128)[5]


def _split_forward(split, saved, rows, a, s, t, c=None):
    if saved is None:
        return split.forward(a, s, t, c)
    return split.replay(a, s, t, c, out=_activation_views(saved, rows))[0]


def _split_reverse(split, saved, angles, rows, s, t, c=None):
    if angles is not None:
        return split.replay(angles[rows], s, t, c)
    value, z, x = _activation_views(saved, rows)
    return value, (z, x, s, t, c)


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
        split = _split(variant, layer, bonds, ctx=ctx)
        width = 4 if variant in _SPEED else 5
        saved = angles.new_empty((len(angles), width * angles.size(1))) if variant in _CACHED else None
        for rows in stream._tiles(len(angles), size):
            if getattr(ctx, 'stats', None) is not None:
                split.stats = ctx.stats[rows]
            a, s, t = angles[rows], source[rows], target[rows]
            if variant in _GATED:
                split.attention(a, s, t, sa[rows], ta[rows], so, to, layer.edge_res_weight,
                                next_angles[rows], cache=_attention_views(saved, rows))
                continue
            if split is None:
                x = stream._message_input(a, bonds, s, t)
                value = stream._mlp(layer.edge_nonlinear_update, x, opts)
                del x
            else:
                value = _split_forward(split, saved, rows, a, s, t)
            kernel.attention(s, t, sa[rows], ta[rows], value, a, layer.edge_res_weight,
                             so, to, next_angles[rows])
            del value
        ctx.params = layer, size, opts
        ctx.save_for_backward(bonds, angles if saved is None else None, source, target,
                              sa, ta, so, to, *((saved,) if saved is not None else ()))
        return so, to, next_angles

    @staticmethod
    @once_differentiable
    def backward(ctx, dso, dto, dnext):
        if ctx.variant == 'fused':
            return (None, None) + stream._Attention.backward(ctx, dso, dto, dnext)
        kernel = _extension()
        layer, size, opts = ctx.params
        bonds, angles, source, target, sa, ta, so, to, *buffers = ctx.saved_tensors
        saved = buffers[0] if buffers else None
        split = _split(ctx.variant, layer, bonds, reverse=True, ctx=ctx)
        db = torch.zeros_like(bonds) if split is None else None
        da = torch.empty_like(sa)
        dso, dto = dso.contiguous(), dto.contiguous()
        project = None
        if ctx.variant in _CUTLASS:
            from cutlass_angle import extension
            project = extension().project
        if ctx.variant in _GATED:
            weights = split.project
            if weights is None:
                weights = torch.cat((split.wa, layer.source_weight_linear.weight,
                                     layer.target_weight_linear.weight))
        for rows in stream._tiles(len(source), size):
            if getattr(ctx, 'stats', None) is not None:
                split.stats = ctx.stats[rows]
            s, t, dn = source[rows], target[rows], dnext[rows].contiguous()
            if ctx.variant in _GATED:
                split.attention(None if saved is not None else angles[rows], s, t, sa[rows], ta[rows], so, to,
                                layer.edge_res_weight, da[rows], dn=dn, dso=dso,
                                dto=dto, weights=weights, project=project,
                                cache=_attention_views(saved, rows))
                continue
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


def _add_ffn_grad_(dm, ffn, msg, dn, pre=None):
    # Frozen Linear -> SiLU -> Dropout(eval) -> Linear: the second linear
    # output and its bias are irrelevant for the input derivative.
    first, _, _, last = ffn.layers
    if pre is None:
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
        split = _split(variant, layer, bonds, atoms, ctx=ctx)
        width = 6 if keep and variant in _SPEED else 5
        saved = angles.new_empty((len(angles), width * angles.size(1))) if variant in _CACHED else None
        for rows in stream._tiles(len(angles), size):
            if getattr(ctx, 'stats', None) is not None:
                split.stats = ctx.stats[rows]
            a, c, s, t = angles[rows], centers[rows], source[rows], target[rows]
            if split is None:
                x = stream._message_input(a, bonds, s, t, atoms.index_select(0, c))
                msg = stream._mlp(layer.edge_nonlinear_update, x, opts)
                del x
            else:
                msg = _split_forward(split, saved, rows, a, s, t, c)
            if keep and variant in _SPEED:
                first, _, _, last = layer.edge_FFN.layers
                pre = _ffn_buffer(saved, rows)
                if first.bias is None:
                    torch.mm(msg, first.weight.T, out=pre)
                else:
                    torch.addmm(first.bias, msg, first.weight.T, out=pre)
                update = F.linear(F.silu(pre), last.weight, last.bias)
            else:
                update = layer.edge_FFN(msg, **opts) if keep else None
            kernel.refine(s, t, env, msg, out, a, layer.edge_res_weight, update,
                          next_angles[rows] if keep else None)
            del msg, update
        ctx.params = layer, size, opts
        ctx.save_for_backward(atoms, bonds, angles if saved is None else None, env,
                              centers, source, target, *((saved,) if saved is not None else ()))
        return out, next_angles

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dnext):
        if ctx.variant == 'fused':
            return (None,) + stream._Refinement.backward(ctx, dout, dnext)
        kernel = _extension()
        layer, size, opts = ctx.params
        atoms, bonds, angles, env, centers, source, target, *buffers = ctx.saved_tensors
        saved = buffers[0] if buffers else None
        split = _split(ctx.variant, layer, bonds, atoms, reverse=True, ctx=ctx)
        if split is None:
            db, dh = torch.zeros_like(bonds), torch.zeros_like(atoms)
        de = torch.zeros_like(env)
        da = bonds.new_empty((len(source), bonds.size(1)))
        dout = dout.contiguous()
        for rows in stream._tiles(len(source), size):
            if getattr(ctx, 'stats', None) is not None:
                split.stats = ctx.stats[rows]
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
                    pre = _ffn_buffer(saved, rows) if ctx.variant in _SPEED else None
                    _add_ffn_grad_(dm, layer.edge_FFN, msg, dn, pre)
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
          training=False, activation_checkpoint=False, bond_plan=None):
    if bond_plan is not None:
        batch_graph = bond_plan.prepare(model, batch_graph)
    line = batch_graph['line_graph_dict']
    if tf32 or not fast or 'softmax_layout' not in line or torch.is_autocast_enabled():
        raise ValueError('CUDA fusion requires mode="fast", FP32, no TF32 and no autocast')
    operators = (partial(_CudaAttention.apply, variant, line['softmax_layout']),
                 partial(_CudaRefinement.apply, variant))
    return stream._stream_core(model, size, batch_graph, tf32, fast=fast, training=training,
                               activation_checkpoint=activation_checkpoint, operators=operators,
                               bond_plan=bond_plan)


def enable_fusion(model, tile_size=65536, variant='optimized', *, shared_bonds=False):
    """Install on one frozen CUDA model. Undo with matris_stream.disable_streaming."""
    if variant not in ('fused', 'backward', 'both', *_SPLIT):
        raise ValueError(f'Unsupported variant {variant}')
    p = next(model.parameters())
    if not p.is_cuda or p.dtype != torch.float32:
        raise ValueError('CUDA FP32 weights required')
    for block in model.interaction_block:
        refine = block.refine_block_line_graph
        if any(layer.edge_res_weight.numel() != 128 or layer.node_res_weight.numel() != 128
               for layer in (block.attn_block_line_graph, refine)):
            raise ValueError('Expected 128-wide MatRIS 4M')
        if variant in _SPLIT:
            layers = refine.edge_FFN.layers
            if (len(layers) != 4 or not isinstance(layers[1], torch.nn.SiLU)
                    or not isinstance(layers[2], torch.nn.Dropout)):
                raise ValueError('Expected MatRIS SiLU edge FFN')
    if variant in _GRAD:
        from cutlass_grad import extension as grad_extension
        grad_extension(first=variant == 'first_grad')
    if variant == 'tail':
        from cutlass_tail import extension as tail_extension
        tail_extension()
    if variant in _EPILOGUES:
        from cutlass_mlp import extension as mlp_extension
        mlp_extension()
    if variant in _CUTLASS:
        from cutlass_angle import extension
        extension()
    _extension()
    plan = None
    if shared_bonds:
        from shared_bonds import BondPlan
        plan = BondPlan(model)
    stream.enable_streaming(model, tile_size)
    model.forward_core = partial(_core, model, tile_size, variant, bond_plan=plan)
    model._compiled_forward = model.forward_core
    return model
