"""Exact paired atom-edge projections for frozen FP32 MatRIS 4M (bd6307b).

The model is never modified. The dispatcher owns the folded weights. Integer
maps are shared by all four blocks but rebuilt for each new graph. Only
one derivative (energy -> forces and stress) is supported.
"""
from pathlib import Path
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn
from matris.model.functions import fused_attention, scale_res, gated_tail

_ops = torch.ops.fasteq_matris_bonds


@lru_cache(maxsize=1)
def load_shared():
    from torch.utils.cpp_extension import load

    load(
        name="fasteq_matris_bonds",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        extra_cuda_cflags=["-O3"],
        is_python_module=False,
    )
    lib = torch.library.Library("fasteq_matris_bonds", "IMPL", "Meta")

    def proj(x, n, graph, grad):
        if grad:
            return [torch.empty_like(x)] + ([] if n.ndim == 3 else [torch.empty_like(n)])
        return [x.new_empty((graph[0].shape[0], 128)) for _ in range(4 if x.shape[1] == 512 else 2)]

    def env(x, w, graph, grad):
        if grad:
            return [torch.empty_like(x), torch.empty_like(w)]
        return [x.new_empty((graph[4].shape[0], 128))]

    def avg(x, w, graph, prev):
        if prev:
            return [torch.empty_like(prev[0])]
        return [x.new_empty((graph[0].shape[0], 128)), torch.empty_like(x)]

    lib.impl("proj", proj)
    lib.impl("env", env)
    lib.impl("avg", avg)
    return lib


def _weights(mod):
    first = []
    for mlp in (mod.mlp_core, mod.mlp_gate):
        a, act, drop, b = mlp.layers
        if not (
            isinstance(act, nn.SiLU)
            and isinstance(drop, nn.Dropout)
            and drop.p == 0
            and a.weight.shape == (128, 384)
            and a.bias is not None
            and b.weight.shape == (128, 128)
        ):
            raise ValueError("P0 expects MatRIS 4M GateMLP")
        first.append(a)
    if not (
        isinstance(mod.activation_func, nn.SiLU)
        and isinstance(mod.activation_gate, nn.Sigmoid)
        and isinstance(mod.core_norm, nn.LayerNorm)
        and isinstance(mod.gate_norm, nn.LayerNorm)
    ):
        raise ValueError("P0 expects SiLU, sigmoid and layer normalization")
    return torch.cat([x.weight for x in first]), torch.cat([x.bias for x in first])


def _tail(mod, c, g):
    core = mod.mlp_core.layers[3](c)
    gate = mod.mlp_gate.layers[3](g)
    out = gated_tail(core, gate, mod.core_norm, mod.gate_norm, fast=True, training=False)
    if out is None:
        raise RuntimeError("Unsupported MatRIS gated tail")
    return out


class StaticPack(nn.Module):
    """Precompute only coordinate-independent terms of the first atom update."""

    @torch.no_grad()
    def __init__(self, att, h):
        super().__init__()
        self.att = att
        if (
            att.score_norm is not None
            or att.source_weight_linear.bias is not None
            or att.target_weight_linear.bias is not None
        ):
            raise ValueError("P0 requires the 4M score projection without bias or normalization")
        w, b = _weights(att.edge_nonlinear_update)
        # Original concatenation order is [edge, target, source].
        left = F.linear(h.double(), w[:, 128:256].double(), b.double())
        right = F.linear(h.double(), w[:, 256:].double())
        self.register_buffer("pair", (left[:, None, :] + right[None, :, :]).float())
        self.register_buffer(
            "dynamic",
            torch.cat(
                (w[:, :128], att.source_weight_linear.weight, att.target_weight_linear.weight)
            ),
        )
        w, b = _weights(att.node_nonlinear_update)
        # Node MLP input is [h0, aggregate_target, aggregate_source].
        self.register_buffer(
            "node_bias", F.linear(h.double(), w[:, :128].double(), b.double()).float()
        )
        self.register_buffer("node_dynamic", w[:, 128:].contiguous())


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, nodes, *graph):
        ctx.save_for_backward(edge, nodes, *graph)
        return tuple(_ops.proj(edge, nodes, graph, []))

    @staticmethod
    def backward(ctx, *grads):
        edge, nodes, *graph = ctx.saved_tensors
        dx = _ops.proj(edge, nodes, graph, [g.contiguous() for g in grads])
        return (dx[0], dx[1] if len(dx) == 2 else None) + (None,) * 8


class Envelope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, *graph):
        ctx.save_for_backward(values, weights, *graph)
        return _ops.env(values, weights, graph, [])[0]

    @staticmethod
    def backward(ctx, g):
        v, w, *graph = ctx.saved_tensors
        dv, dw = _ops.env(v, w, graph, [g.contiguous()])
        return (dv, dw) + (None,) * 8


class AverageResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, directed, scale, previous, *graph):
        ctx.save_for_backward(scale, *graph)
        return _ops.avg(directed, scale, graph, [previous])[0]

    @staticmethod
    def backward(ctx, g):
        scale, *graph = ctx.saved_tensors
        d, dprev = _ops.avg(g.contiguous(), scale, graph, [])
        return (d, None, dprev) + (None,) * 8


class Shared(nn.Module):
    @torch.no_grad()
    def __init__(self, module, score, h=None):
        super().__init__()
        if score and (
            module.score_norm is not None
            or module.source_weight_linear.bias is not None
            or module.target_weight_linear.bias is not None
        ):
            raise ValueError("expected unnormalized scores without bias")
        self.static = h is not None
        if self.static:
            self.projections = StaticPack(module, h)
        else:
            self.module = module
            w, b = _weights(module.edge_nonlinear_update)
            weights = [w[:, :128]]
            if score:
                weights += [module.source_weight_linear.weight, module.target_weight_linear.weight]
            self.register_buffer("dynamic", torch.cat(weights))
            self.register_buffer("endpoints", torch.cat([w[:, 128:256], w[:, 256:]]))
            self.register_buffer("offset", torch.cat([b, torch.zeros_like(b)]))

    def project(self, nodes, edges, graph, training, fast, tf32):
        if (
            training
            or self.training
            or tf32
            or not fast
            or torch.is_autocast_enabled("cuda")
            or (self.static and nodes.requires_grad)
        ):
            raise ValueError("Shared projection requires frozen FP32 fast MatRIS inference")
        if self.static:
            p = self.projections
            return p.att, Project.apply(F.linear(edges, p.dynamic), p.pair, *graph)
        n = F.linear(nodes, self.endpoints, self.offset)
        return self.module, Project.apply(F.linear(edges, self.dynamic), n, *graph)


class Attention(Shared):
    def forward(
        self,
        node_feat,
        edge_feat,
        graph,
        directed2undirected=None,
        tf32=False,
        *,
        fast=False,
        training=True,
        cutoff=None
    ):
        if cutoff is not None:
            raise ValueError("smooth attention is not supported")
        m = graph["four"]
        a, (c, g, ls, lt) = self.project(node_feat, edge_feat, m, training, fast, tf32)
        ed = _tail(a.edge_nonlinear_update, c, g)
        s, t = fused_attention(
            ls, lt, ed, m[3], m[2], len(node_feat), layout=graph["softmax_layout"], fast=True
        )
        eu = AverageResidual.apply(ed, a.edge_res_weight, edge_feat, *m)
        if self.static:
            p = self.projections
            q = torch.addmm(
                p.node_bias.index_select(0, m[4]), torch.cat((t, s), 1), p.node_dynamic.T
            )
            c, g = F.silu(q).chunk(2, 1)
            nu = _tail(a.node_nonlinear_update, c, g)
        else:
            nu = a.node_nonlinear_update(torch.cat((node_feat, t, s), 1), fast=True, training=False)
        return scale_res(nu, node_feat, a.node_res_weight, fast=True), eu


class Refinement(Shared):
    def forward(
        self,
        node_feat,
        edge_feat,
        smooth_weight,
        graph,
        directed2undirected=None,
        atom_feat=None,
        tf32=False,
        *,
        fast=False,
        training=True
    ):
        m = graph["four"]
        a, (c, g) = self.project(node_feat, edge_feat, m, training, fast, tf32)
        r = _tail(a.edge_nonlinear_update, c, g)
        # The envelope only weights the node reduction in this checkpoint.
        node = Envelope.apply(r, a.learnable_envelope(smooth_weight), *m)
        nu = a.node_FFN(node, fast=True, training=False)
        ed = a.edge_FFN(r, fast=True, training=False)
        return (
            scale_res(nu, node_feat, a.node_res_weight, fast=True),
            AverageResidual.apply(ed, a.edge_res_weight, edge_feat, *m),
        )


class BondPlan:
    """Build inference-only wrappers separately from the model's state_dict."""

    def __init__(self, model):
        load_shared()
        self._pack(model)

    @staticmethod
    def _signature(model):
        return (
            torch.cuda.current_stream().cuda_stream,
            tuple((id(p), p._version, p.device, p.dtype) for p in model.parameters()),
        )

    @torch.no_grad()
    def _pack(self, model):
        if (
            model.training
            or any(p.requires_grad for p in model.parameters())
            or model.charge_spin_embedding is not None
            or model.long_range_layers
            or torch.backends.cuda.matmul.allow_tf32
            or len(model.interaction_block) != 4
        ):
            raise ValueError("expected a frozen, short-range MatRIS 4M in FP32, TF32 disabled")
        emb = model.atom_embedding
        self.table = emb(
            torch.arange(emb.embedding.num_embeddings, device=emb.embedding.weight.device)
        )
        if (
            self.table.dtype != torch.float32
            or not self.table.is_cuda
            or self.table.shape[1] != 128
        ):
            raise ValueError("expected 128-channel FP32 embeddings on CUDA")
        self.layers = []
        for i, block in enumerate(model.interaction_block):
            if block.refine_block_atom_graph.use_smoothed_for_delta_edge or block.smooth_attention:
                raise ValueError("unsupported envelope convention for bond sharing")
            a = Attention(block.attn_block_atom_graph, True, self.table if i == 0 else None).eval()
            r = Refinement(block.refine_block_atom_graph, False).eval()
            self.layers.append((a, r))
        self.signature = self._signature(model)

    def prepare(self, model, batch):
        if model.training or torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled():
            raise ValueError("bond sharing requires eval FP32 without TF32 or autocast")
        if self._signature(model) != self.signature:
            self._pack(model)
        g = batch["atom_graph_dict"]
        ids = batch["directed2undirected"].contiguous()
        first = batch["undirected2directed"].contiguous()
        z = (batch["atomic_numbers"].long() - 1).contiguous()
        ptr, order = g["softmax_layout"][1]
        graph = (
            ids,
            first,
            g["target_index"].contiguous(),
            g["source_index"].contiguous(),
            z,
            _ops.prepare(ids, first),
            ptr,
            order,
        )
        return dict(batch, atom_graph_dict=dict(g, four=graph))
