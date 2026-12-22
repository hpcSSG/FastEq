"""FastEq-XL for NequIP 0.19.2 standard local InteractionBlocks.

Uses the NequIP e3nn path weights and a cubic table for each frozen radial map.
The NequIP graph, normalizer, gate, skip, readout and E/F/stress head remain native.
"""
import copy

import torch
from torch import nn
from nequip.data import AtomicDataDict as K

from ._spline import SplineConv, Graph


def _hermite(encoder, factor, mlp, intervals):
    """Tabulate the frozen radial map as a function of r / r_max in float64."""
    fn = copy.deepcopy(mlp).cpu().double().eval().requires_grad_(False)
    cutoff = copy.deepcopy(encoder.cutoff).cpu().double()
    weights = encoder.bessel_weights.detach().cpu().double()
    knots = torch.linspace(0.0, 1.0, intervals + 1, dtype=torch.float64).view(-1, 1)

    def radial(t):
        u = t * weights
        safe = torch.where(u == 0.0, torch.ones_like(u), u)
        bessel = torch.where(u == 0.0, torch.ones_like(u), torch.sinc(safe)) * weights
        return fn(float(factor.factor) * bessel * cutoff(t))

    with torch.enable_grad():
        val, slope = torch.autograd.functional.jvp(radial, knots, torch.ones_like(knots))
    slope = slope / intervals
    delta = val[1:] - val[:-1]
    lo, hi = slope[:-1], slope[1:]
    table = torch.stack((val[:-1], lo, 3 * delta - 2 * lo - hi, lo + hi - 2 * delta), dim=1)
    if not torch.isfinite(table).all():
        raise ValueError("Invalid radial coefficients")
    return table.float()


class InteractionXL(nn.Module):
    """Replace only the edge MLP and e3nn TP-scatter within a local InteractionBlock."""

    def __init__(self, block, encoder, factor, intervals, graph):
        super().__init__()
        self.sc = block.sc
        self.linear_1 = block.linear_1
        self.linear_2 = block.linear_2
        self.avg_num_neighbors_norm = getattr(block, "avg_num_neighbors_norm", None)
        self.alpha = block.scatter_norm_factor if self.avg_num_neighbors_norm is None else None
        self.is_first_layer = block.is_first_layer
        self.ghost_exchange = block.ghost_exchange
        tp = block.tp_scatter.tp
        table = _hermite(encoder, factor, block.edge_mlp, intervals)
        if tuple(table.shape) != (intervals, 4, tp.weight_numel):
            raise ValueError("Radial map shape mismatch")
        self.tp = SplineConv(tp, table, graph).to(next(block.parameters()).device)

    def forward(self, data):
        if K.LMP_MLIAP_DATA_KEY in data:
            raise NotImplementedError("Only local graphs without ghost atoms are supported")
        x = data[K.NODE_FEATURES_KEY]
        skip = self.sc(x, data[K.NODE_ATTRS_KEY]) if self.sc is not None else None
        data[K.NODE_FEATURES_KEY] = self.linear_1(x)
        if self.avg_num_neighbors_norm is not None:
            data = self.avg_num_neighbors_norm(data)
        elif self.alpha is not None:
            data[K.NODE_FEATURES_KEY] = self.alpha * data[K.NODE_FEATURES_KEY]
        if not self.is_first_layer:
            data = self.ghost_exchange(data, ghost_included=False)
        r = data[K.NORM_LENGTH_KEY]
        out = self.tp(
            data[K.NODE_FEATURES_KEY], data[K.EDGE_ATTRS_KEY], r.float(), data[K.EDGE_INDEX_KEY]
        )
        out = self.linear_2(out)
        data[K.NODE_FEATURES_KEY] = out if skip is None else out + skip
        return data


def install(model, spacing=0.002):
    """In-place installation for a frozen FP32 NequIPGNNModel with sorted [dst,src]."""
    seq = model.model.func
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze the model with .eval().requires_grad_(False) first")
    if seq.edge_norm._per_edge_type:
        raise NotImplementedError("Only a common radial cutoff is enabled")
    if seq.bessel_encode.norm_length_field != K.NORM_LENGTH_KEY:
        raise ValueError("Custom edge length field")
    if not 0 < spacing < seq.edge_norm.r_max:
        raise ValueError(spacing)
    intervals = int(round(seq.edge_norm.r_max / spacing))
    graph = Graph()
    replacements = []
    for name, layer in seq.named_children():
        if not name.endswith("_convnet"):
            continue
        block = layer.conv
        if (
            type(block).__name__ != "InteractionBlock"
            or next(block.parameters()).dtype != torch.float32
        ):
            raise TypeError("Expected standard FP32 NequIP InteractionBlock")
        replacements.append(
            (layer, InteractionXL(block, seq.bessel_encode, seq.factor, intervals, graph))
        )
    if not replacements:
        raise ValueError("No NequIP convolutions found")
    for layer, fast in replacements:
        layer.conv = fast
    return model.eval().requires_grad_(False)
