"""Staged XL R1 adapter for FP32 MACE-OFF23 and OMAT-0 medium."""
from . import fw, grad, order, render, sources, warp
from .fastpath import specialize_grouped

# (forward scheduler config, forward row order, backward row order, default plan)
_PLANS = {
    "off": ({}, "raw64_10", "matcht32pad", "both"),
    "omat": ({"blocks": 5}, "raw64_7", "matcht96pad", "reverse_only"),
}


def _stage(src, direction, cfg):
    code, names, threads = render(src, direction, cfg)
    if threads != 128 or len(names) != 1:
        raise ValueError("XL requires a single 128-thread entry per stage")
    return code


def grouped_sources(src, model, plan=None, *, use_fastpath=False):
    """Render a matched pair. Explicit plans request the pre-P0 grouped kernels."""
    if model not in _PLANS:
        raise ValueError(model)
    cfg, forward_order, reverse_order, default = _PLANS[model]
    selected = default if plan is None else plan
    if selected not in ("both", "reverse_only"):
        raise ValueError(plan)
    forward = _stage(src, "forward", dict(cfg))
    if selected == "both":
        forward = fw.transform(forward, forward_order)

    reverse = _stage(src, "reverse", {"row": True, "topk": 4})
    reverse = grad.transform(reverse, "cg_stream")
    reverse = warp.transform(reverse, "warp_late")
    # Reuse the four float4 harmonic loads already emitted by XL.
    pos = reverse.index("Scalar source_0 = h1[")
    reverse = reverse[:pos] + reverse[pos:].replace("edge_harmonics[", "sh_reg[")
    reverse = order.transform(reverse, reverse_order)
    code = {"forward": forward, "reverse": reverse}
    if plan is None and use_fastpath:
        return specialize_grouped(code, model)
    return code


def install_grouped(session, model, plan=None):
    """Install R1 into a fresh XL 0.3.0 standard session on the current device."""
    import torch

    use_fastpath = (
        plan is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and "H100" in torch.cuda.get_device_name()
    )
    code = grouped_sources(sources(session), model, plan, use_fastpath=use_fastpath)
    return {d: session.swap_stage("r1_" + d, source_text=c) for d, c in code.items()}
