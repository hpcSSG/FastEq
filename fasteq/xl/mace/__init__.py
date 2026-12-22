"""FastEq CUDA fusion for XL's two-layer MACE FP32 R1 contract."""
from pathlib import Path
from . import forward, backward


def sources(session):
    out = []
    for d, v in [("forward", "baseline"), ("reverse", "packed_edge")]:
        info = session.artifact_info("r1_" + d)
        if (info["source_origin"], info["target"], info["variant"]) != ("renderer", "sm_90", v):
            raise ValueError("Need a fresh XL 0.3.0 sm90 staged session with stock variants")
        out.append(
            Path(info["path"])
            .with_name("module.cu")
            .read_text()
            .split("// SYMMETRIX_STAGE_METADATA_BEGIN")[0]
        )
    forward.extract(out[0])
    return tuple(out)


def render(src, direction, cfg):
    """Return full device source, entry names and CTA size. None means stock XL."""
    f, r = src
    entry = "symmetrix_foundation_r1_" + direction
    if direction not in ("forward", "reverse"):
        raise ValueError(direction)
    if cfg is None:
        return (f if direction == "forward" else r), [entry], 128
    threads = cfg.get("threads", 128)
    if direction == "forward":
        return forward.generate(f, cfg), [entry], threads
    terms = forward.extract(f)[0]
    body = backward.generate(r, terms, cfg)
    count = {"split2": 2, "split3": 3, "fused": 1}[cfg.get("mode", "fused")]
    return body, ([entry] if count == 1 else [entry + "_" + str(i) for i in range(count)]), threads


def install(session, *, forward_config=None, reverse_config=None):
    """Swap only requested stages. Pass {} for the default fused generator."""
    if forward_config is None and reverse_config is None:
        raise ValueError("Pass forward_config={} or a tuned profile to install a stage")
    src = sources(session)
    pending = {}
    for d, c in [("forward", forward_config), ("reverse", reverse_config)]:
        if c is None:
            continue
        code, keys, b = render(src, d, c)
        if len(keys) != 1 or b != 128:
            raise ValueError(
                "XL swap_stage takes one 128-thread entry per stage; use launch replay for split or resized work"
            )
        pending["r1_" + d] = code
    return {d: session.swap_stage(d, source_text=code) for d, code in pending.items()}


from .grouped import grouped_sources, install_grouped  # noqa: E402, F401
