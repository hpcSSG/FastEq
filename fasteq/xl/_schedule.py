"""Shared FastEq scheduling for sparse channelwise tensor products.

Terms store (group, output, coefficient, radial, harmonic, input).
Each model generates CUDA code for its own tensor layouts and reductions.
"""
from ..ops.auto_schedule.placement import apply_lars_lifetime_placement
from ..ops.auto_schedule.schedulers import (
    LARSUniform1DScheduler,
    LARSUniform1DBwdScheduler,
    LARSUniform1DBwdSplitScheduler,
)


def forward_plan(terms, cfg):
    inputs = [(x, y, w, v, float(c[:-1])) for g, v, c, w, y, x in terms]
    raw = LARSUniform1DScheduler(
        inputs,
        enable_secondary_affinity=cfg.get("affinity", True),
        topk_candidates=cfg.get("topk"),
    ).schedule()
    if sorted(raw.path_order) != list(range(len(terms))):
        raise ValueError("incomplete LARS schedule")
    policy = cfg.get("placement", "register")
    conf = {
        "register": {"max_shared_slots": 0},
        "auto": {},
        "shared": {"input_long_lifetime_threshold": 2, "accumulator_long_lifetime_threshold": 2},
        "direct": {"direct_use_threshold": 128, "max_shared_slots": 0},
    }[policy].copy()
    if policy in ("auto", "shared"):
        conf["max_shared_slots"] = cfg.get("shared_slots", 8)
    return apply_lars_lifetime_placement(
        raw, schedule_kind="fwd", config=conf, exclusive_outputs=True
    )


def backward_plan(terms, cfg, grad):
    paths = [(w, x, y, v, float(c.rstrip("f"))) for g, v, c, w, y, x in terms]
    kw = dict(enable_secondary_affinity=cfg.get("affinity", True), topk_candidates=cfg.get("topk"))
    if grad == "all":
        scheduler = LARSUniform1DBwdScheduler(paths, **kw)
        kind = "bwd_fused"
    else:
        scheduler = LARSUniform1DBwdSplitScheduler(paths, grad_kind=grad, **kw)
        kind = "bwd_split:" + grad
    plan = scheduler.schedule()
    if sorted(plan.path_order) != list(range(len(paths))):
        raise ValueError("incomplete reverse schedule")
    policy = cfg.get("placement", "register")
    if policy not in ("register", "auto", "shared"):
        raise ValueError(policy)
    if cfg.get("scope") == "placed":
        limit = cfg.get("shared_slots", 4) if policy != "register" else 0
        plan = apply_lars_lifetime_placement(
            plan,
            schedule_kind=kind,
            exclusive_outputs=True,
            config={
                "max_shared_slots": limit,
                "input_long_lifetime_threshold": 2 if policy == "shared" else 10,
            },
        )
    elif policy != "register":
        options = (
            {}
            if policy == "auto"
            else dict(
                input_long_lifetime_threshold=1,
                direct_use_threshold=0,
                input_low_freq_threshold=4,
                max_shared_slots=16,
            )
        )
        plan = apply_lars_lifetime_placement(plan, schedule_kind=kind, config=options)
    return plan
