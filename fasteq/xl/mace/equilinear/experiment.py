"""Paired real-session comparison. A stage is measured on XL's own CUDA stream."""
import hashlib
import os
import random
import statistics as st
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .adapter import BASE, FP32, TF32X3, TF32X3_WIDE, FP32_WIDE, PHASES


def occupancy():
    idx = os.environ["CUDA_VISIBLE_DEVICES"]
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", idx, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    return sum(int(v) != os.getpid() for v in raw.split() if v.isdigit())


def snapshot(r):
    return {
        k: np.array(r[k], dtype=np.float64, copy=True)
        for k in ("atom_forces", "node_energies", "stress")
    }


def diff(x, ref):
    result = {}
    for k, v in ref.items():
        d = x[k] - v
        assert x[k].shape == v.shape and np.isfinite(d).all()
        result[k] = dict(
            max_abs=float(np.abs(d).max()),
            rel_l2=float(np.linalg.norm(d.ravel()) / max(np.linalg.norm(v.ravel()), 1.0e-30)),
        )
    result["energy_total_abs"] = abs(float((x["node_energies"] - ref["node_energies"]).sum()))
    return result


def paired(names, rounds, seed):
    order = list(names)
    rng = random.Random(seed)
    for i in range(rounds):
        if i % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        for name in order:
            yield name


def compare(ctx, nm):
    n = ctx.n
    ses = ctx.session
    sync = torch.cuda.synchronize
    expected = [4 * ctx.types, 4, 4, 4 * ctx.types]

    def check(route, metrics):
        assert metrics["hits"] == [count if k else 0 for count, k in zip(expected, route)], (
            metrics,
            route,
        )

    start = occupancy()
    out = dict(
        model=nm,
        atoms=n,
        edges=ses.graph_edges,
        gpu=torch.cuda.get_device_name(),
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        torch=str(torch.__version__),
        model_sha=hashlib.sha256(Path(nm + ".json").read_bytes()).hexdigest(),
        r1=[ses.artifact_info("r1_" + d)["source_sha256"] for d in ("forward", "reverse")],
        other=[start],
        phases=list(PHASES),
        versions={},
    )
    res = out["versions"]
    all_strategies = dict(
        stock=BASE,
        fp32=FP32,
        tf32x3=TF32X3,
        tf_wide=TF32X3_WIDE,
        fp_wide=FP32_WIDE,
        alt_dx=(1, 1, 1, 5),
    )
    if os.getenv("CONFIRM", "1") == "1":
        all_strategies = dict(
            stock=BASE,
            fp32=FP32,
            tf32x3=TF32X3,
            a1_dx=(0, 0, 2, 0),
            a1_both=(0, 2, 2, 0),
            split_tf=(6, 2, 2, 6),
            swap_tf=(7, 2, 2, 7),
        )
    strategies = {}
    ref = snapshot(ses.evaluate(ctx.atoms))
    sync()
    for name, route in all_strategies.items():
        res[name] = dict(route=route, calibration=[], wall=[], stages=[])
        item = res[name]
        print("prepare", nm, n, name, flush=True)
        try:
            ctx.prepare(route)
        except RuntimeError as exc:
            item["rejected"] = str(exc)
            print("unsupported", name, str(exc), flush=True)
            continue
        sync()
        for _ in range(2):
            ctx.evaluate(route)
        sync()
        check(route, ctx.metrics())
        item["errors"] = diff(snapshot(ctx.evaluate(route)), ref)
        sync()
        if n <= 10100 and name != "stock":
            item["operator_check"] = ctx.check_operators(route)
            check(route, item["operator_check"])
        if item["errors"]["atom_forces"]["rel_l2"] > 1e-3 or any(
            v["rel_l2"] > 1e-3 for v in item.get("operator_check", {}).get("diffs", [])
        ):
            item["rejected"] = "numerics"
            print("inaccurate", name, item, flush=True)
            continue
        strategies[name] = route
        print("ready", name, item["errors"]["atom_forces"], flush=True)

    def measure(route):
        ctx.evaluate(route, timing=True)
        sync()
        metrics = ctx.metrics(True)
        check(route, metrics)
        return metrics["ms"]

    for name in paired(strategies, 6, 401):
        res[name]["calibration"].append(measure(strategies[name]))
    for name in strategies:
        med = np.median(res[name]["calibration"], axis=0).tolist()
        print("calibration", nm, n, name, [round(t, 4) for t in med], flush=True)

    def pick(index):
        by_kind = {}
        for name, route in strategies.items():
            by_kind.setdefault(route[index], []).extend(t[index] for t in res[name]["calibration"])
        base = st.median(by_kind[0])
        best = min(by_kind, key=lambda k: st.median(by_kind[k]))
        return best if st.median(by_kind[best]) < base * 0.985 else 0

    chosen = tuple(pick(i) for i in range(4))
    if chosen not in strategies.values():
        ctx.prepare(chosen)
        value = ctx.evaluate(chosen)
        sync()
        err = diff(snapshot(value), ref)
        assert err["atom_forces"]["rel_l2"] < 1.0e-3
        res["hybrid"] = dict(route=chosen, errors=err, wall=[], stages=[])
        strategies["hybrid"] = chosen
    if "hybrid" not in strategies:
        out["chosen"] = next(k for k, v in strategies.items() if v == chosen)
    else:
        out["chosen"] = "hybrid"
    print("pick", nm, n, chosen, flush=True)
    out["other"].append(occupancy())
    out["calls"] = ctx.describe()
    res["native"] = dict(wall=[])
    names = list(strategies) + ["native"]
    for name in names:
        for i in range(2):
            if name == "native":
                ses.evaluate(ctx.atoms)
            else:
                ctx.evaluate(strategies[name])
        sync()
    for name in paired(names, int(os.getenv("REPS", "16")), 229):
        route = strategies.get(name)
        t = time.perf_counter_ns()
        if route is None:
            ses.evaluate(ctx.atoms)
        else:
            ctx.evaluate(route)
        sync()
        res[name]["wall"].append((time.perf_counter_ns() - t) * 1e-6)
        if route is not None:
            metrics = ctx.metrics()
            check(route, metrics)
            res[name]["hits"] = metrics["hits"]
    out["other"].append(occupancy())
    for name in paired(strategies, 12, 447):
        res[name]["stages"].append(measure(strategies[name]))
    out["other"].append(occupancy())
    for name in names:
        row = res[name]
        print(
            "result",
            nm,
            n,
            name,
            round(st.median(row["wall"]), 4),
            [round(v, 4) for v in np.median(row["stages"], axis=0)] if "stages" in row else [],
            flush=True,
        )
    print("occupancy", out["other"], flush=True)
    return out
