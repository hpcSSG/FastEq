"""Compare the same frozen Allegro-OAM-M on eager, official cuEq and XL."""
import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from copy import deepcopy
from pathlib import Path
from importlib import metadata
import numpy as np
from scipy.spatial import cKDTree
import torch
from nequip.utils.global_state import set_global_state
from nequip.data import AtomicDataDict as D
from . import oam_medium
from .adapter import install


def graph(n, types, seed=17):
    # One perturbed, periodic SrTiO3 crystal. Directed list sorted by center.
    reps = {
        320: (4, 4, 4),
        1000: (5, 5, 8),
        2000: (8, 5, 10),
        4000: (10, 8, 10),
        5000: (10, 10, 10),
        10000: (10, 10, 20),
    }[n]
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    pos = (np.indices(reps).reshape(3, -1).T[:, None, :] + basis).reshape(-1, 3) * 3.905
    pos += np.random.default_rng(seed).normal(0, 0.01, pos.shape)
    box = np.array(reps) * 3.905
    assert min(box) > 12.0
    i, j = cKDTree(pos % box, boxsize=box).query_pairs(6.0, output_type="ndarray").T
    i, j = np.r_[i, j], np.r_[j, i]
    order = np.lexsort((j, i))
    i, j = i[order], j[order]
    shifts = -np.rint((pos[j] - pos[i]) / box)
    z = np.tile([types.index(s) for s in ["Sr", "Ti", "O", "O", "O"]], n // 5)
    d = {
        D.POSITIONS_KEY: pos.astype(np.float32),
        D.ATOM_TYPE_KEY: z.astype(np.int64),
        D.EDGE_INDEX_KEY: np.stack([i, j]).astype(np.int64),
        D.CELL_KEY: np.diag(box)[None].astype(np.float32),
        D.EDGE_CELL_SHIFT_KEY: shifts.astype(np.float32),
    }
    sha = hashlib.sha256(b"".join(v.tobytes() for v in d.values())).hexdigest()
    return {k: torch.from_numpy(v).cuda() for k, v in d.items()}, sha


def modules(backends, package):
    m, types = oam_medium.load(package)
    result = {}
    for backend in backends:
        net = deepcopy(m)
        if backend == "cueq":
            from allegro.nn._strided._contract import Contracter

            net = Contracter.enable_CuEquivarianceContracter(net)
            assert all(
                "CuEquivarianceContracter" in type(t).__name__ for t in net.model.func.allegro.tps
            )
        net = net.eval().requires_grad_(False).cuda()
        if backend == "xl":
            net = install(net)
        result[backend] = net
    return result, types


def check(a, b):
    result = {}
    for k, x in a.items():
        y = b[k]
        assert x.shape == y.shape
        diff = x - y
        rms = (diff.norm() / math.sqrt(diff.numel())).item()
        rel = (diff.norm() / x.norm().clamp_min(1e-12)).item()
        result[k] = dict(
            max_abs=diff.abs().max().item(), rms=rms, rel_l2=rel, max_abs_ref=x.abs().max().item()
        )
        assert math.isfinite(rel) and rel < 1.0e-3, (k, result[k])
    return result


def model_step(net, d):
    out = net(d.copy())
    return {
        k: out[k].detach()
        for k in (D.TOTAL_ENERGY_KEY, D.PER_ATOM_ENERGY_KEY, D.FORCE_KEY, D.STRESS_KEY)
    }


def make_op(net, d):
    # Capture the actual tensor-track inputs, same edge order for all backends.
    module = net.model.func.allegro
    captured = {}

    def grab(m, inputs):
        captured.update({k: t.detach() for k, t in inputs[0].items()})

    hook = module.register_forward_pre_hook(grab)
    try:
        model_step(net, d)
    finally:
        hook.remove()
    keys = [module.tensor_basis_in_field, module.tensor_features_in_field, module.scalar_in_field]
    inputs = [captured[k].requires_grad_() for k in keys]
    torch.manual_seed(1701)
    dy = torch.randn(
        len(inputs[0]),
        module.num_scalar_features * (module.num_layers + 1),
        dtype=torch.float32,
        device="cuda",
    )

    def op(net, event=None):
        ag = net.model.func.allegro
        out = ag(captured.copy())[ag.scalar_out_field]
        if event is not None:
            event.record()
        grads = torch.autograd.grad(out, inputs, dy)
        return {"out": out.detach(), **{"d_" + k: t.detach() for k, t in zip(keys, grads)}}

    return op


def measure(nets, step, op, args):
    result = {}
    ref = None
    for name, net in nets.items():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        call = lambda: step(net)
        for _ in range(args.warmup):
            call()
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.repeat):
            ev0, ev1, ev2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            t = time.perf_counter()
            ev0.record()
            if op:
                step(net, ev1)
            else:
                step(net)
            ev2.record()
            torch.cuda.synchronize()
            dt = {"wall_ms": 1e3 * (time.perf_counter() - t), "total_ms": ev0.elapsed_time(ev2)}
            if op:
                dt.update(fwd_ms=ev0.elapsed_time(ev1), bwd_ms=ev1.elapsed_time(ev2))
            samples.append(dt)
        med = {k: statistics.median(x[k] for x in samples) for k in samples[0]}
        print(
            "operator" if op else "model",
            name,
            med,
            "peak GB",
            round(torch.cuda.max_memory_allocated() / 1e9, 3),
            flush=True,
        )
        result[name] = dict(
            median=med, samples=samples, peak_allocated_bytes=torch.cuda.max_memory_allocated()
        )
    for name, net in nets.items():
        current = step(net)
        if ref is None:
            ref = current
            result[name]["reference"] = True
        else:
            result[name]["errors"] = check(ref, current)
            print(
                "max_abs",
                name,
                {k: t["max_abs"] for k, t in result[name]["errors"].items()},
                flush=True,
            )
        del current
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", default=oam_medium.NAME, help="Official Allegro-OAM-M 0.2 archive")
    p.add_argument("--n", type=int, default=320, choices=[320, 1000, 2000, 4000, 5000, 10000])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=9)
    p.add_argument(
        "--backends", nargs="+", choices=["eager", "cueq", "xl"], default=["eager", "xl"]
    )
    p.add_argument("--model-only", action="store_true")
    p.add_argument("--out", default="bench.json")
    args = p.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        p.error("repeat must be positive and warmup must be nonnegative")
    set_global_state()
    packages = ["nequip", "nequip-allegro", "e3nn", "numpy", "scipy"]
    if "cueq" in args.backends:
        packages.extend(["cuequivariance", "cuequivariance-torch"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(17)
    nets, types = modules(args.backends, args.package)
    d, sha = graph(args.n, types)
    meta = dict(
        args=vars(args),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        python=sys.version.split()[0],
        versions={k: metadata.version(k) for k in packages},
        edges=d[D.EDGE_INDEX_KEY].shape[1],
        graph_sha256=sha,
        package_sha256=oam_medium.SHA256,
    )
    print(meta, flush=True)
    record = dict(meta=meta)
    out = Path(args.out)
    record["model"] = measure(nets, lambda net: model_step(net, d), False, args)
    out.write_text(json.dumps(record, indent=2))
    if not args.model_only:
        op = make_op(next(iter(nets.values())), d)
        record["operator"] = measure(nets, op, True, args)
        out.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
