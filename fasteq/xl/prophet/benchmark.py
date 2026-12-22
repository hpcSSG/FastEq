"""Check a stock Prophet inference call before and after replacing its uvu convolutions."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st
import time

import numpy as np
import torch
from ase import Atoms
from prophet.model import Prophet, TPConvolution, load_model
from prophet.graph import preprocess_graph, atomic_numbers_to_indices, dict_to_pytorch_geometric

from .adapter import install, kernels


def physical_inputs(numbers, cutoff, reps):
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    positions = (np.indices(reps).reshape(3, -1).T[:, None, :] + basis).reshape(-1, 3) * 3.905
    positions += np.random.default_rng(17).normal(0, 0.01, positions.shape)
    z = np.tile([38, 22, 8, 8, 8], np.prod(reps))
    a = Atoms(numbers=z, positions=positions, cell=np.array(reps) * 3.905, pbc=True)
    raw = preprocess_graph(a, atomic_numbers_to_indices(numbers), cutoff)
    graph = dict_to_pytorch_geometric(raw).to("cuda")
    return dict(
        species=graph.x,
        positions=graph.positions,
        edge_attr=graph.edge_attr,
        edge_index=graph.edge_index,
        cell=graph.cell,
        n_node=graph.n_node,
        n_edge=graph.n_edge,
        n_graph=torch.zeros(len(z), device="cuda", dtype=torch.long),
    )


def measure(fn, warmup, iters, reps):
    for _ in range(warmup):
        val = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    blocks = []
    for _ in range(reps):
        samples = []
        for _ in range(iters):
            start = time.perf_counter_ns()
            val = fn()
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) / 1.0e6)
        blocks.append(samples)
    result = dict(
        ms=st.median(st.median(b) for b in blocks),
        raw_ms=blocks,
        peak_torch_GiB=torch.cuda.max_memory_allocated() / 2 ** 30,
    )
    print("measurement", result["ms"], result["peak_torch_GiB"], flush=True)
    return tuple(t.detach().clone() for t in val), result


def stats(a, b):
    a, b = a.detach().double(), b.detach().double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Nonfinite outputs")
    delta = a - b
    return dict(
        shape=list(b.shape),
        max_abs=delta.abs().max().item(),
        rmse=delta.square().mean().sqrt().item(),
        rel_l2=(delta.norm() / b.norm().clamp_min(1e-24)).item(),
        ref_max=b.abs().max().item(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--size", nargs=3, type=int, default=(2, 2, 2))
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("prophet_result.json"))
    args = p.parse_args()
    if min(*args.size, args.warmup, args.iters, args.reps) < 1:
        p.error("size, warmup, iters and reps must be positive")
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.checkpoint:
        digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        if digest != "28b21122f4c6c1a7c5fe9bac8a0182edf9d24a7a65a72a9ca80b8d12d4620514":
            raise ValueError("Use verified Prophet-OAME-MBD checkpoint")
        model, config = load_model(args.checkpoint, use_kernel=False)
        numbers = config["atomic_numbers"]
        cfg = {k: config[k] for k in ("model_name", "hidden_irreps", "cutoffs", "n_layers", "lmax")}
    else:
        digest = None
        cfg = dict(hidden_irreps="32x0e + 32x1o + 32x2e", n_layers=3, lmax=2, cutoffs=[3.0, 6.0])
        numbers = [8, 22, 38]
        model = Prophet(n_species=len(numbers), avg_n_neighbors=30.0, layer_norm=True, **cfg)
    print("model ready", cfg, flush=True)
    model = model.cuda().eval().requires_grad_(False)
    x = physical_inputs(numbers, max(cfg["cutoffs"]), args.size)
    n = len(x["species"])
    e = x["edge_index"].shape[1]
    print("graph", n, e, flush=True)
    report = dict(
        model=cfg,
        sha256=digest,
        n=n,
        edges=e,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="FP32",
        warmup=args.warmup,
    )
    fn = lambda: model(**x)
    baseline, report["e3nn"] = measure(fn, args.warmup, args.iters, args.reps)
    print("installing", flush=True)
    report["replaced"] = install(model)
    layers = [m for m in model.modules() if isinstance(m, TPConvolution)]
    print("precompiling", flush=True)
    for i, m in enumerate(layers):
        start = time.perf_counter()
        kernels(m.tp_conv.groups, m.tp_conv.dims, torch.cuda.current_device())
        elapsed = time.perf_counter() - start
        if elapsed > 0.01:
            print("JIT", i, m.tp_conv.dims, elapsed, flush=True)
    fast, report["xl"] = measure(fn, args.warmup, args.iters, args.reps)
    report["speedup"] = report["e3nn"]["ms"] / report["xl"]["ms"]
    report["errors"] = {
        k: stats(a, b) for k, a, b in zip(("node_energy", "forces", "stress"), fast, baseline)
    }
    print("errors", report["errors"], flush=True)
    assert report["replaced"] == len(cfg["cutoffs"]) * cfg["n_layers"]
    report["tp_checks"] = []
    for i in (0, len(layers) // 2, len(layers) - 1):
        conv = layers[i]
        dims = conv.tp_conv.dims
        nx, ny, nz, nw = dims
        n, e = 11, 97
        s, r = torch.randint(n - 1, (2, e), device="cuda")
        x0, sh, w = [
            torch.randn((count, width), device="cuda", requires_grad=True)
            for count, width in ((n, nx), (e, ny), (e, nw))
        ]
        dy = torch.randn((n, nz), device="cuda")

        def apply(xl):
            if xl:
                v = conv.tp_conv(x0, sh, w, r, s)
            else:
                v = x0.new_zeros((n, nz))
                v.index_add_(0, r, conv.tp(x0[s], sh, w))
            return (v,) + torch.autograd.grad(v, (x0, sh, w), dy)

        before = apply(False)
        after = apply(True)
        diffs = {k: stats(a, b) for k, a, b in zip(("output", "gx", "gsh", "gw"), after, before)}
        print("tp", i, dims, [v["rel_l2"] for v in diffs.values()], flush=True)
        report["tp_checks"].append(dict(index=i, dims=dims, differences=diffs))
    args.out.write_text(json.dumps(report, indent=2))
    assert max(s["rel_l2"] for d in report["tp_checks"] for s in d["differences"].values()) < 1e-5
    assert report["errors"]["forces"]["rel_l2"] < 1e-3


if __name__ == "__main__":
    main()
