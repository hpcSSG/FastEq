"""Validate XL MP-0 on one or more disjoint graph archives with EFS references."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def load_graph(paths):
    batches = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            batches.append(dict(data))

    def cat(key):
        return np.concatenate([g[key] for g in batches])

    receivers, senders, shifts = [], [], []
    start = 0
    for g in batches:
        edges = g["raw"]
        n = edges.size // 5
        if edges.ndim != 1 or edges.size != n * 5:
            raise ValueError("Expected flat periodic COO")
        receivers.append(edges[:n] + start)
        senders.append(edges[n:2*n] + start)
        shifts.append(edges[2*n:])
        start += len(g["x"])
    raw = np.concatenate(receivers + senders + shifts).astype(np.int32)
    topology = cat("sizes").astype(np.int32), cat("z").astype(np.int32), raw
    reference = {k: cat(k).astype(np.float64) for k in ("energy", "forces", "stress")}
    return cat("x").astype("d"), cat("h").astype("d").reshape(-1, 3, 3), topology, reference


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import engine
    import torch

    os.environ.update(XL_MP_CUDA="1", XL_A1_FUSED="1", XL_R1_TILE="0",
                      XL_RADIAL="spline4096" if args.mode == "spline4096" else "spline")
    os.environ.pop("XL_MP_CUDA_SKIP", None)
    x, h, topology, reference = load_graph(args.graphs)
    backend = "native" if args.mode == "native" else "horner"
    calc, info = engine.load_model(args.model.resolve(), backend, args.cache.resolve())
    runner = engine.SegmentedMACE(calc)
    try:
        output = runner.evaluate(x, h, topology)
        results = dict(mode=args.mode, nodes=len(x), crystals=len(h),
                       edges=len(topology[2]) // 5, module=info["sha"])
        for (key, expected), observed in zip(reference.items(), output):
            delta = observed - expected.reshape(observed.shape)
            rel = np.linalg.norm(delta) / max(np.linalg.norm(expected), 1.e-30)
            results[key] = dict(relative_l2=float(rel), max_abs=float(abs(delta).max()))
            if not np.isfinite(rel) or (args.mode == "spline4096" and rel > args.tolerance):
                raise RuntimeError(f"{key} accuracy check failed: {rel}")
        for _ in range(5):
            runner.evaluate(x, h)
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(30):
            start = time.perf_counter()
            runner.evaluate(x, h)
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter() - start) * 1.e3)
        if args.mode == "spline4096" and runner.spline.calls != runner.calls:
            raise RuntimeError("Missing spline dispatch")
        results["median_ms"] = float(np.median(elapsed))
        print(json.dumps(results, indent=2))
    finally:
        runner.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["native", "horner", "spline4096"])
    parser.add_argument("model", type=Path)
    parser.add_argument("graphs", nargs="+", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1.e-5)
    run(parser.parse_args())
    gc.collect()
    from symmetrix import symmetrix as native
    if native._kokkos_live_object_count() == 0:
        native._finalize_kokkos()
