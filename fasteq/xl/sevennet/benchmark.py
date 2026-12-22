#!/usr/bin/env python3
"""Eager, frozen SevenNet-0 E/F/stress and isolated convolution replay.

Example:
python -m fasteq.xl.sevennet.benchmark --backend cueq --cueq-table --matched --sizes 320 --iters 3 --reps 2 --out smoke
python -m fasteq.xl.sevennet.benchmark --backend luna --matched --out run
python -m fasteq.xl.sevennet.benchmark --backend fasteq --out run
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import time
import traceback

import numpy as np
import torch
import sevenn._keys as K
from sevenn.calculator import SevenNetCalculator

SIZES = {
    320: (4, 4, 4),
    10000: (10, 10, 20),
    20000: (10, 16, 25),
    40000: (20, 20, 20),
    60000: (20, 20, 30),
}


def repetitions(n):
    if n in SIZES:
        return SIZES[n]
    if n < 5 or n % 5:
        raise ValueError("Use multiples of 5 for SrTiO3")
    a = n // 5
    i = int(round(a ** (1 / 3)))
    while a % i:
        i -= 1
    j = math.isqrt(a // i)
    while (a // i) % j:
        j -= 1
    return (i, j, a // i // j)


def graph(n, cutoff, seed, directory):
    """Periodic pair list sorted by (receiver, sender). No skin or padding."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"sto_v1_{seed}_{n}_{cutoff:g}.npz"
    if not path.exists():
        reps = repetitions(n)
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
        pos = (np.indices(reps).reshape(3, -1).T[:, None, :] + basis).reshape(-1, 3) * 3.905
        pos += np.random.default_rng(seed).normal(0, 0.01, pos.shape)
        z = np.tile([38, 22, 8, 8, 8], n // 5).astype(np.int64)
        box = np.array(reps) * 3.905
        if min(box) > 2 * cutoff:
            from scipy.spatial import cKDTree

            tree = cKDTree(pos % box, boxsize=box)
            pairs = tree.query_pairs(cutoff, output_type="ndarray")
            i, j = pairs.T
            dst, src = np.concatenate([i, j]), np.concatenate([j, i])
            diff = pos[src] - pos[dst]
            diff -= np.rint(diff / box) * box
        else:
            from ase.neighborlist import primitive_neighbor_list

            dst, src, diff = primitive_neighbor_list(
                "ijD", [True] * 3, np.diag(box), pos, cutoff, self_interaction=False
            )
        order = np.lexsort((src, dst))
        idx = np.stack((dst[order], src[order])).astype(np.int64, copy=False)
        vec = diff[order].astype(np.float32)
        tmp = path.with_suffix(f".{os.getpid()}.npz")
        np.savez(tmp, z=z, pos=pos, box=box, idx=idx, vec=vec)
        os.replace(tmp, path)
    with np.load(path, allow_pickle=False) as file:
        a = {key: np.ascontiguousarray(file[key]) for key in ("z", "pos", "box", "idx", "vec")}
    assert a["idx"].shape == (2, len(a["vec"])) and len(a["z"]) == n
    h = hashlib.sha256()
    for x in a.values():
        h.update(memoryview(x).cast("B"))
    return a, h.hexdigest()


def make_model(args):
    for key in ("CUEQ", "LUNATP", "FLASH", "OEQ", "FUSED"):
        os.environ["SEVENNET_ENABLE_" + key] = "0"
    os.environ["CUEQ_USE_SCATTER_FUSION"] = "1"
    os.environ["CUEQ_TP_METHOD"] = "uniform_1d"
    calc = SevenNetCalculator(
        model=args.model,
        device="cuda",
        modal=args.modal,
        enable_cueq=args.backend == "cueq",
        enable_lunatp=args.backend == "luna",
        cuda_graph=False,
        fused=False,
        radial_table=args.backend == "fasteq",
        radial_r_min=0.0,
        radial_knots=None,
    )
    model = calc.model

    def convs():
        return {k: v for k, v in model._modules.items() if k.endswith("_convolution")}

    before = convs()
    assert before and not any(p.requires_grad for p in model.parameters())
    if args.backend == "luna":
        # Use the official Hermite path without folding the first layer's two linears.
        from sevenn.nn.lunatp_fused import fuse_radial_conv

        changed = fuse_radial_conv(model, knots=None, r_min=0.0)
        assert all(
            k in changed
            and type(m).__name__ == "LunaTPFusedRadialConvolution"
            and abs(m.table_inv_h - 500.0) < 0.01
            for k, m in convs().items()
        ), changed
    elif args.backend == "cueq":
        for name, layer in before.items():
            assert "cueq" in type(layer.convolution).__name__.lower(), (
                name,
                type(layer.convolution),
            )
        if args.cueq_table:
            from sevenn.nn.radial_table import tabulate_radial

            changed = tabulate_radial(model, r_min=0.0, kernel=True)
            assert set(changed) == set(before)
    elif args.backend == "fasteq":
        from .adapter import install

        for layer in before.values():
            assert abs(layer.weight_nn.inv_h - 500.0) < 0.01
        install(calc)
        assert list(convs()) == list(before)
    if args.backend in ("cueq", "fasteq") and getattr(args, "luna_rest", False):
        if args.backend == "cueq" and not args.cueq_table:
            raise ValueError("LunaTP geometry requires a distance table")
        replacements = convs()
        calc = SevenNetCalculator(
            model=args.model,
            device="cuda",
            modal=args.modal,
            enable_lunatp=True,
            cuda_graph=False,
            fused=False,
            radial_table=False,
        )
        model = calc.model
        from sevenn.nn.lunatp_fused import fuse_radial_conv

        changed = fuse_radial_conv(model, knots=None, r_min=0.0)
        assert "edge_embedding" in changed and list(convs()) == list(replacements)
        model._modules.update(replacements)
    elif args.backend in ("cueq", "luna") and getattr(args, "matched", False):
        replacements = convs()
        calc = SevenNetCalculator(
            model=args.model,
            device="cuda",
            modal=args.modal,
            cuda_graph=False,
            fused=False,
            radial_table=False,
        )
        model = calc.model
        assert list(convs()) == list(replacements)
        model._modules.update(replacements)
    model.eval().requires_grad_(False)
    names = {k: type(v).__module__ + "." + type(v).__name__ for k, v in convs().items()}
    print("Convolutions:", names, flush=True)
    return calc, names


def make_data(calc, a, args):
    z = torch.from_numpy(a["z"]).cuda()
    idx = torch.from_numpy(a["idx"]).cuda()
    data = {
        K.NODE_FEATURE: z,
        K.ATOMIC_NUMBERS: z,
        K.POS: torch.from_numpy(a["pos"]).float().cuda(),
        K.EDGE_IDX: idx,
        K.EDGE_VEC: torch.from_numpy(a["vec"]).cuda(),
        K.CELL_VOLUME: torch.tensor(float(a["box"].prod()), device="cuda"),
        K.NUM_ATOMS: torch.tensor(len(z), device="cuda"),
    }
    if args.modal:
        data[K.DATA_MODALITY] = args.modal
    if args.backend == "luna":
        from sevenn.nn.lunatp_helper import prepare_graph, PREPARED_GRAPH_KEY

        data[PREPARED_GRAPH_KEY] = prepare_graph(idx, len(z))
    return data


def device_status():
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    fields = {}
    for arg, name in [
        ("gpu=memory.used,utilization.gpu,clocks.sm,power.draw", "gpu"),
        ("compute-apps=pid", "other_processes"),
    ]:
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "-i", card, "--query-" + arg, "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            fields[name] = (
                raw if name == "gpu" else sum(int(p) != os.getpid() for p in raw.splitlines())
            )
        except Exception:
            fields[name] = None
    return fields


def peak():
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 4)


def events(n):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    for e in ev:
        e.record()
    torch.cuda.synchronize()
    return ev


def bench_model(calc, data, args, out):
    torch.cuda.reset_peak_memory_stats()

    def evaluate():
        result = calc.output_to_results(calc.model(data.copy()))
        torch.cuda.synchronize()
        return result

    reference = evaluate()
    keep = {k: np.asarray(reference[k]) for k in ("energy", "energies", "forces", "stress")}
    assert all(np.isfinite(v).all() for v in keep.values())
    assert keep["forces"].shape == (len(data[K.ATOMIC_NUMBERS]), 3) and keep["stress"].shape == (
        6,
    )
    np.savez(out.with_suffix(".npz"), **keep)
    del reference
    for _ in range(args.warmup):
        evaluate()
    timed = []
    # Device events measure model execution separately from CPU result packing.
    start, stop = events(2)
    for rep in range(args.reps):
        pre = device_status()
        evaluate()
        wall, dev = [], []
        for _ in range(args.iters):
            t = time.perf_counter_ns()
            start.record()
            raw = calc.model(data.copy())
            stop.record()
            calc.output_to_results(raw)
            del raw
            torch.cuda.synchronize()
            wall.append((time.perf_counter_ns() - t) / 1e6)
            dev.append(start.elapsed_time(stop))
        timed.append(dict(wall_ms=wall, gpu_ms=dev, pre=pre, post=device_status()))
        print(out.stem, "model", rep, round(st.median(wall), 4), "ms", pre, flush=True)
    return dict(
        wall_ms=st.median(st.median(r["wall_ms"]) for r in timed),
        gpu_ms=st.median(st.median(r["gpu_ms"]) for r in timed),
        peak_GiB=peak(),
        energy=float(keep["energy"]),
        raw=timed,
    )


def get_inputs(model, data):
    """Capture only the live per-conv tensor inputs, never the preceding graph."""
    captured = {}
    with torch.no_grad():
        state = model._preprocess(data.copy())
        for name, layer in model._modules.items():
            if name.endswith("_convolution"):
                captured[name] = (layer, state.copy())
            if name == "force_output":
                break
            state = layer(state)
    return captured


def replay_inputs(data, first, table):
    # Keep object aliases, e.g. the LunaTP knot ID cache tests Python object identity.
    keys = [K.EDGE_ATTR, K.EDGE_LENGTH if table else K.EDGE_EMBEDDING]
    if not first:
        keys.insert(0, K.NODE_FEATURE)
    leaves = [data[k].detach().requires_grad_(True) for k in keys]
    aliases = {id(data[k]): leaf for k, leaf in zip(keys, leaves)}
    state = {k: aliases.get(id(value), value) for k, value in data.items()}
    if first:
        state[K.NODE_FEATURE] = data[K.NODE_FEATURE].detach()
    return state, leaves, keys


def measure_layer(layer, state, leaves, keys, args, seed):
    def forward():
        return layer(state.copy())[K.NODE_FEATURE]

    sample = forward()
    dy = torch.randn(
        sample.shape,
        device="cuda",
        dtype=sample.dtype,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    out_dim = list(sample.shape)
    del sample

    def backward(y):
        return torch.autograd.grad(y, leaves, dy)

    test = backward(forward())
    assert all(torch.isfinite(g).all().item() for g in test)
    del test
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    a, b, c = events(3)
    for _ in range(args.warmup):
        backward(forward())
    raw = []
    for rep in range(args.reps):
        fw, bw = [], []
        for _ in range(args.iters):
            a.record()
            y = forward()
            b.record()
            g = backward(y)
            c.record()
            c.synchronize()
            fw.append(a.elapsed_time(b))
            bw.append(b.elapsed_time(c))
            del y, g
        raw.append(dict(fwd_ms=fw, bwd_ms=bw))
    return dict(
        fwd_ms=st.median(st.median(x["fwd_ms"]) for x in raw),
        bwd_ms=st.median(st.median(x["bwd_ms"]) for x in raw),
        peak_GiB=peak(),
        input_shape=list(state[K.NODE_FEATURE].shape),
        output_shape=out_dim,
        grad_keys=keys,
        raw=raw,
    )


def run(calc, names, n, args):
    tag = args.backend + ("_table" if args.cueq_table else "")
    out = args.out / f"{tag}_{n}"
    g, sha = graph(n, calc.cutoff, args.seed, args.graphs)
    data = make_data(calc, g, args)
    info = dict(
        n=n,
        backend=tag,
        edges=len(g["vec"]),
        cutoff=calc.cutoff,
        graph_sha256=sha,
        matched=args.matched or (args.backend == "fasteq" and not args.luna_rest),
        luna_rest=args.luna_rest or (args.backend == "luna" and not args.matched),
        packed=os.environ.get("FE7_PACK", "0"),
        modules={
            k: type(v).__module__ + "." + type(v).__name__ for k, v in calc.model._modules.items()
        },
        model=args.model,
        layers=names,
        seed=args.seed,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        iters=args.iters,
        reps=args.reps,
        warmup=args.warmup,
    )
    print(out.stem, "edges", len(g["vec"]), "graph", sha[:12], flush=True)
    del g

    def save():
        path = out.with_suffix(".json")
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(info, indent=2), encoding="utf8")
        os.replace(tmp, path)

    save()
    if not args.conv_only:
        try:
            info["inference"] = bench_model(calc, data, args, out)
        except torch.cuda.OutOfMemoryError as e:
            info["model_oom"] = str(e)
            print(out.stem, "inference OOM", str(e)[:190], flush=True)
        save()
        gc.collect()
        torch.cuda.empty_cache()
    if not args.model_only:
        table = args.cueq_table or args.backend in ("luna", "fasteq")
        try:
            captured = get_inputs(calc.model, data)
            conv = info["conv"] = {}
            assert list(captured) == list(names)
            info["conv_pre"] = device_status()
            for i, (name, (layer, dct)) in enumerate(captured.items()):
                state, leaves, keys = replay_inputs(dct, i == 0, table)
                rec = measure_layer(layer, state, leaves, keys, args, args.seed + i)
                conv[name] = rec
                print(out.stem, name, round(rec["fwd_ms"], 4), round(rec["bwd_ms"], 4), flush=True)
                save()
            info["conv_post"] = device_status()
            for key in ("fwd_ms", "bwd_ms"):
                info[key] = sum(v[key] for v in conv.values())
            info["conv_ms"] = info["fwd_ms"] + info["bwd_ms"]
        except torch.cuda.OutOfMemoryError as e:
            info["conv_oom"] = str(e)
            print(out.stem, "conv replay OOM", str(e)[:190], flush=True)
    save()
    print(
        out.stem,
        "summary",
        info.get("fwd_ms"),
        info.get("bwd_ms"),
        info.get("inference", {}).get("wall_ms"),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cueq", "luna", "fasteq", "e3nn"], required=True)
    parser.add_argument("--model", default="7net-0")
    parser.add_argument("--modal")
    parser.add_argument("--sizes", nargs="+", type=int, default=[10000, 20000, 40000, 60000])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--graphs", type=Path, default=Path("graphs"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--iters", type=int, default=9)
    parser.add_argument("--cueq-table", action="store_true")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--luna-rest",
        action="store_true",
        help="use LunaTP non-convolution modules for all backends",
    )
    comparison.add_argument(
        "--matched",
        action="store_true",
        help="install only accelerated conv modules, keep the same e3nn backbone",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model-only", action="store_true")
    mode.add_argument("--conv-only", action="store_true")
    args = parser.parse_args()
    if args.cueq_table and args.backend != "cueq":
        parser.error("--cueq-table applies to --backend cueq only")
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if args.reps <= 0 or args.iters <= 0 or args.warmup < 0:
        parser.error("Use positive reps and iters and a nonnegative warmup")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    calc, names = make_model(args)
    for n in args.sizes:
        gc.collect()
        torch.cuda.empty_cache()
        run(calc, names, n, args)


if __name__ == "__main__":
    main()
