"""Check NequIP-OAM-M energies, forces, stresses and per-layer gradients."""
import argparse
from hashlib import sha256
import importlib.metadata as meta
from pathlib import Path
from statistics import median
from time import perf_counter
import json
import cupy
import numpy as np
from scipy.spatial import cKDTree
import torch
from nequip.utils.global_state import set_global_state
from nequip.model import ModelFromPackage
from nequip.data import AtomicDataDict as K
from .adapter import install


PACKAGE = "NequIP-OAM-M-0.2.nequip.zip"
SHA256 = "5acc555985feda2857c91fa7095bb3bb3e1cdd67f3bed0d8668df812b87da409"


def data_for(reps, cutoff, types):
    basis = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
    )
    ijk = np.indices(reps).reshape(3, -1).T
    xyz = (ijk[:, None, :] + basis).reshape(-1, 3) * 3.905
    xyz += np.random.default_rng(17).normal(scale=0.01, size=xyz.shape)
    labels = np.tile([types.index(el) for el in ["Sr", "Ti", "O", "O", "O"]], len(ijk))
    box = np.array(reps) * 3.905
    if min(box) <= 2 * cutoff:
        raise ValueError("Periodic box must exceed twice the cutoff")
    pairs = cKDTree(xyz % box, boxsize=box).query_pairs(cutoff, output_type="ndarray")
    dst, src = np.concatenate((pairs, pairs[:, ::-1])).T
    perm = np.lexsort((src, dst))
    dst, src = dst[perm], src[perm]
    shift = -np.rint((xyz[src] - xyz[dst]) / box)
    data = {
        K.POSITIONS_KEY: xyz,
        K.CELL_KEY: np.diag(box)[None, :, :],
        K.ATOM_TYPE_KEY: labels,
        K.EDGE_INDEX_KEY: np.stack([dst, src]),
        K.EDGE_CELL_SHIFT_KEY: shift,
    }
    return {k: torch.tensor(v, device="cuda") for k, v in data.items()}


def errors(x, y):
    x, y = x.detach().double(), y.detach().double()
    if x.shape != y.shape or not (x.isfinite().all() and y.isfinite().all()):
        raise ValueError("Non-finite result or wrong shape")
    delta = y - x
    return dict(
        max_abs=delta.abs().max().item(),
        rms=delta.square().mean().sqrt().item(),
        rel_l2=(delta.norm() / x.norm().clamp_min(1e-30)).item(),
    )


def benchmark(fn, warmup, repeat, split=False):
    samples = []
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeat):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start = perf_counter()
        events[0].record()
        if split:
            fn(events[1])
        else:
            fn()
        events[2].record()
        torch.cuda.synchronize()
        ms = dict(wall=1000 * (perf_counter() - start), total=events[0].elapsed_time(events[2]))
        if split:
            ms.update(fwd=events[0].elapsed_time(events[1]), bwd=events[1].elapsed_time(events[2]))
        samples.append(ms)
    return dict(
        median_ms={k: median(s[k] for s in samples) for k in samples[0]},
        samples_ms=samples,
        allocated_peak_MiB=torch.cuda.max_memory_allocated() / 2 ** 20,
    )


def outputs(d):
    return {
        k: d[k].detach().clone()
        for k in (K.TOTAL_ENERGY_KEY, K.PER_ATOM_ENERGY_KEY, K.FORCE_KEY, K.STRESS_KEY)
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", default=PACKAGE, help="Official NequIP OAM-M 0.2 package")
    p.add_argument("--reps", type=int, nargs=3, default=[4] * 3)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--repeat", type=int, default=11)
    p.add_argument("--output", default="result.json")
    p.add_argument("--model-only", action="store_true")
    p.add_argument(
        "--cueq",
        action="store_true",
        help="use the packaged NequIP enable_CuEquivariance modifier for the reference",
    )
    args = p.parse_args()
    set_global_state(allow_tf32=False)
    torch.manual_seed(17)
    if sha256(Path(args.package).read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected package digest")
    model = ModelFromPackage(args.package)["sole_model"].eval().requires_grad_(False)
    if args.cueq:
        tp = model.model.func.layer0_convnet.conv.tp_scatter
        model = tp.enable_CuEquivariance(model).eval().requires_grad_(False)
    model.cuda()
    seq = model.model.func
    r_max = float(seq.edge_norm.r_max)
    data = data_for(args.reps, r_max, model.type_names)
    n = len(data[K.POSITIONS_KEY])
    ei = data[K.EDGE_INDEX_KEY]
    res = dict(
        package=args.package,
        sha256=SHA256,
        args=vars(args),
        atoms=n,
        edges=ei.size(1),
        cutoff=r_max,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        baseline=("NequIP eager cuEq fused_tp" if args.cueq else "NequIP eager e3nn"),
        layers=[],
        model={},
        versions={k: meta.version(k) for k in ("nequip", "e3nn")},
        dtype={k: str(v.dtype) for k, v in data.items()},
        tf32=torch.backends.cuda.matmul.allow_tf32,
        sorted_dst=bool((ei[0, 1:] >= ei[0, :-1]).all()),
    )
    res["versions"]["cupy"] = cupy.__version__
    assert not res["tf32"] and res["sorted_dst"]
    if args.cueq:
        for k in ("cuequivariance", "cuequivariance-torch"):
            res["versions"][k] = meta.version(k)
    print(res)

    def bench(fn, split=False):
        return benchmark(fn, args.warmup, args.repeat, split)

    call = lambda: model(data.copy())
    blocks = [v.conv for k, v in seq.named_children() if k.endswith("_convnet")]
    res["scatter"] = [type(b.tp_scatter).__name__ for b in blocks]
    assert all(b.tp_scatter.model_dtype == torch.float32 for b in blocks)
    assert all(("CuEquivariance" in name) == args.cueq for name in res["scatter"])
    if args.cueq:
        assert all(
            type(b.tp_scatter.tp_conv.m).__name__ == "SegmentedPolynomialFusedTP" for b in blocks
        )
    captured = {}
    hooks = []
    if not args.model_only:

        def save_x(i):
            def hook(mod, inp, kw):
                captured[i] = kw["x"].detach().clone()

            return hook

        def save_edge(mod, inp):
            d = inp[0]
            for k in (K.NORM_LENGTH_KEY, K.EDGE_ATTRS_KEY):
                captured[k] = d[k].detach().clone()

        hooks.append(blocks[0].register_forward_pre_hook(save_edge))
        for i, b in enumerate(blocks):
            hooks.append(b.tp_scatter.register_forward_pre_hook(save_x(i), with_kwargs=True))
    ref = outputs(call())
    res["dtype"].update({str(k): str(v.dtype) for k, v in captured.items()})
    if not args.model_only:
        assert captured[K.EDGE_ATTRS_KEY].dtype == torch.float32
        assert captured[K.NORM_LENGTH_KEY].dtype == torch.float64
        assert all(captured[i].dtype == torch.float32 for i in range(len(blocks)))
    for h in hooks:
        h.remove()
    res["model"]["reference"] = bench(call)
    print("ref", res["model"]["reference"]["median_ms"])
    install(model)
    got = outputs(call())
    res["model"]["error"] = {k: errors(ref[k], got[k]) for k in ref}
    print("error", res["model"]["error"])
    res["model"]["xl"] = bench(call)
    print("xl", res["model"]["xl"]["median_ms"])
    if not args.model_only:
        xl = [v.conv.tp for k, v in seq.named_children() if k.endswith("_convnet")]
        y = captured[K.EDGE_ATTRS_KEY].requires_grad_()
        t = captured[K.NORM_LENGTH_KEY].requires_grad_()
        for i, (b, op) in enumerate(zip(blocks, xl)):
            x = captured[i].requires_grad_()
            cot = torch.randn((n, op.nz), device=x.device, dtype=x.dtype)

            def run(fast, mark=None):
                if fast:
                    z = op(x, y, t.float(), ei)
                else:
                    emb = seq.factor(seq.bessel_encode({K.NORM_LENGTH_KEY: t}))[
                        K.EDGE_EMBEDDING_KEY
                    ]
                    z = b.tp_scatter(
                        x=x,
                        edge_attr=y,
                        edge_weight=b.edge_mlp(emb),
                        edge_dst=ei[0],
                        edge_src=ei[1],
                    )
                if mark is not None:
                    mark.record()
                gx, gy, gt = torch.autograd.grad(z, (x, y, t), grad_outputs=cot)
                return dict(out=z.detach(), dx=gx, dsh=gy, dt=gt)

            first, second = run(False), run(True)
            item = dict(
                index=i,
                nx=op.nx,
                ny=op.ny,
                nz=op.nz,
                weights=op.coef.shape[1],
                error={k: errors(first[k], second[k]) for k in first},
            )
            for who, fast in [("reference", False), ("xl", True)]:
                item[who] = bench(lambda mark=None: run(fast, mark), True)
            res["layers"].append(item)
            print(
                "layer", i, item["error"], item["reference"]["median_ms"], item["xl"]["median_ms"]
            )
    Path(args.output).write_text(json.dumps(res, indent=2) + "\n")
    assert res["model"]["error"][K.FORCE_KEY]["rel_l2"] < 1.0e-3
    assert res["model"]["error"][K.PER_ATOM_ENERGY_KEY]["max_abs"] < 1.0e-4
    assert res["model"]["error"][K.STRESS_KEY]["max_abs"] < 1.0e-4
    for layer in res["layers"]:
        assert all(e["rel_l2"] < 1.0e-4 for e in layer["error"].values())


if __name__ == "__main__":
    main()
