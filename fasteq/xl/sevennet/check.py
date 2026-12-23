"""Compare five FastEq-XL convolutions against e3nn on identical FP32 tensors.

python -m fasteq.xl.sevennet.check --n 320 --mlp --out checks.json

The e3nn table path shares the exact coefficient buffers used to build the
FastEq-XL modules. --mlp additionally checks the original radial network and
backpropagates through its embedding to the independent distance input.
"""
import argparse
import json
import os
from pathlib import Path

import torch
import sevenn._keys as K
from sevenn.calculator import SevenNetCalculator

from . import benchmark
from .adapter import install


def error(actual, reference):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype
    a = actual.detach().double()
    b = reference.detach().double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = a - b
    return dict(
        shape=list(b.shape),
        ref_max_abs=b.abs().max().item(),
        max_abs=diff.abs().max().item(),
        rms=diff.square().mean().sqrt().item(),
        rel_l2=(diff.norm() / b.norm().clamp_min(1e-30)).item(),
    )


def apply(layer, state, leaves, keys, go, embedding=None):
    # Reuse the exact leaf objects so all implementations see the same values.
    batch = state.copy()
    if embedding is not None:
        r = state[K.EDGE_LENGTH]
        batch[K.EDGE_EMBEDDING] = embedding.basis_function(r) * embedding.cutoff_function(
            r
        ).unsqueeze(-1)
    y = layer(batch)[K.NODE_FEATURE]
    assert y.shape == go.shape and y.dtype == go.dtype
    grads = torch.autograd.grad(y, leaves, grad_outputs=go)
    labels = {K.NODE_FEATURE: "gx", K.EDGE_ATTR: "gsh", K.EDGE_LENGTH: "gr"}
    return {"output": y.detach(), **{labels[k]: g.detach() for k, g in zip(keys, grads)}}


def compare(name, actual, reference):
    assert actual.keys() == reference.keys()
    entries = {k: error(actual[k], reference[k]) for k in actual}
    print(
        name,
        "relative L2",
        " ".join(f'{k}={e["rel_l2"]:.4e}' for k, e in entries.items()),
        "max abs",
        " ".join(f'{k}={e["max_abs"]:.4e}' for k, e in entries.items()),
        flush=True,
    )
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="7net-0")
    p.add_argument("--modal")
    p.add_argument("--n", type=int, default=320)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--graphs", type=Path, default=Path("graphs"))
    p.add_argument("--out", type=Path, default=Path("check7.json"))
    p.add_argument("--mlp", action="store_true", help="also evaluate unmodified e3nn MLP")
    p.add_argument(
        "--limit", type=float, help="fail if any FastEq vs shared table relative L2 exceeds this"
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    args.backend = "e3nn"
    args.cueq_table = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for key in ("CUEQ", "LUNATP", "FLASH", "OEQ", "FUSED"):
        os.environ["SEVENNET_ENABLE_" + key] = "0"
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    calc = SevenNetCalculator(
        model=args.model,
        modal=args.modal,
        device="cuda",
        cuda_graph=False,
        fused=False,
        radial_table=True,
        radial_knots=None,
        radial_r_min=0.0,
    )
    a, sha = benchmark.graph(args.n, calc.cutoff, args.seed, args.graphs)
    data = benchmark.make_data(calc, a, args)
    captured = benchmark.get_inputs(calc.model, data)
    assert len(captured) == 5
    for name, (layer, _) in captured.items():
        assert layer.key_weight_input == K.EDGE_LENGTH
        assert abs(layer.weight_nn.inv_h - 500.0) < 0.01
        assert type(layer.convolution).__module__.startswith("e3nn"), name

    # captured retains the original layer references even after this replacement.
    install(calc)
    calc.model.eval().requires_grad_(False)
    raw = benchmark.make_model(args)[0].model if args.mlp else None
    report = dict(
        model=args.model,
        modal=args.modal,
        n=args.n,
        edges=len(a["vec"]),
        cutoff=calc.cutoff,
        graph_sha256=sha,
        seed=args.seed,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        layers={},
    )
    print("Same-input check", args.n, len(a["vec"]), sha[:12], flush=True)
    for i, (name, (ref, snapshot)) in enumerate(captured.items()):
        fast = calc.model._modules[name]
        assert fast is not ref
        state, leaves, keys = benchmark.replay_inputs(snapshot, False, True)
        go = torch.randn(
            (args.n, ref.convolution.irreps_out.dim),
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(args.seed + i),
        )
        version = [x._version for x in (*leaves, go)]
        table_result = apply(ref, state, leaves, keys, go)
        fast_result = apply(fast, state, leaves, keys, go)
        stats = dict(
            input_shape=list(state[K.NODE_FEATURE].shape),
            dy_seed=args.seed + i,
            table=compare(name + " vs table", fast_result, table_result),
        )
        if raw is not None:
            original = apply(
                raw._modules[name],
                state,
                leaves,
                keys,
                go,
                embedding=raw._modules["edge_embedding"],
            )
            stats["mlp"] = compare(name + " vs MLP", fast_result, original)
            stats["table_vs_mlp"] = compare(name + " table vs MLP", table_result, original)
        if i == 0:
            # Frozen inference skips dE/dx only for convolution 0.
            first, first_leaves, first_keys = benchmark.replay_inputs(snapshot, True, True)
            frozen_result = apply(fast, first, first_leaves, first_keys, go)
            stats["first_frozen"] = compare(
                name + " frozen vs table",
                frozen_result,
                {k: v for k, v in table_result.items() if k != "gx"},
            )
        assert version == [x._version for x in (*leaves, go)], "input modified in place"
        report["layers"][name] = stats
        args.out.write_text(json.dumps(report, indent=2), encoding="utf8")

    report["worst_table_rel_l2"] = worst = max(
        entry["rel_l2"]
        for s in report["layers"].values()
        for mode in ("table", "first_frozen")
        for entry in s.get(mode, {}).values()
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Worst FastEq vs table relative L2", worst, flush=True)
    if args.limit is not None and worst > args.limit:
        raise SystemExit(f"{worst:.6g} exceeds requested limit {args.limit:.6g}")


if __name__ == "__main__":
    main()
