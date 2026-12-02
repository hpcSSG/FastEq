"""Replay MACE-OFF23 operators with checkpoint-derived tensor layouts."""
from argparse import SUPPRESS
from contextlib import ExitStack
import functools
from pathlib import Path
import sys
from unittest.mock import patch

from _operator_sweep import (
    ROOT, all_floating_arguments, describe, parser, run_worker, runtime, sweep, validate_args, write,
)


def capture(torch, args, device, scale, dtype, cuet, mace, cfg):
    from mace_bench_new import build_water_box, prepare_model_input

    original_config = cfg.__init__
    cls = cuet.SegmentedPolynomial
    original_poly = cls.__init__

    @functools.wraps(original_config)
    def enable_fusion(self, *positional, **keywords):
        keywords["conv_fusion"] = True
        original_config(self, *positional, **keywords)

    @functools.wraps(original_poly)
    def set_cwtp_route(self, polynomial, *positional, **keywords):
        cwtp = (keywords.get("method") == "uniform_1d" and not keywords.get("op_name")
                and polynomial.num_inputs == 3 and polynomial.num_outputs == 1)
        if cwtp:
            keywords.update(op_name="cwtp", use_flageq=True)
        original_poly(self, polynomial, *positional, **keywords)
        if cwtp and not hasattr(self.m, "buffer_num_segments"):
            descriptor = polynomial.operations[0][1]
            self.m.buffer_num_segments = [op.num_segments for op in descriptor.operands]
            self.m.operand_extent = next(iter(descriptor.get_dims("u")))

    checkpoint = args.model_dir / f"MACE-OFF23_{scale}.model"
    with ExitStack() as setup:
        setup.enter_context(patch.object(cfg, "__init__", enable_fusion))
        if device.type == "flagos":
            setup.enter_context(patch.object(cls, "__init__", set_cwtp_route))
        calculator = mace.MACECalculator(model_paths=str(checkpoint), device=str(device),
                                         default_dtype=dtype, compile_mode=None, enable_cueq=True)
    atoms = build_water_box(4, seed=1238)
    model, batch, edges = prepare_model_input(atoms, calculator)
    model.eval().requires_grad_(False)
    sites = {}

    def operator(name, module):
        if name.endswith(".conv_tp"):
            if not isinstance(module, cls) or not hasattr(module, "original_forward"):
                raise RuntimeError(f"{name} is not the fused CWTP wrapper")
            return "cwtp"
        if isinstance(module, cuet.SymmetricContraction):
            return "stc"
        if isinstance(module, cuet.Linear):
            return "equi-linear"
        if isinstance(module, cuet.FullyConnectedTensorProduct):
            return "fctp"

    def record(name, family):
        def hook(module, positional, keywords, result):
            sites[name] = family, module, positional, keywords, describe(torch, result)
        return hook

    with ExitStack() as hooks, torch.no_grad():
        for name, module in model.named_modules():
            family = operator(name, module)
            if family in args.operators:
                handle = module.register_forward_hook(record(name, family), with_kwargs=True)
                hooks.callback(handle.remove)
        model(dict(batch), training=False, compute_force=False, compute_virials=False,
              compute_stress=False)
    if {entry[0] for entry in sites.values()} != set(args.operators):
        raise RuntimeError(f"could not capture every requested operator in {scale}: {list(sites)}")
    return sites, len(atoms), edges


def replay(torch, api, device, args, stream, identity, site, n0, e0):
    family, module, sample_args, sample_kwargs, output = site
    identity.update(operator=family, prototype_atoms=n0, prototype_edges=e0,
                    prototype_inputs=describe(torch, [sample_args, sample_kwargs]),
                    prototype_outputs=output)
    if family == "cwtp":
        if (len(sample_args) < 4 or not torch.is_tensor(sample_args[3])
                or sample_args[3].dtype not in (torch.int32, torch.int64)
                or tuple(sample_args[3].shape) != (2, e0)):
            raise RuntimeError(f"unexpected fused CWTP edge index: {identity['site']}")
        identity["gradient_input_policy"] = "all_floating_arguments"
    if device.type == "flagos":
        configure_flagos_linear(torch, device, family, module)

    def build(n):
        e = (n * e0 + n0 - 1) // n0

        def resize(value):
            if torch.is_tensor(value) and value.ndim and value.shape[0] in (n0, e0):
                rows = n if value.shape[0] == n0 else e
                ids = torch.arange(rows, device=device).remainder(value.shape[0])
                return value.index_select(0, ids)
            return value

        positional = [resize(value) for value in sample_args]
        keywords = {key: resize(value) for key, value in sample_kwargs.items()}
        if family == "cwtp":
            edge = torch.arange(e, device=device)
            positions = sample_args[3].index_select(1, edge.remainder(e0))
            positional[3] = (positions + (edge // e0) * n0).remainder(n)
        def backend():
            return getattr(module, "_benchmark_backend", None) or getattr(module, "backend_selected", None) or getattr(
                getattr(module, "f", None), "backend_selected", None
            ) or str(getattr(module, "method", type(module).__name__))

        if family == "cwtp":
            positional, keywords, targets = all_floating_arguments(torch, positional, keywords)
        else:
            # Species indicators and internal model parameters are fixed.
            positional[0] = positional[0].detach()
            targets = {"args[0]": positional[0]}
        return (lambda: module(*positional, **keywords),
                {"edges": e, "args": positional, "kwargs": keywords}, backend, targets)

    sweep(torch, api, device, args, stream, identity, build)


def configure_flagos_linear(torch, device, family, module):
    if family not in ("equi-linear", "fctp") or not module.internal_weights or not module.shared_weights:
        return
    previous = module.f
    if family == "fctp":
        from onehot_mace_candidate import FlagEqFCTP

        module.f = FlagEqFCTP(previous.polynomial, previous, module.weight.dtype,
                              trusted_one_hot=True).to(device)
        module._benchmark_backend = "triton_fctp_onehot"
    elif module.weight_classes == 1:
        from csrc._triton.ops.so3_linear import (
            apply_equi_linear_gemm, fast_equi_linear, pack_equi_linear_gemm, prepare_equi_linear,
        )
        layout = prepare_equi_linear(previous.descriptor)
        triton_layout = (len(set(layout.weight_segments)) == 1
                         and len(layout.weight_segments) == len(layout.paths))
        use_grouped = not triton_layout and module.weight.dtype != torch.float64

        class Linear(torch.nn.Module):
            def forward(self, inputs, *, input_indices=None):
                if input_indices:
                    raise ValueError("benchmark linear requires unindexed shared weights")
                w, x = inputs
                if use_grouped:
                    return [apply_equi_linear_gemm(x, pack_equi_linear_gemm(w, layout))]
                return [fast_equi_linear(layout, w, x)]

        module.f = Linear()
        module._benchmark_backend = (
            "torch_fp64_grouped_mm" if module.weight.dtype == torch.float64
            else "torch_grouped_mm" if use_grouped else "triton_so3_linear"
        )
    if getattr(module, "ff", None) is previous:
        module.ff = module.f


def main():
    p = parser(__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=("small", "medium", "large"),
                   default=("small", "medium", "large"))
    p.add_argument("--operators", nargs="+", choices=("cwtp", "stc", "equi-linear", "fctp"),
                   default=("cwtp", "stc", "equi-linear", "fctp"))
    p.add_argument("--_discover", action="store_true", help=SUPPRESS)
    p.add_argument("--_site", help=SUPPRESS)
    p.add_argument("--_batch-sites", action="store_true", help=SUPPRESS)
    args = p.parse_args()
    validate_args(p, args)
    if not args._discover and args._site is None and not args._batch_sites:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            for scale in args.models:
                for dtype in args.dtypes:
                    identity = dict(model=f"MACE-OFF23_{scale}", dtype=dtype, conv_fusion=True)
                    flags = ["--model-dir", str(args.model_dir), "--models", scale,
                             "--dtypes", dtype, "--operators", *args.operators]
                    sites = run_worker(Path(__file__).resolve(), args, [*flags, "--_discover"],
                                       stream, identity, discovery=True)
                    for row in sites:
                        if row["status"] == "discovered":
                            run_worker(Path(__file__).resolve(), args, [*flags, "--_site", row["site"]],
                                       stream, {**identity, "site": row["site"],
                                                "operator": row["operator"]})
        return

    torch, device, api = runtime(p, args, integration=args.device.split(":")[0] == "flagos")
    sys.path.insert(0, str(ROOT / "test"))
    import cuequivariance_torch as cuet
    from mace import calculators
    from mace.modules.wrapper_ops import CuEquivarianceConfig

    with args.output.open("w", encoding="utf-8") as stream:
        scale, dtype = args.models[0], args.dtypes[0]
        torch.set_default_dtype(getattr(torch, dtype))
        identity = dict(model=f"MACE-OFF23_{scale}", dtype=dtype, conv_fusion=True)
        try:
            sites, n0, e0 = capture(torch, args, device, scale, dtype, cuet,
                                    calculators, CuEquivarianceConfig)
        except Exception as exc:
            write(stream, dict(identity, status="capture_error", error=str(exc),
                               error_type=type(exc).__name__))
            return
        if args._discover:
            for path, site in sites.items():
                write(stream, dict(status="discovered", site=path, operator=site[0]))
        else:
            for name in sites if args._batch_sites else (args._site,):
                replay(torch, api, device, args, stream, dict(identity, site=name), sites[name], n0, e0)


if __name__ == "__main__":
    main()

