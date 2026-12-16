#!/usr/bin/env python3
"""Fixed FP32 inference and main-input derivatives for 15 FastEq cases.
Run python benchmark.py on one accelerator. --check additionally compares
specialized kernels with PyTorch outside timing. Requires FastEq, its
cuequivariance_torch integration, e3nn and Triton. Other arguments are fixed.
"""
import argparse, torch, statistics, time, traceback, json
from fasteq.triton.fixed_derivatives import input_vjp, so3_linear_16

D = "cuda"
N = 256
torch.manual_seed(16)


def R(*s):
    return torch.randn(*s, device=D)


names = [
    "ChannelWiseTensorProduct",
    "SymmetricContraction",
    "FullyConnectTensorProduct",
    "SO3 Linear",
    "Equivariant Attention",
    "Equivariant Dropout",
    "Equivariant Gate",
    "Equivariant Layer Norm",
    "Gate Activation",
    "SO3Grid",
    "SO3Rotate",
    "Graph Softmax",
    "Graph Softmax Index",
    "SO2MLinear",
    "Spherical Harmonics",
]


def case(i, params):
    if i <= 4:
        import cuequivariance as q, cuequivariance_torch as t

        a = q.Irreps("O3", "16x0e + 16x1o")
        b = q.Irreps("O3", "0e + 1o")
        y = R(N, 4).requires_grad_()
        if i == 1:
            m = t.ChannelWiseTensorProduct(
                a, b, layout=q.ir_mul, device=D, method="uniform_1d"
            )
            return R(N, 64), lambda x: m(x, y)
        if i == 2:
            m = t.SymmetricContraction(
                a,
                q.Irreps("O3", "16x0e"),
                3,
                4,
                layout_in=q.ir_mul,
                layout_out=q.ir_mul,
                device=D,
            )
            z = torch.arange(N, device=D) % 4
            return R(N, 64), lambda x: m(x, z)
        if i == 3:
            from fasteq.ops.fctp import fast_fctp

            idx = torch.arange(2, device=D, dtype=torch.int32)
            meta = dict.fromkeys(
                "cg_indices cg_values cg_i_all cg_j_all cg_k_all cg_val_all nnz_per_path K_per_path path_offset".split()
            )
            meta.update(
                i_for_k=idx,
                p_for_k=idx,
                val_for_k=torch.tensor([0.5, 0.75], device=D),
                cg_val_0=0.8,
                P=2,
                nnz0=2,
                U=16,
                V=4,
                W=16,
                K_total=2,
                I_total=2,
                can_use_empty_grad_x=True,
            )
            y = torch.nn.functional.one_hot(torch.arange(N, device=D) % 4, 4).float()
            w = R(2, 16, 4, 16)
            return R(N, 32), lambda x: fast_fctp(w, x, y, meta)
        module = t.Linear(a, a, device=D, layout=q.ir_mul)
        # Extract the fixed irrep map once, outside all timing.
        with torch.no_grad():
            matrix = module(torch.eye(64, device=D)).contiguous()
        params.update(matrix=matrix)
        return R(N, 64), lambda x: so3_linear_16(x, matrix)
    x = R(N, 4, 32)
    if i == 5:
        from fasteq.triton.fused_attention_alpha import fused_attention_alpha

        w = R(4, 32)
        params.update(w=w)
        return x, lambda x: fused_attention_alpha(x, w)
    if i == 6:
        from fasteq.triton.fused_equivariant_dropout import EquivariantDropout

        m = EquivariantDropout(1, 1, 0.1).cuda()
        seed = torch.tensor(16, device=D)
        return x, lambda x: m(x, seed=seed)
    if i == 7:
        from fasteq.triton.fused_equivariant_gate import FastEquivariantGate
        from e3nn.o3 import Irreps

        return (
            R(N, 160),
            FastEquivariantGate(
                Irreps("32x0e"),
                [torch.nn.functional.silu],
                Irreps("32x0e"),
                [torch.sigmoid],
                Irreps("32x1o"),
            ).cuda(),
        )
    if i == 8:
        from fasteq.triton.fused_equivariant_layer_norm import (
            TritonEquivariantNorm,
            EquivariantNormSpec,
        )

        return (
            x,
            TritonEquivariantNorm(
                EquivariantNormSpec(1, 32, ((1.0, 1 / 3),), (0, 0))
            ).cuda(),
        )
    if i == 9:
        from fasteq.triton.fused_gate_act import fused_gate_activation

        g = R(N, 32)
        params.update(g=g)
        a = torch.tensor([0, 0, 0], device=D, dtype=torch.int32)
        from fasteq.triton.fused_gate_act import _FusedGateActivationFn

        return (
            x,
            lambda x: _FusedGateActivationFn.apply(g, x, a, a[:1] + 1, a[:1] + 3, 1, 3),
        )
    if i == 10:
        from fasteq.triton.fused_so3_grid import fused_s2_activation

        a = R(16, 4)
        b = a.T.contiguous()
        params.update(a=a, b=b)
        return x, lambda x: fused_s2_activation(x, a, b)
    if i == 11:
        from fasteq.triton.fused_so3_rotate import fused_gather_merge_radial_rotate

        e = torch.randint(N, (2, N), device=D)
        w = R(N, 1, 64)
        r = torch.eye(4, device=D).repeat(N, 1, 1)
        params.update(e=e, w=w, r=r)
        return (
            x,
            lambda x: fused_gather_merge_radial_rotate(
                x, e, w, r, use_add_merge=True, use_rad_l_parametrization=False
            ),
        )
    idx = torch.arange(N, device=D) // 8
    if i == 12:
        from fasteq.triton.graph_softmax import (
            fused_graph_softmax,
            prepare_graph_softmax,
        )

        csr = prepare_graph_softmax(idx, num_nodes=N // 8)
        return (
            R(N, 8),
            lambda x: fused_graph_softmax(x, index=idx, num_nodes=N // 8, csr=csr),
        )
    if i == 13:
        from fasteq.triton.graph_softmax_index import fused_graph_softmax_index

        return R(N, 8), lambda x: fused_graph_softmax_index(x, idx, num_nodes=N // 8)
    if i == 14:
        from fasteq.triton.so2_m_linear import so2m_linear

        w = R(64, 32)
        params.update(w=w)
        return R(N, 2, 32), lambda x: so2m_linear(x, w)
    from fasteq.triton.spherical_harmonics import SphericalHarmonics

    return R(N, 3), SphericalHarmonics([0, 1, 2], True, "component").cuda()


def reference(i, f, x, a):
    if i == 4:
        return x @ a["matrix"]
    if i == 14:
        from fasteq.triton.so2_m_linear import reference as ref

        return ref(x, a["w"])
    if i == 5:
        return (
            torch.nn.functional.silu(torch.nn.functional.layer_norm(x, (32,))) * a["w"]
        ).sum(-1)
    if i == 8:
        z = torch.cat([x[:, :1] - x[:, :1].mean(-1, keepdim=True), x[:, 1:]], 1)
        return z * torch.rsqrt(
            (z.square().mean(-1) * f.coefficients).sum(1)[:, None, None] + 1e-5
        )
    if i == 9:
        return torch.cat(
            [torch.nn.functional.silu(x[:, :1]), x[:, 1:] * a["g"].sigmoid()[:, None]],
            1,
        )
    if i == 10:
        from fasteq.triton.fused_so3_grid import s2_activation_reference

        return s2_activation_reference(x, a["a"], a["b"])
    if i == 11:
        from fasteq.triton.fused_so3_rotate import torch_gather_merge_radial_rotate

        return torch_gather_merge_radial_rotate(
            x,
            a["e"],
            a["w"],
            a["r"],
            use_add_merge=True,
            use_rad_l_parametrization=False,
        )
    if i in (12, 13):
        return x.view(-1, 8, 8).softmax(1).reshape_as(x)
    raise RuntimeError(i)


sync = torch.cuda.synchronize


def timing(fn):
    for i in range(2):
        fn()
    sync()
    ts = []
    for i in range(5):
        t = time.perf_counter()
        z = fn()
        sync()
        ts.append((time.perf_counter() - t) * 1000)
    assert z.is_cuda and torch.isfinite(z).all().item()
    return statistics.median(ts)


def grad(y, x, v, graph=False):
    return torch.autograd.grad(y, x, v, retain_graph=True, create_graph=graph)[0]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
check = parser.parse_args().check
rows = []
for i, name in enumerate(names, 1):

    row = [name, None, None, None]
    rows.append(row)
    try:
        params = {}
        x, f = case(i, params)
        if i == 8:
            params.update(coeff=f.coefficients)
        x = x.detach().requires_grad_()
        row[1] = timing(lambda: f(x))
        y = f(x)
        v = torch.randn_like(x)
        row[2] = timing(lambda: grad(y, x, y.detach()))
        if i in (4, 5, 8, 9, 10, 11, 12, 13, 14):

            op = {
                4: "so3_linear",
                5: "attention",
                8: "layer_norm",
                9: "gate_activation",
                10: "so3_grid",
                11: "so3_rotate",
                14: "so2_linear",
                12: "graph_softmax",
                13: "graph_softmax",
            }[i]

            def vjp(up):
                return input_vjp(op, x, y, up, **params)

            g = vjp(y)
            if check:
                z = reference(i, f, x, params)
                torch.testing.assert_close(z, y, rtol=0.001, atol=0.0002)
                torch.testing.assert_close(
                    grad(z, x, y.detach()),
                    grad(y, x, y.detach()),
                    rtol=0.002,
                    atol=0.001,
                )
                u = torch.randn_like(y, requires_grad=True)
                got = torch.autograd.grad(
                    vjp(u), (x, u), v, allow_unused=True, retain_graph=True
                )
                expected = torch.autograd.grad(
                    grad(z, x, u, True), (x, u), v, allow_unused=True, retain_graph=True
                )
                for actual, want in zip(got, expected):
                    if want is None and actual is None:
                        continue
                    torch.testing.assert_close(actual, want, rtol=0.003, atol=0.0005)
                hv = grad(g, x, v)
                ref = grad(grad(z, x, z, True), x, v)
                torch.testing.assert_close(hv, ref, rtol=0.003, atol=0.0005)
                print("CHECK", i, "max_abs", float((hv - ref).abs().max()), flush=True)
            row[0] += "*"
        else:
            g = grad(y, x, y, True)
        if i == 1:
            import inspect

            other = inspect.getclosurevars(f).nonlocals["y"]
            both = torch.autograd.grad(y, (x, other), y, create_graph=True)
            zero = torch.zeros_like(other)
            row[3] = timing(
                lambda: torch.autograd.grad(both, x, (v, zero), retain_graph=True)[0]
            )
        else:
            row[3] = timing(lambda: grad(g, x, v))
    except Exception as exc:
        traceback.print_exc()
        print("ERROR", i, str(exc)[:180])
    print("RESULT", json.dumps(row), flush=True)
print("FP32 | N=256 | median of 5 (ms)")
print(f'{"Operator":30} {"Forward":>12} {"Backward":>12} {"HVP":>12}')
for name, *r in rows:
    print(f"{name:30}", *(f"{v:12.5f}" if v != None else "         N/A" for v in r))
print("* Specialized Triton double backward (fixed FP32 layouts)")
if any(None in r for r in rows):
    raise SystemExit(1)
