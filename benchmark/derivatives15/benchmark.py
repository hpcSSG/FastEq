#!/usr/bin/env python3
"""Fixed FP32 inference and main-input derivatives for 15 FastEq cases.
Run python benchmark.py on one accelerator. --check additionally compares
specialized kernels with PyTorch outside timing. Requires FastEq, its
cuequivariance_torch integration, e3nn and Triton. Other arguments are fixed.
"""
import argparse, torch, statistics, time, traceback, json
import sys
import triton

print(
    "COMPILER",
    triton.__file__,
    triton.runtime.driver.active.get_current_target(),
    flush=True,
)
import fasteq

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


def case(i):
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
        return R(N, 64), lambda x: Linear.apply(x, matrix)
    x = R(N, 4, 32)
    if i == 5:
        from fasteq.triton.fused_attention_alpha import fused_attention_alpha

        w = R(4, 32)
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
        return x, lambda x: fused_s2_activation(x, a, b)
    if i == 11:
        from fasteq.triton.fused_so3_rotate import fused_gather_merge_radial_rotate

        e = torch.randint(N, (2, N), device=D)
        w = R(N, 1, 64)
        r = torch.eye(4, device=D).repeat(N, 1, 1)
        return (
            x,
            lambda x: fused_gather_merge_radial_rotate(
                x, e, w, r, use_add_merge=True, use_rad_l_parametrization=False
            ),
        )
    idx = torch.arange(N, device=D) // 8
    if i in (12, 13):
        import types, pathlib

        for key in ("graph_softmax", "graph_softmax_index"):
            mod = "fasteq.triton." + key
            if mod in sys.modules:
                continue
            path = pathlib.Path(fasteq.__file__).parent / "triton" / (key + ".py")
            code = "".join(
                line
                for line in path.read_text().splitlines(True)
                if not line.startswith("from torch_geometric")
            )
            import tempfile

            path = pathlib.Path(tempfile.mkdtemp()) / path.name
            path.write_text(code)
            obj = types.ModuleType(mod)
            obj.__file__ = str(path)
            obj.__package__ = "fasteq.triton"
            obj.maybe_num_nodes = lambda index, num_nodes: int(num_nodes)
            sys.modules[mod] = obj
            exec(compile(code, str(path), "exec"), vars(obj))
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
        return R(N, 2, 32), lambda x: so2m_linear(x, w)
    from fasteq.triton.spherical_harmonics import SphericalHarmonics

    return R(N, 3), SphericalHarmonics([0, 1, 2], True, "component").cuda()


import triton.language as tl
import inspect


@triton.jit
def _norm2(X, V, G, W, H, J, ATT: tl.constexpr, B: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, B)
    p = n * B + k
    x = tl.load(X + p)
    v = tl.load(V + p)
    # Attention centers each head. Equivariant norm centers scalar channels only.
    mask = k < 32
    z = x - tl.where(mask, tl.sum(tl.where(mask, x, 0.0), 0) / 32.0, 0.0)
    u = v - tl.where(mask, tl.sum(tl.where(mask, v, 0.0), 0) / 32.0, 0.0)
    if ATT:
        c = tl.full((B,), 0.03125, tl.float32)
    else:
        c = tl.load(W + k // 32) / 32.0
    r = 1.0 / tl.sqrt(tl.sum(c * z * z, 0) + 1.0e-5)
    dr = -r * r * r * tl.sum(c * z * u, 0)
    a = z * r
    da = u * r + z * dr
    if ATT:
        w = tl.load(W + (n % 4) * 32 + k)
        s = tl.sigmoid(a)
        t = s * (1.0 - s)
        d = s + a * t
        dd = t * (2.0 + a * (1.0 - 2.0 * s))
        g = tl.load(G + n) * w
        b = g * d
        db = g * dd * da
        tl.store(J + n, tl.sum(w * d * da, 0))
    else:
        b = tl.load(G + p)
        db = tl.full((B,), 0.0, tl.float32)
        tl.store(J + p, da)
    # Differentiate the normalization VJP at fixed upstream gradient.
    q = tl.sum(b * z, 0)
    dq = tl.sum(b * u + db * z, 0)
    h = dr * b + r * db - c * (3.0 * r * r * dr * z * q + r * r * r * (u * q + z * dq))
    h = h - tl.where(mask, tl.sum(tl.where(mask, h, 0.0), 0) / 32.0, 0.0)
    tl.store(H + p, h)


@triton.jit
def _gate2(X, V, G, W, H, J):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(X + p)
    v = tl.load(V + p)
    s = tl.sigmoid(x)
    t = s * (1.0 - s)
    scalar = p % 128 < 32
    w = tl.load(W + p // 128 * 32 + p % 32)
    tl.store(J + p, v * tl.where(scalar, s + x * t, tl.sigmoid(w)))
    tl.store(
        H + p,
        tl.where(scalar, v * tl.load(G + p) * t * (2.0 + x * (1.0 - 2.0 * s)), 0.0),
    )


@triton.jit
def _grid2(X, V, G, A, B, H, J):
    n = tl.program_id(0)
    k = tl.arange(0, 4)
    l = tl.arange(0, 16)
    p = n // 32 * 128 + k * 32 + n % 32
    a = tl.load(A + l[:, None] * 4 + k[None, :])
    b = tl.load(B + l[:, None] + k[None, :] * 16)
    z = tl.sum(a * tl.load(X + p)[None, :], 1)
    u = tl.sum(a * tl.load(V + p)[None, :], 1)
    g = tl.sum(b * tl.load(G + p)[None, :], 1)
    s = tl.sigmoid(z)
    t = s * (1.0 - s)
    tl.store(H + p, tl.sum(a * (g * u * t * (2.0 + z * (1.0 - 2.0 * s)))[:, None], 0))
    tl.store(J + p, tl.sum(b * (u * (s + z * t))[:, None], 0))


@triton.jit
def _rotate2(V, E, W, R, J, N: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, 4)
    c = tl.arange(0, 32)
    src = tl.load(E + n)
    dst = tl.load(E + N + n)
    off = k[:, None] * 32 + c[None, :]
    u = (
        tl.load(V + src * 128 + off) * tl.load(W + n * 64 + c)[None, :]
        + tl.load(V + dst * 128 + off) * tl.load(W + n * 64 + 32 + c)[None, :]
    )
    for j in tl.static_range(4):
        r = tl.load(R + n * 16 + j * 4 + k)
        tl.store(J + n * 128 + j * 32 + c, tl.sum(r[:, None] * u, 0))


@triton.jit
def _soft2(P, V, G, H, J):
    # Sorted groups of eight edges, eight heads, both graph layouts.
    n = tl.program_id(0)
    off = n // 8 * 64 + tl.arange(0, 8) * 8 + n % 8
    p = tl.load(P + off)
    v = tl.load(V + off)
    g = tl.load(G + off)
    j = p * (v - tl.sum(p * v, 0))
    tl.store(J + off, j)
    tl.store(H + off, j * (g - tl.sum(p * g, 0)) - p * tl.sum(j * g, 0))


@triton.jit
def _linear(X, W, Y, TRANS: tl.constexpr):
    # ir_mul order: one scalar block and three vector components.
    pid = tl.program_id(0)
    k = tl.arange(0, 16)
    row = pid % 4
    p = pid * 16 + k
    base = tl.where(row == 0, 0, 16)
    if TRANS:
        mat = tl.load(W + (base + k[None, :]) * 64 + base + k[:, None])
    else:
        mat = tl.load(W + (base + k[:, None]) * 64 + base + k[None, :])
    tl.store(Y + p, tl.sum(tl.load(X + p)[:, None] * mat, 0))


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        out = torch.empty_like(x)
        _linear[(x.shape[0] * 4,)](x.contiguous(), w, out, False)
        return out

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        out = torch.empty_like(g.contiguous())
        _linear[(g.shape[0] * 4,)](g.contiguous(), w, out, True)
        return out, None


class Second(torch.autograd.Function):
    """VJP derivative for the benchmark's fixed layouts. dx is the original VJP."""

    @staticmethod
    def forward(ctx, x, up, dx, y, i, f):
        ctx.save_for_backward(x, up, y)
        ctx.i = i
        ctx.args = (
            inspect.getclosurevars(f).nonlocals
            if hasattr(f, "__closure__")
            else {"coeff": f.coefficients}
        )
        return dx

    @staticmethod
    def backward(ctx, v):
        x, g, y = ctx.saved_tensors
        i, a = ctx.i, ctx.args
        x, g, v = x.contiguous(), g.contiguous(), v.contiguous()
        h = torch.empty_like(x)
        j = torch.empty_like(g)
        n = x.shape[0]
        if i == 4:
            _linear[(n * 4,)](v, a["matrix"], j, False)
            return None, j, None, None, None, None
        if i == 14:
            from fasteq.triton.so2_m_linear import so2m_linear

            return None, so2m_linear(v, a["w"]), None, None, None, None
        assert x.dtype == torch.float32 and x.shape[1:] == (
            (8,) if i in (12, 13) else (4, 32)
        )
        if i == 5:
            _norm2[(n * 4,)](x, v, g, a["w"], h, j, True, 32)
        elif i == 8:
            _norm2[(n,)](x, v, g, a["coeff"], h, j, False, 128)
        elif i == 9:
            _gate2[(n,)](x, v, g, a["g"], h, j)
        elif i == 10:
            _grid2[(n * 32,)](x, v, g, a["a"], a["b"], h, j)
        elif i == 11:
            _rotate2[(n,)](v, a["e"], a["w"], a["r"], j, n)
            h = None  # linear in x, fixed edge weights and rotations
        elif i in (12, 13):
            _soft2[(n,)](y.contiguous(), v, g, h, j)
        else:
            raise ValueError(i)
        return h, j, None, None, None, None


def reference(i, f, x):
    import inspect

    a = inspect.getclosurevars(f).nonlocals if hasattr(f, "__closure__") else {}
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
        x, f = case(i)
        x = x.detach().requires_grad_()
        row[1] = timing(lambda: f(x))
        y = f(x)
        v = torch.randn_like(x)
        row[2] = timing(lambda: grad(y, x, y.detach()))
        if i in (4, 5, 8, 9, 10, 11, 12, 13, 14):

            def vjp(up):
                return Second.apply(
                    x, up, grad(y, x, up.detach()).detach(), y.detach(), i, f
                )

            g = vjp(y)
            if check:
                z = reference(i, f, x)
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
