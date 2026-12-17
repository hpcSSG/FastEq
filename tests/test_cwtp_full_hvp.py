"""Execute small emitted programs using a CPU vector interpreter, without a GPU."""
import ast

import pytest
import torch

from fasteq.ops.cwtp_hvp import (
    _emit_mixed,
    _prepare_uniform1d_bwd_codegen_context,
    LARSUniform1DDoubleBwdScheduler,
)
from fasteq.ops.auto_schedule import triton_backend as gen


class Pointer:
    def __init__(self, x, offset=0):
        self.x = x
        self.offset = offset

    def __add__(self, index):
        return Pointer(self.x, self.offset + index)


class Vector:
    float32, float64 = torch.float32, torch.float64
    arange = staticmethod(torch.arange)
    zeros = staticmethod(lambda shape, dtype: torch.zeros(shape, dtype=dtype))
    sum = staticmethod(torch.sum)
    where = staticmethod(torch.where)

    def program_id(self, axis):
        return self.pid[axis]

    @staticmethod
    def load(p, mask=True, other=0):
        if mask is True:
            return p.x[p.offset]
        return torch.where(mask, p.x[p.offset.clamp_max(p.x.numel() - 1)], other)

    @staticmethod
    def store(p, value, mask=True):
        if mask is True:
            p.x[p.offset] = value
        else:
            p.x[p.offset[mask]] = value[mask]

    @staticmethod
    def atomic_add(p, value, mask=True, **kwargs):
        if mask is True:
            p.x[p.offset] += value
        else:
            p.x[p.offset[mask]] += value[mask]


def execute(source, values, tiles, edges=2):
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    tl = Vector()
    tl.int64 = torch.int64
    scope = dict(
        tl=tl, **{k: Pointer(v.view(-1)) if torch.is_tensor(v) else v for k, v in values.items()}
    )
    body = compile(ast.Module(body=fn.body, type_ignores=[]), "<emitted>", "exec")
    for b in range(edges):
        for tile in range(tiles):
            tl.pid = torch.tensor(b), tile
            exec(body, scope)


@pytest.mark.parametrize("u", [3, 4, 7])
@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("block", [2, 4, 8])
def test_full_cwtp_squared_hvp(u, sparse, block):
    # Duplicate edges, shared destinations and repeated paths. The JVP must
    # include the contributions from *all* edges before the pullback starts.
    torch.manual_seed(912)
    src, dst = torch.tensor([1, 1, 0]), torch.tensor([1, 0, 1])
    paths = [
        (0, 1, 0, 0, 0.4),
        (0, 0, 1, 1, -1.0),
        (1, 1, 0, 0, 0.7),
        (1, 0, 1, 0, -0.1),
        (1, 0, 1, 0, 0.2),
    ]
    iw = 3 if sparse else 2
    args = [torch.tensor(col) for col in zip(*paths)]
    opts = dict(input_indices={1: True}, output_indices={0: True}, u_dim=u)
    ctx = _prepare_uniform1d_bwd_codegen_context(
        *args, {1: True}, {0: True}, mode="u,u,,u", path_semantics="wxy"
    )
    schedule = LARSUniform1DDoubleBwdScheduler(
        paths=ctx.bwd_paths,
        need_grad_w=True,
        need_grad_x=True,
        need_grad_y=True,
        enable_secondary_affinity=False,
        topk_candidates=128,
        profile=False,
        profile_print=False,
    ).schedule()
    code = _emit_mixed(schedule.instructions, (iw, 2, 2, 2, u), block, 1)
    finish = gen.build_triton_uniform1d_bwd_module_source(
        *args, **opts, accumulate=True, backward_mode="fused", block_u=block
    )
    assert ("torch.empty_like(w)" in code) == (not sparse)
    w, x, y = values = (
        torch.randn(3, iw, u, requires_grad=True),
        torch.randn(2, 2, u, requires_grad=True),
        torch.randn(3, 2, requires_grad=True),
    )
    a, b, d = dirs = tuple(torch.randn_like(t) for t in values)
    f = torch.zeros(3, 2, u)
    for e in range(3):
        for i, j, k, v, c in paths:
            f[dst[e], v] += c * w[e, i] * x[src[e], j] * y[e, k]
    first = torch.autograd.grad(f.square().sum() / 2, values, create_graph=True)
    expected = torch.autograd.grad(first, values, dirs)
    hw = torch.zeros_like(w) if sparse else torch.full_like(w, float("nan"))
    hx, hy = torch.zeros_like(x), torch.zeros_like(y)
    tangent = torch.zeros_like(f)
    buffers = dict(
        w=w.detach(),
        x=x.detach(),
        y=y.detach(),
        src_idx=src,
        dst_idx=dst,
        Iw=iw,
        Ix=2,
        Ky=2,
        V=2,
        U=u,
        IS_FP64=False,
    )
    mixed = dict(
        W=w.detach(),
        X=x.detach(),
        Y=y.detach(),
        F=f.detach(),
        A=a,
        B=b,
        D=d,
        Src=src,
        Dst=dst,
        T=tangent,
        HW=hw,
        HX=hx,
        HY=hy,
        WIDE=sparse,
    )
    final = dict(buffers, grad_out=tangent, gw=hw, gx=hx, gy=hy, B=3, WB=3, BLOCK_U=block)
    execute(code, mixed, (u + block - 1) // block, edges=3)
    execute(finish, final, 1, edges=3)
    torch.testing.assert_close((hw, hx, hy), expected, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None, reason="needs CUDA"
)
def test_cuda_triton_full_hvp():
    from fasteq.ops.cwtp_hvp import prepare_cwtp_hvp

    torch.manual_seed(41)
    # Multi-warp tail, unused weight segment, duplicate paths and shared nodes.
    u = 67
    paths = [
        (0, 1, 0, 0, 0.4),
        (0, 0, 1, 1, -1.0),
        (1, 1, 0, 0, 0.7),
        (1, 0, 1, 0, -0.1),
        (1, 0, 1, 0, 0.2),
    ]
    meta = dict(
        zip(
            ("i_list", "j_list", "k_list", "v_list", "coeff_list"),
            [torch.tensor(c) for c in zip(*paths)],
        )
    )
    meta.update(
        w_seg_num=3,
        x_seg_num=2,
        y_seg_num=2,
        out_seg_num=2,
        u_dim=u,
        size_list=[3 * u, 2 * u, 2, 2 * u],
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        src, dst = torch.tensor([[1, 1, 0], [1, 0, 1]], device="cuda")
        w, x, y = values = [
            torch.randn(*shape, device="cuda", requires_grad=True)
            for shape in [(3, 3 * u), (2, 2 * u), (3, 2)]
        ]
        f = torch.zeros(2, 2, u, device="cuda")
        for i, j, k, v, c in paths:
            product = w.view(3, 3, u)[:, i] * x.view(2, 2, u)[src, j] * y[:, k, None] * c
            f[:, v].index_add_(0, dst, product)
        directions = [torch.randn_like(t) for t in values]
        first = torch.autograd.grad(f.square().sum() / 2, values, create_graph=True)
        expected = torch.autograd.grad(first, values, directions)
        for backend in ("cuda", "triton"):
            for warps in (1, 4):
                plan = prepare_cwtp_hvp(
                    *values,
                    f.flatten(1),
                    src,
                    dst,
                    meta,
                    implementation=backend,
                    block=32 * warps,
                    warps=warps
                )
                torch.testing.assert_close(plan(*directions), expected, atol=3e-5, rtol=3e-5)
