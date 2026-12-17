"""Explicit HVP for L = 0.5 * ||CWTP(w,x,y)||^2, with a saved forward."""
from collections import Counter
from functools import lru_cache
from math import isfinite

import torch

from .auto_schedule.triton_backend import (
    build_triton_uniform1d_bwd_module,
    load_triton_module_from_source,
    _prepare_uniform1d_bwd_codegen_context,
    LARSUniform1DDoubleBwdScheduler,
    _triton_source_preamble,
    _triton_float,
)


@lru_cache(maxsize=32)
def _modules(columns, dims, block, warps, cuda=False):
    # Cache only layout and code. Never retain a graph or device tensors here.
    args = [
        torch.tensor(col, dtype=torch.int32 if i < 4 else torch.float32, device="cpu")
        for i, col in enumerate(columns)
    ]
    opts = dict(input_indices={1: True}, output_indices={0: True}, u_dim=dims[-1])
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
    if cuda:
        from .cwtp_hvp_cuda import build_cuda_hvp

        return build_cuda_hvp(schedule.instructions, dims)
    mixed = load_triton_module_from_source(_emit_mixed(schedule.instructions, dims, block, warps))
    finish = build_triton_uniform1d_bwd_module(
        *args, **opts, backward_mode="fused", block_u=block, num_warps=warps, accumulate=True
    )
    return mixed, finish


def prepare_cwtp_hvp(
    w, x, y, output, src, dst, meta, *, block=256, warps=8, implementation="triton"
):
    """Bind one forward and graph. Invoke plan(a,b,d) in W,X,Y order.

    Only for per-edge weights, scalar Y and a single source/destination
    scatter. Rebuild after changing the input, topology or forward result.
    Use implementation="cuda" (alias "native") or
    implementation="triton" to accumulate both terms into the same outputs.
    CUDA uses 32 threads per warp and ignores the Triton block setting.
    Use "native_direct" for the original separate correction.
    This evaluates an HVP, not a graph for third derivatives.
    """
    if block not in (32, 64, 128, 256) or warps not in (1, 2, 4, 8):
        raise ValueError("unsupported CWTP launch configuration")
    dims = tuple(
        int(meta[key]) for key in ("w_seg_num", "x_seg_num", "y_seg_num", "out_seg_num", "u_dim")
    )
    iw, ix, ky, nv, u = dims
    if w.device.type != "cuda":
        raise ValueError("CUDA device required")
    if any(
        t.device != w.device or t.dtype != torch.float32 or t.ndim != 2 for t in (w, x, y, output)
    ):
        raise ValueError("expected 2D FP32 buffers on a single device")
    edges = w.size(0)
    if (
        w.size(1) != iw * u
        or x.size(1) != ix * u
        or y.shape != (edges, ky)
        or output.size(1) != nv * u
        or list(meta["size_list"]) != [iw * u, ix * u, ky, nv * u]
    ):
        raise ValueError("CWTP layout mismatch")
    if max(edges, x.numel(), y.numel(), output.numel()) >= 2 ** 31:
        raise ValueError("only edge-weight offsets support 64-bit indexing")
    for ids, rows in ((src, x.size(0)), (dst, output.size(0))):
        if (
            ids.shape != (edges,)
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != w.device
        ):
            raise ValueError("expected one source and destination per edge")
        host = ids.detach().cpu()
        if edges and (int(host.min()) < 0 or int(host.max()) >= rows):
            raise ValueError("CWTP index out of range")
    cols = [
        meta[key].detach().cpu().tolist()
        for key in ("i_list", "j_list", "k_list", "v_list", "coeff_list")
    ]
    if len(set(map(len, cols))) != 1 or any(type(i) is not int for col in cols[:4] for i in col):
        raise ValueError("invalid path columns")
    if not all(isfinite(c) for c in cols[-1]):
        raise ValueError("non-finite CWTP coefficient")
    if not cols[0] or min(dims) <= 0:
        raise ValueError("empty layout")
    for col, limit in zip(cols[:4], dims):
        if min(col) < 0 or max(col) >= limit:
            raise ValueError("invalid segment index")
    if implementation in ("cuda", "native"):
        cuda_module = _modules(tuple(map(tuple, cols)), dims, None, None, cuda=True)
        dense = len(set(cols[0])) == iw
    elif implementation == "triton":
        mixed, finish = _modules(tuple(map(tuple, cols)), dims, block, warps)
    elif implementation == "native_direct":
        from . import uniform1d_jit as jit

        if jit._fasteq_codegen_backend() != "native":
            raise ValueError("native HVP requires FASTEQ_CODEGEN_BACKEND=cuda")
    else:
        raise ValueError("expected cuda, native, native_direct or triton")
    values = tuple(t.detach().contiguous() for t in (w, x, y))
    f = output.detach().contiguous().view(output.size(0), nv, u)
    src, dst = (t.to(torch.int32).contiguous().clone() for t in (src, dst))
    weights, features, scalars = (
        v.view(v.size(0), n, size) for v, n, size in zip(values, dims, (u, u, 1))
    )

    if implementation == "native_direct":
        common = {
            name: meta[name] for name in ("i_list", "j_list", "k_list", "v_list", "coeff_list")
        }
        common.update(
            w=weights,
            x=features,
            y=scalars,
            input_indices={1: src},
            output_indices={0: dst},
            out_seg_num=nv,
            u_dim=u,
            iw_dim=iw,
            ix_dim=ix,
            ky_dim=ky,
            v_dim=nv,
            mode="u,u,,u",
            grad_w=True,
            grad_x=True,
            grad_y=True,
        )

    @torch.no_grad()
    def apply(a, b, d):
        for value, direction in zip(values, (a, b, d)):
            if (
                value.shape != direction.shape
                or value.device != direction.device
                or value.dtype != direction.dtype
            ):
                raise ValueError("direction does not match CWTP input")
        with getattr(torch, f.device.type).device(f.device):
            if edges == 0:
                return tuple(torch.zeros_like(v) for v in values)
            a, b, d = (
                t.contiguous().view_as(v) for t, v in zip((a, b, d), (weights, features, scalars))
            )
            if implementation in ("cuda", "native"):
                h = torch.zeros_like(f)
                hw = torch.empty_like(weights) if dense else torch.zeros_like(weights)
                hx, hy = torch.zeros_like(features), torch.zeros_like(scalars)
                cuda_module.run(
                    [weights, features, scalars, f, a, b, d, src, dst, h, hw, hx, hy], warps
                )
            elif implementation == "native_direct":
                # Isolate the algebraic savings with the same CUDA JIT kernels
                # as autograd. Only the first VJP and graph construction go away.
                h, hw, hx, hy = jit._run_double_bwd(
                    grad_out=f, grad_grad_w=a, grad_grad_x=b, grad_grad_y=d, **common
                )
                correction = jit._run_bwd(grad_out=h, **common)
                torch._foreach_add_([hw, hx, hy], list(correction))
            else:
                h, hw, hx, hy = mixed.run(weights, features, scalars, f, a, b, d, src, dst, nv)
                finish.run(weights, features, scalars, h, src, dst, nv, hw, hx, hy)
            return tuple(result.view_as(v) for result, v in zip((hw, hx, hy), values))

    return apply


def _emit_mixed(instructions, dims, block, warps):
    """One program per edge and channel tile: T=Jv and M=sum(F_i H_i v)."""
    iw, ix, ky, nv, u = dims
    lines = _triton_source_preamble() + [
        "@triton.jit",
        "def mixed(W,X,Y,F,A,B,D,Src,Dst,T,HW,HX,HY,WIDE:tl.constexpr):",
        "    e = tl.program_id(0)",
        "    if WIDE:",
        "        e = e.to(tl.int64)",
        "    src = tl.load(Src+e)",
        "    dst = tl.load(Dst+e)",
        f"    lane = tl.program_id(1)*{block} + tl.arange(0,{block})",
        f"    mask = lane < {u}",
    ]
    fields = {
        "w": ("W", 0),
        "x": ("X", 1),
        "y": ("Y", 2),
        "grad_out": ("F", 3),
        "grad_grad_w": ("A", 0),
        "grad_grad_x": ("B", 1),
        "grad_grad_y": ("D", 2),
    }
    paths = [op.args for op in instructions if op.op == "double_bwd_fma_resident"]
    left = [Counter(p[k] for p in paths) for k in range(4)]
    dense = len(left[0]) == iw
    seen = set()

    def offset(k, idx):
        row = ("e", "src", "e", "dst")[k]
        if k == 2:
            return f"e * {ky} + {idx}"
        return f"({row} * {dims[k]} + {idx}) * {u} + lane"

    def add(k, idx, expr):
        buf = ("HW", "HX", "HY", "T")[k]
        key = f"acc_{buf}_{idx}"
        op = "+=" if key in seen else "="
        seen.add(key)
        lines.append(f"    {key} {op} {expr}")
        left[k][idx] -= 1
        if left[k][idx]:
            return
        ptr = f"{buf} + {offset(k,idx)}"
        if k == 0:
            lines.append(f"    tl.store({ptr}, {key}, mask=mask)")
        elif k == 2:
            lines.append(f"    r_{idx} = tl.sum(tl.where(mask, {key}, 0.0), axis=0)")
            if block >= u:
                lines.append(f"    tl.store({ptr}, r_{idx})")
            else:
                lines.append(f'    tl.atomic_add({ptr}, r_{idx}, sem="relaxed")')
        else:
            lines.append(f'    tl.atomic_add({ptr}, {key}, mask=mask, sem="relaxed")')

    for op in instructions:
        if op.op == "load":
            reg, ref = op.args
            name, idx = str(ref).rstrip("]").split("[")
            buf, k = fields[name]
            suffix = "" if k == 2 else ", mask=mask, other=0.0"
            lines.append(f"    {reg} = tl.load({buf} + {offset(k,int(idx))}{suffix})")
        elif op.op == "double_bwd_fma_resident":
            i, j, k, v, w, x, y, f, a, b, d, c, *_ = op.args
            c = _triton_float(float(c))
            lines += [
                f"    pair = {a} * {x} + {b} * {w}",
                f"    cy = {c} * {y}",
                f"    cd = {c} * {d}",
            ]
            add(3, v, f"pair * cy + {w} * {x} * cd")
            add(0, i, f"{f} * ({b} * cy + {x} * cd)")
            add(1, j, f"{f} * ({a} * cy + {w} * cd)")
            add(2, k, f"pair * {f} * {c}")
        elif op.op != "release":
            raise ValueError(op.op)
    init = "empty_like" if dense else "zeros_like"
    lines += [
        "def run(w,x,y,f,a,b,d,src,dst,nv):",
        f"    t, hw = torch.zeros_like(f), torch.{init}(w)",
        "    hx, hy = torch.zeros_like(x), torch.zeros_like(y)",
        f"    grid = (src.numel(), triton.cdiv({u}, {block}))",
        f"    mixed[grid](w,x,y,f,a,b,d,src,dst,t,hw,hx,hy,w.numel() >= 2147483648,num_warps={warps})",
        "    return t,hw,hx,hy",
    ]
    return "\n".join(lines) + "\n"
