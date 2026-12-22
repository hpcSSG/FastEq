"""FastEq XL dynamic TP adapter for the Kairos Prophet model.

Keeps Prophet's environment-conditioned radial MLP, sorting, normalization,
gating and readout. Replaces only the channelwise tensor product and sum.
The original PyTorch autograd graph consumes the dynamic-weight adjoint.
"""
from collections import defaultdict
from functools import lru_cache

import cupy as cp
from e3nn import o3
import numpy as np
import torch
from torch import nn

from .._schedule import forward_plan, backward_plan

WARPS = 4
CFG = dict(topk=4, placement="register")


def groups_of(tp):
    """Use the actual weight order; Prophet sorts instructions separately from outputs."""
    paths = defaultdict(list)
    ir1, ir2, iro = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
    xs, ys, zs = [r.slices() for r in (ir1, ir2, iro)]
    taken = set()
    offset = 0
    for instr in tp.instructions:
        i, j, k = instr.i_in1, instr.i_in2, instr.i_out
        m, a = ir1[i]
        n, b = ir2[j]
        p, c = iro[k]
        if not (
            instr.connection_mode == "uvu"
            and instr.has_weight
            and m == p
            and n == 1
            and instr.path_shape == (m, 1)
            and k not in taken
        ):
            raise NotImplementedError("Only exclusive weighted uvu paths are supported")
        taken.add(k)
        tensor = o3.wigner_3j(a.l, b.l, c.l, dtype=torch.float64) * float(instr.path_weight)
        terms = tuple(
            (x, ys[j].start + y, z, f"{float(tensor[x,y,z]):.16e}f")
            for x, y, z in (tensor.abs() > 1e-12).nonzero().tolist()
        )
        paths[i].append((offset, zs[k].start, c.dim, terms))
        offset += m
    if offset != tp.weight_numel or len(taken) != len(iro) or len(paths) != len(ir1):
        raise ValueError("Incomplete uvu layout")
    return tuple((m, a.dim, xs[i].start, tuple(paths[i])) for i, (m, a) in enumerate(ir1))


def emit_group(spec, reverse):
    mul, dim, x0, paths = spec
    terms, outputs = [], []
    for w, (woff, zoff, dz, terms_cg) in enumerate(paths):
        for ix, iy, iz, coeff in terms_cg:
            terms.append((0, len(outputs) + iz, coeff, w, iy, ix))
        outputs.extend(f"{zoff+z}+ch*{dz}" for z in range(dz))
    plan = backward_plan(terms, CFG, "all") if reverse else forward_plan(terms, CFG)
    order = [terms[i] for i in plan.path_order]
    yset = sorted({t[4] for t in order})
    start = [f"const bool live = ch < {mul};"]
    body, end = [], []
    for u in range(dim):
        ix = f"{x0+u}+ch*{dim}"
        if reverse:
            start += [f"float x{u}=live?x[node*NX+{ix}]:0.f;", f"float gx{u}=0.f;"]
            end.append(f"if(live) dx[node*NX+{ix}]=gx{u};")
        else:
            body.append(f"float x{u}=live?x[other*NX+{ix}]:0.f;")
    for z, iz in enumerate(outputs):
        if reverse:
            body.append(f"float v{z}=live?dout[other*NZ+{iz}]:0.f;")
        else:
            start.append(f"float v{z}=0.f;")
            end.append(f"if(live) out[node*NZ+{iz}]=v{z};")
    for y in yset:
        body.append(f"float y{y}=sh[e*NY+{y}];")
        if reverse:
            body.append(f"float gy{y}=0.f;")
    used = set()
    for _, _, _, w, _, _ in order:
        if w in used:
            continue
        used.add(w)
        body.append(f"float w{w}=live?weights[e*NW+{paths[w][0]}+ch]:0.f;")
        if reverse:
            body.append(f"float gw{w}=0.f;")
    if reverse:
        joint = defaultdict(list)
        for _, z, c, w, y, u in order:
            joint[w, u].append((z, c, y))
        for (w, u), values in joint.items():
            body.extend(["{", f"float wx=w{w}*x{u};", "float dot=0.f;"])
            for z, c, y in values:
                body.extend([f"gy{y}=fmaf({c}*v{z},wx,gy{y});", f"dot=fmaf({c}*v{z},y{y},dot);"])
            body.extend([f"gx{u}=fmaf(w{w},dot,gx{u});", f"gw{w}=fmaf(x{u},dot,gw{w});", "}"])
        for w in sorted(used):
            body.append(f"if(live) dw[e*NW+{paths[w][0]}+ch]=gw{w};")
        for y in yset:
            body.append(f"add_warp(dsh+e*NY+{y},gy{y},lane);")
    else:
        for _, z, c, w, y, u in order:
            body.append(f"v{z}=fmaf({c}*y{y},w{w}*x{u},v{z});")
    return "\n".join(
        start
        + ["for(int j=begin;j<stop;j++){", "int e=idx[j];", "int other=nodes[e];"]
        + body
        + ["}"]
        + end
    )


@lru_cache(maxsize=16)
def kernels(groups, dims, device):
    nx, ny, nz, nw = dims
    code = f"""
    #define NX {nx}
    #define NY {ny}
    #define NZ {nz}
    #define NW {nw}
    __device__ __forceinline__ void add_warp(float* a,float v,int lane){{
        #pragma unroll
        for(int i=16;i;i>>=1)v+=__shfl_down_sync(0xffffffffu,v,i);
        if(lane==0) atomicAdd(a,v);
    }}
    """
    names = ("prophet_xl_forward", "prophet_xl_reverse")
    for reverse, name in enumerate(names):
        code += f"""
        extern "C" __global__ void {name}(
            const float* __restrict__ x,const float* __restrict__ sh,
            const float* __restrict__ weights,const int* __restrict__ offsets,
            const int* __restrict__ nodes,const int* __restrict__ idx,
            float* __restrict__ out,const float* __restrict__ dout,
            float* __restrict__ dx,float* __restrict__ dsh,float* __restrict__ dw,int n){{
            const int lane=threadIdx.x&31;
            const int node=blockIdx.x*{WARPS}+(threadIdx.x>>5);
            if(node>=n)return;
            int begin=offsets[node],stop=offsets[node+1];
        """
        lo = 0
        for spec in groups:
            hi = lo + (spec[0] + 31) // 32
            code += f"if(blockIdx.y<{hi}){{int ch=(blockIdx.y-{lo})*32+lane;\n"
            code += emit_group(spec, reverse) + "\nreturn;}\n"
            lo = hi
        code += "}\n"
    mod = cp.RawModule(code=code, options=("--std=c++17",))
    return tuple(mod.get_function(name) for name in names)


def topology(recv, send, n):
    if recv.dtype not in (torch.long, torch.int32) or send.dtype not in (torch.long, torch.int32):
        raise TypeError("Graph index dtype must be int32 or int64")
    if recv.numel() and not ((recv >= 0) & (recv < n) & (send >= 0) & (send < n)).all().item():
        raise IndexError("Graph index is outside node array")
    r, s = recv.int().contiguous(), send.int().contiguous()
    keys = torch.arange(n + 1, device=s.device, dtype=torch.int32)

    def build(nodes, other):
        ordered, ix = torch.sort(nodes, stable=True)
        return torch.searchsorted(ordered, keys, out_int32=True), other, ix.int()

    return build(r, s), build(s, r)


def launch(kernel, tiles, x, *objs):
    if x.shape[0] == 0:
        return
    args = tuple(np.uint64(t.data_ptr() if t is not None else 0) for t in (x,) + objs)
    n = x.shape[0]
    with cp.cuda.Device(x.device.index), cp.cuda.ExternalStream(
        torch.cuda.current_stream(x.device).cuda_stream
    ):
        kernel(((n + WARPS - 1) // WARPS, tiles), (WARPS * 32,), args + (np.int32(n),))


class _DynamicTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, sh, w, graph, layer):
        with cp.cuda.Device(x.device.index):
            fwd, ctx.rev = kernels(layer.groups, layer.dims, x.device.index)
        ctx.tiles = layer.tiles
        ctx.save_for_backward(x, sh, w, *graph[1])
        out = x.new_empty((len(x), layer.dims[2]))
        launch(fwd, ctx.tiles, x, sh, w, *graph[0], out, None, None, None, None)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        x, sh, w, *graph = ctx.saved_tensors
        dx = torch.empty_like(x)
        dsh = torch.zeros_like(sh)
        dw = torch.empty_like(w)
        launch(ctx.rev, ctx.tiles, x, sh, w, *graph, None, dout.contiguous(), dx, dsh, dw)
        return dx, dsh, dw, None, None


class DynamicConv(nn.Module):
    def __init__(self, tp):
        super().__init__()
        self.dims = (tp.irreps_in1.dim, tp.irreps_in2.dim, tp.irreps_out.dim, tp.weight_numel)
        self.groups = groups_of(tp)
        self.tiles = sum((g[0] + 31) // 32 for g in self.groups)

    def forward(self, x, sh, weights, receivers, senders):
        nx, ny, nz, nw = self.dims
        n, e = len(x), len(receivers)
        if (
            x.shape != (n, nx)
            or weights.shape != (e, nw)
            or sh.shape != (e, ny)
            or senders.shape != (e,)
            or receivers.shape != (e,)
        ):
            raise ValueError("Incorrect Prophet convolution tensor shapes")
        if not x.is_cuda or any(z.device != x.device for z in (sh, weights, senders, receivers)):
            raise ValueError("Expected all inputs on the same CUDA device")
        if any(z.dtype != torch.float32 for z in (x, sh, weights)):
            raise TypeError("Expected FP32")
        if max(n * max(nx, nz), e * max(ny, nw)) >= 2 ** 31:
            raise ValueError("Exceeds int32 offsets")
        graph = topology(receivers, senders, n)
        return _DynamicTP.apply(x.contiguous(), sh.contiguous(), weights.contiguous(), graph, self)


def install(model):
    """Attach to a frozen official model built with use_kernel=False."""
    from prophet.model import TPConvolution

    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Call model.eval().requires_grad_(False) before installation")
    replacements = [
        (m, DynamicConv(m.tp))
        for m in model.modules()
        if isinstance(m, TPConvolution) and not m.kernel
    ]
    if not replacements:
        raise ValueError("No stock e3nn TPConvolution found")
    for m, op in replacements:
        m.tp_conv = op
        m.kernel = True
    return len(replacements)
