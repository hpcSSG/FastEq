"""SevenNet-0 inference adapter for FastEq-XL. FP32, one GPU, frozen weights.

One warp owns 32 multiplicity channels of one irrep group on a receiver
(forward) or sender (backward). Both passes regenerate the spline values.
Only the geometry VJP sums over groups/warps with atomics. The sender VJP
uses transpose CSR to avoid any node-feature scatter.
"""
from pathlib import Path
import os
from functools import lru_cache
from collections import defaultdict
import cupy as cp
import numpy as np
import torch
from torch import nn
from e3nn import o3
from .._schedule import forward_plan, backward_plan

OPTIONS = dict(topk=4, placement="register")
WARPS = 4
PACK = os.getenv("FE7_PACK", "0") == "1"


def group_terms(tp):
    """Yield e3nn coupling paths and exact normalization per input irrep."""
    groups = defaultdict(list)
    x_slices, y_slices, z_slices = [
        u.slices() for u in (tp.irreps_in1, tp.irreps_in2, tp.irreps_out)
    ]
    off = 0
    seen = set()
    for inst in tp.instructions:
        i, j, k = inst.i_in1, inst.i_in2, inst.i_out
        mul, ix = tp.irreps_in1[i]
        my, iy = tp.irreps_in2[j]
        mz, iz = tp.irreps_out[k]
        if (
            inst.connection_mode != "uvu"
            or not inst.has_weight
            or my != 1
            or mul != mz
            or mul % 32
            or k in seen
            or inst.path_shape != (mul, 1)
        ):
            raise NotImplementedError(
                "Expected exclusive uvu paths with channel counts divisible by 32"
            )
        seen.add(k)
        cg = o3.wigner_3j(ix.l, iy.l, iz.l, dtype=torch.float64) * float(inst.path_weight)
        nonzero = []
        for a, b, c in (cg.abs() > 1e-12).nonzero().tolist():
            nonzero.append((a, y_slices[j].start + b, c, format(cg[a, b, c].item(), ".16e") + "f"))
        groups[i].append((off, z_slices[k].start, iz.dim, tuple(nonzero)))
        off += mul
    if (
        off != tp.weight_numel
        or len(seen) != len(tp.irreps_out)
        or len(groups) != len(tp.irreps_in1)
    ):
        raise ValueError("Incomplete uvu path coverage")
    return tuple(
        (mul, ir.dim, x_slices[i].start, tuple(groups[i]))
        for i, (mul, ir) in enumerate(tp.irreps_in1)
    )


def emit_group(group, rev, need_x):
    mul, dx, xbase, paths = group
    terms = []
    outpos = []
    for w, (_, start, dz, cg) in enumerate(paths):
        for x, y, z, c in cg:
            terms.append((0, len(outpos) + z, c, w, y, x))
        if rev and PACK:
            outpos.extend(f"{start+z*mul}+ch" for z in range(dz))
        else:
            outpos.extend(f"{start+z}+ch*{dz}" for z in range(dz))
    if rev:
        plan = backward_plan(terms, OPTIONS, "all")
    else:
        plan = forward_plan(terms, OPTIONS)
    order = [terms[i] for i in plan.path_order]
    ys = sorted(set(t[4] for t in terms))
    pre = []
    body = []
    post = []
    for x in range(dx):
        pos = f"node*NX+{xbase+x}+ch*{dx}"
        if rev:
            pre.append(f"float x{x}=x[{pos}];")
            if need_x:
                pre.append(f"float gx{x}=0.f;")
                post.append(f"gx[{pos}]=gx{x};")
        else:
            body.append(f"float x{x}=x[other*NX+{xbase+x}+ch*{dx}];")
    for z, pos in enumerate(outpos):
        if not rev:
            pre.append(f"float v{z}=0.f;")
            post.append(f"out[node*NZ+{pos}]=v{z};")
        else:
            body.append(f"float v{z}=go[other*NZ+{pos}];")
    for y in ys:
        body.append(f"float y{y}=sh[e*NY+{y}];")
        if rev:
            body.append(f"float gy{y}=0.f;")
    if rev:
        body.append("float gr=0.f;")
    # LARS path order drives load order. Coefficients packed in float4.
    loaded = set()
    for _, z, c, w, y, x in order:
        if w in loaded:
            continue
        loaded.add(w)
        off = paths[w][0]
        body += [
            f"float4 c{w}=table[row*NW+{off}+ch];",
            f"float b{w}=fmaf(t,fmaf(t,c{w}.w,c{w}.z),c{w}.y);",
            f"float w{w}=fmaf(t,b{w},c{w}.x);",
        ]
        if rev:
            body.append(f"float d{w}=fmaf(t,fmaf(2.f*t,c{w}.w,c{w}.z),b{w});")
    # Multiplicity and per-irrep component are separate axes (mul_ir).
    if rev:
        grouped = defaultdict(list)
        for _, z, c, w, y, x in order:
            grouped[w, x].append((z, c, y))
        for (w, x), values in grouped.items():
            body += ["{", f"float wx=w{w}*x{x};", "float dot=0.f;"]
            for z, c, y in values:
                body += [f"gy{y}=fmaf(({c}*v{z}),wx,gy{y});", f"dot=fmaf(({c}*v{z}),y{y},dot);"]
            if need_x:
                body.append(f"gx{x}=fmaf(w{w},dot,gx{x});")
            body += [f"gr=fmaf(dot,x{x}*d{w},gr);", "}"]
        body.append("reduce_store(dr+e,gr*inv_h,lane);")
        for y in ys:
            body.append(f"reduce_store(dsh+e*NY+{y},gy{y},lane);")
    else:
        for _, z, c, w, y, x in order:
            body.append(f"v{z}=fmaf({c}*y{y},x{x}*w{w},v{z});")
    return "\n".join(
        pre
        + [
            "for(int j=start;j<end;j++){",
            "const int e=perm[j];" if rev else "const int e=j;",
            "const int other=nodes[e];",
            "const double u=((double)r[e]-r0)*inv_h;",
            "const int row=max(0,min(ROWS-1,__double2int_rd(u)));",
            "const float t=(float)(u-row);",
        ]
        + body
        + ["}"]
        + post
    )


@lru_cache(maxsize=24)
def compile_pair(groups, nx, ny, nz, nw, rows, need_x, device):
    code = f"""
    #define NX {nx}
    #define NY {ny}
    #define NZ {nz}
    #define NW {nw}
    #define ROWS {rows}
    __device__ __forceinline__ void reduce_store(float* dst,float val,int lane){{
        #pragma unroll
        for(int k=16;k;k>>=1) val+=__shfl_down_sync(0xffffffffu,val,k);
        if(lane==0) atomicAdd(dst,val);
    }}
    """
    names = []
    for rev in (False, True):
        name = "fe7_reverse" if rev else "fe7_forward"
        names.append(name)
        code += f"""
        extern "C" __global__ void {name}(
            const float* __restrict__ x, const float* __restrict__ sh,
            const float* __restrict__ r, const float4* __restrict__ table,
            const int* __restrict__ offsets, const int* __restrict__ nodes,
            const int* __restrict__ perm, float* __restrict__ out,
            const float* __restrict__ go, float* __restrict__ gx,
            float* __restrict__ dsh, float* __restrict__ dr,
            const double r0, const double inv_h, const int N){{
            const int lane=threadIdx.x&31;
            const int node=blockIdx.x*{WARPS}+(threadIdx.x>>5);
            if(node>=N)return;
            const int start=offsets[node],end=offsets[node+1];
        """
        base = 0
        for group in groups:
            code += f"if(blockIdx.y<{base+group[0]//32}){{\nconst int ch=(blockIdx.y-{base})*32+lane;\n"
            code += emit_group(group, rev, need_x) + "\nreturn;}\n"
            base += group[0] // 32
        code += "}\n"
    if os.getenv("FE7_DUMP"):
        path = Path(os.environ["FE7_DUMP"])
        path.mkdir(exist_ok=True, parents=True)
        (path / f"sevennet_{nx}_{nz}_{int(need_x)}.cu").write_text(code)
    mod = cp.RawModule(code=code, options=("--std=c++17",))
    return tuple(mod.get_function(name) for name in names)


def launch(k, n, tiles, objects, r0, inv_h):
    if not n:
        return
    args = tuple(np.uint64(v.data_ptr() if v is not None else 0) for v in objects)
    args += (np.float64(r0), np.float64(inv_h), np.int32(n))
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        k(((n + WARPS - 1) // WARPS, tiles), (32 * WARPS,), args)


class Graph:
    """One shared graph per model. Cache only integer topology, never live distances."""

    def __init__(self):
        self.edges = None

    def get(self, ei, n):
        version = None if ei.is_inference() else ei._version
        if version is not None and ei is self.edges and n == self.n and version == self.version:
            return self.tensors
        if ei.ndim != 2 or ei.size(0) != 2 or ei.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected an integer edge index of shape (2, E)")
        if ei.size(1) >= 2 ** 31:
            raise ValueError("int32 edge range")
        if ei.numel() and ((ei < 0).any() | (ei >= n).any()).item():
            raise ValueError("Edge index out of bounds")
        dst, src = ei.int().contiguous()
        if not torch.all(dst[1:] >= dst[:-1]).item():
            raise ValueError("sort edges by receiver before calling")
        ids = torch.arange(n + 1, device=ei.device, dtype=torch.int32)
        by_src, perm = torch.sort(src, stable=True)
        self.tensors = (
            dst,
            src,
            torch.searchsorted(dst, ids, out_int32=True),
            torch.searchsorted(by_src, ids, out_int32=True),
            perm.int(),
        )
        self.edges = ei
        self.n = n
        self.version = version
        return self.tensors


class _Conv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, sh, r, table, topo, layer):
        n = x.shape[0]
        dst, src, offsets, back, perm = topo
        ctx.save_for_backward(x, sh, r, table, dst, back, perm)
        ctx.layer = layer
        ctx.has_x = ctx.needs_input_grad[0]
        out = x.new_empty((n, layer.nz))
        fwd, ctx.rev = compile_pair(
            layer.groups,
            x.size(1),
            sh.size(1),
            layer.nz,
            table.size(1),
            table.size(0),
            ctx.has_x,
            x.device.index,
        )
        launch(
            fwd,
            n,
            layer.tiles,
            (x, sh, r, table, offsets, src, None, out, None, None, None, None),
            layer.r0,
            layer.inv_h,
        )
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, go):
        x, sh, r, table, dst, back, perm = ctx.saved_tensors
        gx = torch.empty_like(x) if ctx.has_x else None
        dsh = torch.zeros_like(sh)
        dr = torch.zeros_like(r)
        layer = ctx.layer
        go = go.contiguous()
        if PACK:
            go = go.index_select(1, layer.pack)
        with cp.cuda.Device(x.device.index):
            launch(
                ctx.rev,
                len(x),
                layer.tiles,
                (x, sh, r, table, back, dst, perm, None, go, gx, dsh, dr),
                layer.r0,
                layer.inv_h,
            )
        return gx, dsh, dr, None, None, None


class FastEqXLConv(nn.Module):
    def __init__(self, conv, graph):
        super().__init__()
        self.graph = graph
        self.key_x = conv.key_x
        self.key_weight_input = conv.key_weight_input
        self.key_edge_idx = conv.key_edge_idx
        self.key_filter = conv.key_filter
        tp = conv.convolution
        if not hasattr(tp, "instructions") or not hasattr(conv.weight_nn, "coef"):
            raise ValueError(
                "Use an e3nn SevenNet-0 calculator with radial_table=True and fused=False"
            )
        self.groups = group_terms(tp)
        self.tiles = sum(g[0] // 32 for g in self.groups)
        self.nz = tp.irreps_out.dim
        self.nx = tp.irreps_in1.dim
        self.ny = tp.irreps_in2.dim
        self.r0, self.inv_h = conv.weight_nn.r0, conv.weight_nn.inv_h
        coef = conv.weight_nn.coef.detach().transpose(1, 2).contiguous()
        if not getattr(conv, "denominator_folded", False):
            coef.div_(conv.denominator.detach())
        if (
            coef.ndim != 3
            or coef.size(0) < 1
            or coef.shape[1:] != (tp.weight_numel, 4)
            or coef.data_ptr() % 16
            or coef.numel() // 4 >= 2 ** 31
        ):
            raise ValueError("Expected an aligned FP32 cubic table per path and channel")
        self.register_buffer("coef", coef)
        if PACK:
            perm = torch.cat(
                [
                    torch.arange(s.start, s.stop).view(m, ir.dim).T.flatten()
                    for (m, ir), s in zip(tp.irreps_out, tp.irreps_out.slices())
                ]
            )
            self.register_buffer("pack", perm.to(coef.device))

    def forward(self, data):
        x = data[self.key_x].contiguous()
        sh = data[self.key_filter].contiguous()
        r = data[self.key_weight_input].contiguous()
        ei = data[self.key_edge_idx]
        if (
            ei.ndim != 2
            or ei.size(0) != 2
            or x.ndim != 2
            or x.size(1) != self.nx
            or sh.shape != (ei.size(1), self.ny)
            or r.numel() != ei.size(1)
        ):
            raise ValueError("Incompatible node, harmonic, distance or edge-index dimensions")
        if (
            not x.is_cuda
            or ei.device != x.device
            or any(v.device != x.device or v.dtype != torch.float32 for v in (x, sh, r, self.coef))
        ):
            raise ValueError("Use FP32 features and tables on the same CUDA device as the graph")
        if max(x.numel(), sh.numel(), x.size(0) * self.nz) >= 2 ** 31:
            raise ValueError("Graph exceeds int32 kernel indexing limits")
        with cp.cuda.Device(x.device.index):
            data[self.key_x] = _Conv.apply(
                x, sh, r, self.coef, self.graph.get(ei, x.size(0)), self
            )
        return data


def install(calc):
    """Replace all five table-backed convolutions of a frozen SevenNet-0 calculator."""
    if any(p.requires_grad for p in calc.model.parameters()):
        raise ValueError("Freeze model weights before installing fast inference kernels")
    graph = Graph()
    layers = {
        k: FastEqXLConv(v, graph)
        for k, v in calc.model._modules.items()
        if k.endswith("_convolution")
    }
    if len(layers) != 5:
        raise ValueError("Expected five SevenNet-0 convolution layers")
    calc.model._modules.update(layers)
    return calc
