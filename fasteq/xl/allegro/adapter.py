"""Experimental FastEq-XL CUDA integration for the eager Allegro tensor track.

One warp owns a center atom's 32 channels. The forward forms the dynamic
environment in registers before contracting it against incident edges. The
reverse traverses those edges twice and reduces the basis adjoints in-warp.
The scalar networks remain live and their gradients flow through PyTorch.
"""
from functools import lru_cache
from pathlib import Path
from types import MethodType
import os
import numpy as np
import torch
import cupy as cp
from nequip.data import AtomicDataDict as D
from allegro.nn import Allegro_Module
from .._schedule import forward_plan, backward_plan


def terms_for(tp):
    arr = tp.w3j.detach().cpu()
    if tp.num_paths == 1:
        arr = arr.unsqueeze(0)
    result = []
    for ids in arr.nonzero().tolist():
        if tp.w3j_is_ij_diagonal:
            p, i, k = ids
            j = i
        else:
            p, i, j, k = ids
        c = f"{arr[tuple(ids)].item():.15e}f"
        result.append((0, k, c, p, j, i))
    return tuple(result)


def emit(meta, terms, reverse):
    u, I, J, K, P, R, irrep, alpha = meta
    # The paths index the real sparse Clebsch-Gordan tensor. Every path has
    # one coefficient per tensor channel; these are not radial weights.
    cfg = {"topk": 4, "placement": "register"}
    plan = backward_plan(terms, cfg, "all") if reverse else forward_plan(terms, cfg)
    order = [terms[i] for i in plan.path_order]
    if reverse:
        s = [
            'extern "C" __global__ void allegro_xl_reverse(const float *x,const float *y,const float *w,const float *c,const int *ptr,const float *norm,const float *a,const float *go,const float *da,float *gx,float *gy,float *gw,int n,int stride){'
        ]
    else:
        s = [
            'extern "C" __global__ void allegro_xl_forward(const float *x,const float *y,const float *w,const float *c,const int *ptr,const float *norm,float *a,float *out,int n,int stride){'
        ]
    s += [
        "int v=(blockIdx.x*blockDim.x+threadIdx.x)/32;",
        "if(v>=n)return;",
        "int lane=threadIdx.x%32;",
        "int h=blockIdx.y*32+lane;",
        "int start=ptr[v],end=ptr[v+1];",
        "const float scale=norm[v];",
        f"const float alpha={alpha:.15e}f;",
    ]
    if u < 32:
        s += ["if(h>=U)return;"]
    s += [f"float c{p}=c[h*P+{p}];" for p in range(P)]
    if not reverse:
        s += [f"float a{j}=0.f;" for j in range(J)]
        s += ["for(int e=start;e<end;++e){"]
        s += [f"float w{r}=w[e*stride+h*R+{r}]*alpha;" for r in range(R)]
        s += [f"a{j}=fmaf(y[e*J+{j}],w{irrep[j]},a{j});" for j in range(J)]
        s += ["}"]
        s += [f"a{j}*=scale; a[(v*U+h)*J+{j}]=a{j};" for j in range(J)]
    else:
        for j in range(J):
            s += [f"float a{j}=a[(v*U+h)*J+{j}];", f"float da{j}=da?da[(v*U+h)*J+{j}]:0.f;"]
    s += ["for(int e=start;e<end;++e){"]
    s += [f"float x{i}=x[(e*U+h)*I+{i}];" for i in range(I)]
    if not reverse:
        s += [f"float z{k}=0.f;" for k in range(K)]
        for _, k, cf, p, j, i in order:
            s += [f"z{k}=fmaf({cf}*c{p}*a{j},x{i},z{k});"]
        s += [f"out[(e*U+h)*K+{k}]=z{k};" for k in range(K)]
        s += ["}"]
    else:
        s += [f"float g{k}=go?go[(e*U+h)*K+{k}]:0.f;" for k in range(K)]
        s += [f"float dx{i}=0.f;" for i in range(I)]
        for _, k, cf, p, j, i in order:
            s += [
                f"{{ float q={cf}*c{p}*g{k}; dx{i}=fmaf(q,a{j},dx{i}); da{j}=fmaf(q,x{i},da{j}); }}"
            ]
        s += [f"gx[(e*U+h)*I+{i}]=dx{i};" for i in range(I)]
        s += ["}"]
        s += [f"da{j}*=scale*alpha;" for j in range(J)]
        s += ["for(int e=start;e<end;++e){"]
        s += [f"float w{r}=w[e*stride+h*R+{r}],dw{r}=0.f;" for r in range(R)]
        for j, r in enumerate(irrep):
            s += [f"dw{r}=fmaf(y[e*J+{j}],da{j},dw{r});", f"reduce(gy+e*J+{j},da{j}*w{r},lane);"]
        s += [f"gw[(e*U+h)*R+{r}]=dw{r};" for r in range(R)]
        s += ["}"]
    return "\n".join(s + ["}"])


@lru_cache(maxsize=16)
def build(meta, terms, device):
    u, I, J, K, P, R, _, _ = meta
    src = f"""constexpr int U={u}, I={I}, J={J}, K={K}, P={P}, R={R};
    __device__ __forceinline__ void reduce(float *dst,float v,int lane){{
        constexpr int W=U<32?U:32;
        constexpr unsigned mask=0xffffffffu>>(32-W);
        #pragma unroll
        for(int d=W/2;d>0;d/=2)v+=__shfl_down_sync(mask,v,d,W);
        if(lane==0){{if(U<=32)*dst=v; else atomicAdd(dst,v);}}
    }}
"""
    src += emit(meta, terms, False) + "\n" + emit(meta, terms, True) + "\n"
    if os.getenv("AG_DUMP"):
        p = Path(os.environ["AG_DUMP"])
        p.mkdir(exist_ok=True)
        (p / f"allegro_{u}_{I}_{J}_{K}_{P}.cu").write_text(src)
    mod = cp.RawModule(code=src, options=("--std=c++17",))
    return mod.get_function("allegro_xl_forward"), mod.get_function("allegro_xl_reverse")


def launch(kernel, n, u, device, args, stride):
    if not n:
        return
    pointers = tuple(np.uint64(t.data_ptr() if t is not None else 0) for t in args)
    with cp.cuda.Device(device), cp.cuda.ExternalStream(
        torch.cuda.current_stream(device).cuda_stream
    ):
        kernel(((n + 3) // 4, (u + 31) // 32), (128,), pointers + (np.int32(n), np.int32(stride)))


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, c, ptr, norm, meta, terms):
        u, I, J, K, P, R, _, _ = meta
        e, n = len(y), len(ptr) - 1
        if (
            x.shape != (e, u, I)
            or y.shape != (e, J)
            or w.shape != (e, u * R)
            or c.shape != (u, P)
            or norm.numel() != n
        ):
            raise ValueError("Bad shape")
        if not x.is_cuda or any(
            t.device != x.device or t.dtype != torch.float32 for t in (x, y, w, c, norm)
        ):
            raise TypeError("CUDA FP32 only")
        if ptr.device != x.device or ptr.dtype != torch.int32 or not ptr.is_contiguous():
            raise TypeError("Expected contiguous int32 CSR offsets on the input device")
        if not all(t.is_contiguous() for t in (x, y, c, norm)) or w.stride(1) != 1:
            raise ValueError("Bad layout")
        if max(e * u * max(I, J, K, R), n * u * J, e * w.stride(0)) >= 2 ** 31:
            raise ValueError("Index overflow")
        with cp.cuda.Device(x.device.index):
            fwd, ctx.rev = build(meta, terms, x.device.index)
        out = x.new_empty((e, u, K))
        a = x.new_empty((n, u, J))
        ctx.set_materialize_grads(False)
        launch(fwd, n, u, x.device.index, (x, y, w, c, ptr, norm, a, out), w.stride(0))
        ctx.save_for_backward(x, y, w, c, ptr, norm, a)
        return out, a

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, go, da):
        x, y, w, c, ptr, norm, a = ctx.saved_tensors
        n, u = a.shape[:2]
        gx = torch.empty_like(x)
        gy = torch.zeros_like(y) if u > 32 else torch.empty_like(y)
        gw = w.new_empty(w.shape)
        launch(
            ctx.rev,
            n,
            u,
            x.device.index,
            (
                x,
                y,
                w,
                c,
                ptr,
                norm,
                a,
                None if go is None else go.contiguous(),
                None if da is None else da.contiguous(),
                gx,
                gy,
                gw,
            ),
            w.stride(0),
        )
        return gx, gy, gw, None, None, None, None, None


class Segment:
    def __init__(self, tp, weighter):
        u = tp.mul
        if u not in (8, 16, 32, 64, 128):
            raise NotImplementedError("Unrecognized Allegro contract")
        if tp.weights.requires_grad:
            raise ValueError("Freeze model first")
        if not tp.weights.is_cuda or tp.weights.dtype != torch.float32:
            raise TypeError("Install on the final CUDA device with FP32 weights")
        self.path = tp.weights
        self.terms = terms_for(tp)
        irrep = tuple(
            k if weighter.weight_individual_irreps else 0
            for k, (_, ir) in enumerate(tp.irreps_in2)
            for _ in range(ir.dim)
        )
        alpha = float(weighter.alpha)
        if tp.scatter_factor is not None:
            alpha *= float(tp.scatter_factor)
        self.meta = (
            u,
            tp.base_dim1,
            tp.base_dim2,
            tp.base_dim_out,
            tp.num_paths,
            weighter.weight_numel // u,
            irrep,
            alpha,
        )
        self.c = (
            tp.weights.reshape(u if tp.path_channel_coupling else 1, tp.num_paths)
            .expand(u, -1)
            .contiguous()
        )

    def __call__(self, x, basis, w, ptr, norm):
        if self.path.requires_grad:
            raise ValueError("Training unsupported")
        if w.stride(-1) != 1:
            w = w.contiguous()
        return _Fused.apply(
            x.contiguous(), basis.contiguous(), w, self.c, ptr, norm, self.meta, self.terms
        )


class TensorTrack:
    def __init__(self, module):
        self.layers = [Segment(tp, module._env_weighter) for tp in module.tps]
        self.edges = None

    def csr(self, ei, n):
        # Inference tensors lack a version counter. Rebuild their topology each call.
        version = None if ei.is_inference() else ei._version
        if version is not None and ei is self.edges and n == self.n and self.version == version:
            return self.ptr
        if ei.ndim != 2 or ei.shape[0] != 2 or ei.dtype not in (torch.int64, torch.int32):
            raise TypeError("integer [2, E] edges required")
        ctr = ei[0].contiguous()
        if ctr.numel() and not bool((ctr[1:] >= ctr[:-1]).all() & (ctr[0] >= 0) & (ctr[-1] < n)):
            raise ValueError("Edges must be sorted by center")
        if ctr.numel() >= 2 ** 31:
            raise ValueError("Index overflow")
        self.ptr = torch.searchsorted(
            ctr, torch.arange(n + 1, device=ctr.device, dtype=ctr.dtype), out_int32=True
        )
        self.edges = ei
        self.n = n
        self.version = version
        return self.ptr


def _forward(self, data):
    track = self._xl
    ei = data[D.EDGE_INDEX_KEY]
    n = D.num_nodes(data)
    y = data[self.tensor_basis_in_field]
    if ei.device != y.device or ei.shape[1] != len(y):
        raise ValueError("inconsistent edge index")
    ptr = track.csr(ei, n)
    norm = getattr(self, "avg_num_neighbors_norm", None)
    if norm is None:
        # In 0.8.0 the FP32 normalization factor is part of the contracter.
        scale = y.new_ones(n)
    else:
        scale = data.get(norm.norm_key)
        if scale is None or len(scale) != n:
            scale = (
                norm.norm_const.expand(n, -1)
                if norm.norm_shortcut
                else norm.norm_const[data[D.ATOM_TYPE_KEY][:n]]
            )
            data[norm.norm_key] = scale
    if scale.requires_grad:
        raise ValueError("constant normalization required")
    scale = scale.contiguous()
    x = data[self.tensor_features_in_field]
    proj = self.first_layer_env_embed_projection(data[self.scalar_in_field])
    h = self.num_scalar_features
    acc = [proj[:, :h]]
    for i, (core, mlp) in enumerate(zip(track.layers, self.latents)):
        x, a = core(x, y, proj[:, h:], ptr, scale)
        z = x[:, :, : self._n_scalar_outs[i]].flatten(1)
        proj = mlp(torch.cat([*acc, z], dim=-1))
        acc.append(proj[:, :h])
    if norm is not None:
        data[D.NODE_FEATURES_KEY] = a.flatten(1)
    data[self.scalar_out_field] = torch.cat(acc, dim=-1)
    return data


def install(model):
    """Patch frozen eager Allegro modules on their final CUDA device, in place."""
    targets = [m for m in model.modules() if isinstance(m, Allegro_Module)]
    if len(targets) != 1:
        raise ValueError("Expected a single eager Allegro_Module")
    target = targets[0]
    if target.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Use .eval().requires_grad_(False) before installing")
    target._xl = TensorTrack(target)
    target.forward = MethodType(_forward, target)
    return model
