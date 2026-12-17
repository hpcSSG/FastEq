"""Wave-per-edge FP32 backward for indexed scalar-Y tensor products."""
from collections import defaultdict
from math import isfinite


def eligible(*, mode, dtype, wave, u, dims, paths, grad_w, grad_y, x_src, y_src, scatter):
    # Bound generated code size and the live accumulator set. No model IDs or
    # particular path counts are needed. One lane processes u / wave channels.
    return (
        mode == "u,u,,u"
        and dtype == "float"
        and wave == 64
        and 0 < u <= 4 * wave
        and u % wave == 0
        and grad_w
        and grad_y
        and x_src
        and not y_src
        and scatter
        and all(isinstance(d, int) and d > 0 for d in dims)
        and sum(dims[:3]) <= 48
        and dims[3] <= 128
        and 0 < paths * (u // wave) <= 256
    )


def emit(columns, dims, u, grad_x):
    """Emit a complete JIT candidate with FastEq's standard backward ABI."""
    iw, ix, ky, nv = dims
    if len(columns) != 5 or len(set(map(len, columns))) != 1:
        raise ValueError("expected five equal-length CWTP path columns")
    triples = defaultdict(list)
    for i, j, k, v, c in zip(*columns):
        if any(not 0 <= index < size for index, size in zip((i, j, k, v), dims)):
            raise ValueError("CWTP path out of range")
        if not isfinite(c):
            raise ValueError("non-finite CWTP coefficient")
        triples[int(i), int(j), int(k)].append((int(v), float(c)))
    if not triples or u <= 0 or u % 64:
        raise ValueError("expected nonempty whole-wave layout")
    # Group paths sharing w, x, y before forming the three derivatives.
    # Emit the vector channel math once and let the compiler unroll tiles.
    body = []
    for k in range(ky):
        body.append(f"float dy{k} = 0.f;")
    body += ["#pragma unroll", f"for (int t=0; t<{u}; t+=64) {{", "const int ch = t + lane;"]
    for i in range(iw):
        body.append(f"float dw{i} = 0.f;")
    if grad_x:
        for j in range(ix):
            body.append(f"float dx{j} = 0.f;")
    loaded = set()
    for (i, j, k), terms in sorted(triples.items(), key=lambda item: item[0][2]):
        for var, expr in [
            (f"w{i}", f"W[wo+{i*u}+ch]"),
            (f"x{j}", f"X[xo+{j*u}+ch]"),
            (f"y{k}", f"Y[e*{ky}+{k}]"),
        ] + [(f"g{v}", f"G[go+{v*u}+ch]") for v, c in terms]:
            if var not in loaded:
                body.append(f"const float {var} = {expr};")
                loaded.add(var)
        q = " + ".join(f"({c!r}f)*g{v}" for v, c in terms)
        body += [
            "{",
            f"const float q = {q};",
            f"const float qy = q*y{k};",
            f"dw{i} += qy*x{j};",
            f"dy{k} += q*w{i}*x{j};",
        ]
        if grad_x:
            body.append(f"dx{j} += qy*w{i};")
        body.append("}")
    for i in range(iw):
        body.append(f"DW[wo+{i*u}+ch] = dw{i};")
    if grad_x:
        for j in sorted({j for _, j, _ in triples}):
            body.append(f"atomicAdd(DX+xo+{j*u}+ch, dx{j});")
    body.append("}")
    for k in range(ky):
        body += [f"dy{k} = wave_sum(dy{k});", f"if (lane==0) DY[e*{ky}+{k}] = dy{k};"]
    code = "\n".join(body)
    return f"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
__device__ __forceinline__ float wave_sum(float x) {{
    #pragma unroll
    for(int d=32; d>0; d>>=1) x += __shfl_down(x,d,64);
    return x;
}}
__global__ void edge_bwd(const float* W,const float* X,const float* Y,const float* G,
    const int* src,const int* dst,float* DW,float* DX,float* DY,int64_t edges) {{
    const int64_t e=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/64;
    if(e>=edges) return;
    const int lane=threadIdx.x%64;
    const int64_t wo=e*{iw*u}, xo=int64_t(src[e])*{ix*u}, go=int64_t(dst[e])*{nv*u};
    {code}
}}
std::vector<torch::Tensor> run(torch::Tensor w,torch::Tensor x,torch::Tensor y,
    torch::Tensor g,torch::Tensor src,torch::Tensor dst,int64_t V) {{
    const int64_t edges=src.numel();
    TORCH_CHECK(w.is_cuda() && edges>0 && edges<=2147483647 && dst.numel()==edges);
    for(const auto& z : {{w,x,y,g,src,dst}})
        TORCH_CHECK(z.device()==w.device() && z.is_contiguous());
    TORCH_CHECK(w.dim()==3 && w.size(0)==edges && w.size(1)=={iw} && w.size(2)=={u});
    TORCH_CHECK(x.dim()==3 && x.size(1)=={ix} && x.size(2)=={u});
    TORCH_CHECK(y.dim()==3 && y.size(0)==edges && y.size(1)=={ky} && y.size(2)==1);
    TORCH_CHECK(g.dim()==3 && g.size(1)=={nv} && V=={nv} && g.size(2)=={u});
    c10::DeviceGuard guard(w.device());
    auto dw=torch::empty_like(w), dy=torch::empty_like(y);
    {"auto dx=torch::zeros_like(x);" if grad_x else ""}
    dim3 block(64);
    dim3 grid((edges*64+block.x-1)/block.x);
    edge_bwd<<<grid,block,0,at::hip::getCurrentHIPStream(w.get_device())>>>(
        w.data_ptr<float>(),x.data_ptr<float>(),y.data_ptr<float>(),g.data_ptr<float>(),
        src.data_ptr<int>(),dst.data_ptr<int>(),dw.data_ptr<float>(),
        {"dx.data_ptr<float>()" if grad_x else "nullptr"},dy.data_ptr<float>(),edges);
    C10_HIP_KERNEL_LAUNCH_CHECK();
    return {{dw,{"dx," if grad_x else ""}dy}};
}}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {{ m.def("run",&run); }}
"""
