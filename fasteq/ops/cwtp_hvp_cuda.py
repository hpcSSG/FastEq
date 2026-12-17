"""Generate two native CUDA kernels for the full squared-output CWTP HVP."""
from collections import Counter
from hashlib import sha256


def _kernel(paths, dims, mixed):
    iw, ix, ky, nv, u = dims
    name = "mixed" if mixed else "finish"
    code = [
        f"""
__global__ void {name}(PARAMS) {{
    constexpr int U = {u};
    const long long e = blockIdx.x;
    const int s = src[e], r = dst[e];
    const int lane = threadIdx.x & 31;
    for (int ch = threadIdx.x; ch < ((U + 31) / 32) * 32; ch += blockDim.x) {{
        const bool valid = ch < U;
        const long long ew = e * {iw} * U + ch;
        const int sx = s * {ix} * U + ch;
        const int rf = r * {nv} * U + ch;
    """
    ]
    left = [Counter(p[k] for p in paths) for k in range(4)]
    seen = set()

    def load(var, buf, addr):
        if var not in seen:
            seen.add(var)
            code.append(f"const float {var} = valid ? {buf}[{addr}] : 0.f;")

    def add(k, idx, expr):
        var = f"acc{k}_{idx}"
        if var in seen:
            code.append(f"{var} += {expr};")
        else:
            seen.add(var)
            code.append(f"float {var} = {expr};")
        left[k][idx] -= 1
        if left[k][idx]:
            return
        if k == 0:
            op = "=" if mixed else "+="
            code.append(f"if (valid) hw[ew + {idx}*U] {op} {var};")
        elif k == 2:
            # Invalid tail lanes carry zero and still participate in the shuffle.
            code.append(f"warp_add(hy + e*{ky} + {idx}, {var}, lane);")
        else:
            ptr = "hx + sx" if k == 1 else "t + rf"
            code.append(f"if (valid) atomicAdd({ptr} + {idx}*U, {var});")

    for n, (i, j, k, v, coefficient) in enumerate(paths):
        c = f"({float(coefficient)!r}f)"
        load(f"w{i}", "W", f"ew + {i}*U")
        load(f"x{j}", "X", f"sx + {j}*U")
        load(f"y{k}", "Y", f"e*{ky} + {k}")
        load(f"g{v}", "F" if mixed else "t", f"rf + {v}*U")
        code.append(f"const float cy{n} = {c} * y{k};")
        if mixed:
            load(f"a{i}", "A", f"ew + {i}*U")
            load(f"b{j}", "B", f"sx + {j}*U")
            load(f"d{k}", "D", f"e*{ky} + {k}")
            code.append(f"const float cd{n} = {c} * d{k};")
            code.append(f"const float pair{n} = a{i}*x{j} + w{i}*b{j};")
            add(3, v, f"pair{n}*cy{n} + w{i}*x{j}*cd{n}")
            add(0, i, f"g{v}*(b{j}*cy{n} + x{j}*cd{n})")
            add(1, j, f"g{v}*(a{i}*cy{n} + w{i}*cd{n})")
            add(2, k, f"pair{n}*g{v}*{c}")
        else:
            add(0, i, f"g{v}*x{j}*cy{n}")
            add(1, j, f"g{v}*w{i}*cy{n}")
            add(2, k, f"g{v}*w{i}*x{j}*{c}")
    return "\n".join(code + ["}}"])


def build_cuda_hvp(instructions, dims):
    from torch.utils.cpp_extension import load_inline

    paths = [
        (*op.args[:4], op.args[11]) for op in instructions if op.op == "double_bwd_fma_resident"
    ]
    source = r"""
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#define PARAMS const float *W, const float *X, const float *Y, const float *F, const float *A, const float *B, const float *D, const int *src, const int *dst, float *t, float *hw, float *hx, float *hy
__device__ __forceinline__ void warp_add(float *ptr, float val, int lane) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        val += __shfl_down_sync(0xffffffff, val, delta);
    if (!lane) atomicAdd(ptr, val);
}
"""
    source += _kernel(paths, dims, True) + _kernel(paths, dims, False)
    source += r"""
void run(std::vector<at::Tensor> z, int warps) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    int edges = z[7].numel();
    #define P(i) z[i].data_ptr<float>()
    #define ARGS P(0),P(1),P(2),P(3),P(4),P(5),P(6),z[7].data_ptr<int>(),z[8].data_ptr<int>(),P(9),P(10),P(11),P(12)
    mixed<<<edges,32*warps,0,stream>>>(ARGS);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    finish<<<edges,32*warps,0,stream>>>(ARGS);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
    return load_inline(
        name="fasteq_cuda_hvp_" + sha256(source.encode()).hexdigest()[:16],
        cpp_sources="void run(std::vector<at::Tensor>, int);",
        cuda_sources=source,
        functions=["run"],
        extra_cuda_cflags=["-O3"],
    )
