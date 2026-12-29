// Private frozen-MatRIS CUDA extension. All indices/layouts come from processgraph.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <optional>

namespace {
using at::Tensor;
constexpr int D = 128;
constexpr int TPB = 256;

// Each thread owns a whole (bond, channel) group. No tile boundary enters
// the normalization. Keep common group lengths in registers. The fallback
// streams arbitrary larger groups through the same probability allocation.
__global__ void softmax_kernel(float *x, const int *ptr, const int *order) {
    const int first = ptr[blockIdx.x], end = ptr[blockIdx.x + 1];
    if (first == end) return;
    const int col = threadIdx.x;
    float mx = -CUDART_INF_F, total = 0.f;
    constexpr int CAP = 40;
    if (end - first <= CAP) {
        float reg[CAP];
        #pragma unroll
        for (int k = 0; k < CAP; ++k) {
            if (k < end - first) {
                reg[k] = x[int64_t(order[first + k]) * D + col];
                mx = fmaxf(mx, reg[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < CAP; ++k) {
            if (k < end - first) {
                reg[k] = expf(reg[k] - mx);
                total += reg[k];
            }
        }
        const float inv = 1.f / total;
        #pragma unroll
        for (int k = 0; k < CAP; ++k)
            if (k < end - first) x[int64_t(order[first + k]) * D + col] = reg[k] * inv;
    } else {
        for (int k = first; k < end; ++k) mx = fmaxf(mx, x[int64_t(order[k]) * D + col]);
        for (int k = first; k < end; ++k) {
            float &val = x[int64_t(order[k]) * D + col];
            val = expf(val - mx);
            total += val;
        }
        const float inv = 1.f / total;
        for (int k = first; k < end; ++k) x[int64_t(order[k]) * D + col] *= inv;
    }
}

// Each invocation processes a partial tile, so reductions use atomics even
// when the original graph grouped adjacent rows by one of the two indices.
__global__ void attention_kernel(int64_t n, const int64_t *src, const int64_t *dst,
        const float *sa, const float *ta, const float *val, const float *angles,
        const float *scale, float *so, float *to, float *next) {
    const int64_t i = int64_t(blockIdx.x) * TPB + threadIdx.x;
    if (i >= n) return;
    const int ch = i % D;
    const float v = val[i];
    atomicAdd(so + src[i/D]*D + ch, sa[i] * v);
    atomicAdd(to + dst[i/D]*D + ch, ta[i] * v);
    next[i] = fmaf(scale[ch], angles[i], v);
}

__global__ void attention_grad_kernel(int64_t n, const int64_t *src, const int64_t *dst,
        const float *sa, const float *ta, const float *val, const float *so, const float *to,
        const float *dso, const float *dto, const float *dnext, float *dv, float *ds, float *dt) {
    const int64_t i = int64_t(blockIdx.x) * TPB + threadIdx.x;
    if (i >= n) return;
    const int64_t s = src[i/D] * D + i%D, t = dst[i/D] * D + i%D;
    const float gs = sa[i] * dso[s], gt = ta[i] * dto[t];
    dv[i] = gs + gt + dnext[i];
    ds[i] = gs * (val[i] - so[s]);
    dt[i] = gt * (val[i] - to[t]);
}

__global__ void refine_kernel(int64_t n, const int64_t *src, const int64_t *dst,
        const float *env, const float *msg, float *out, const float *angles,
        const float *scale, const float *update, float *next) {
    const int64_t i = int64_t(blockIdx.x) * TPB + threadIdx.x;
    if (i >= n) return;
    const int64_t s = src[i/D] * D + i%D, t = dst[i/D] * D + i%D;
    atomicAdd(out + t, msg[i] * (env[s] * env[t]));
    if (next) next[i] = fmaf(scale[i%D], angles[i], update[i]);
}

__global__ void refine_grad_kernel(int64_t n, const int64_t *src, const int64_t *dst,
        const float *env, const float *msg, const float *dout, float *dm, float *de) {
    const int64_t i = int64_t(blockIdx.x) * TPB + threadIdx.x;
    if (i >= n) return;
    const int64_t s = src[i/D] * D + i%D, t = dst[i/D] * D + i%D;
    const float es = env[s], et = env[t], g = dout[t], d = g * msg[i];
    dm[i] = g * (es * et);
    atomicAdd(de + s, d * et);
    atomicAdd(de + t, d * es);
}

// Input order of the GatedMLP is [angle, (center atom), target, source].
__global__ void scatter_kernel(int64_t n, const int64_t *src, const int64_t *dst,
        const int64_t *center, const float *dx, const float *dnext,
        const float *scale, float *da, float *db, float *dh) {
    const int64_t i = int64_t(blockIdx.x) * TPB + threadIdx.x;
    if (i >= n) return;
    const int ch = i % D;
    const int64_t j = i / D;
    const float *p = dx + j * (center ? 4 : 3) * D + ch;
    da[i] = dnext ? fmaf(dnext[i], scale[ch], *p) : *p;
    if (center) {
        p += D;
        atomicAdd(dh + center[j]*D + ch, *p);
    }
    atomicAdd(db + dst[j]*D + ch, p[D]);
    atomicAdd(db + src[j]*D + ch, p[2*D]);
}

struct Launch {
    const Tensor& ref;
    c10::cuda::CUDAGuard guard;
    cudaStream_t stream;
    int64_t n;
    int blocks;
    explicit Launch(const Tensor &x) : ref(x), guard(x.device()), stream(c10::cuda::getCurrentCUDAStream()),
        n(x.numel()), blocks((n+TPB-1)/TPB) {
        TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==at::kFloat &&
                    x.dim()==2 && x.size(1)==D, "expected contiguous CUDA Float[N,128]");
    }
    float *f(const Tensor &v, int64_t len=-1) const {
        TORCH_CHECK(v.device()==ref.device() && v.is_contiguous() && v.numel()==(len<0?n:len),
                    "invalid float tensor: ", v.sizes());
        return v.data_ptr<float>();
    }
    const int64_t *idx(const Tensor &v) const {
        TORCH_CHECK(v.device()==ref.device() && v.is_contiguous() && v.numel()==n/D,
                    "invalid graph indices");
        return v.data_ptr<int64_t>();
    }
};

void normalize(Tensor x, Tensor ptr, Tensor order) {
    Launch l(x);
    TORCH_CHECK(ptr.device()==x.device() && order.device()==x.device() &&
        ptr.is_contiguous() && order.is_contiguous() && ptr.numel()>0 && order.numel()==x.size(0));
    if (!l.n) return;
    softmax_kernel<<<ptr.numel()-1,D,0,l.stream>>>(l.f(x), ptr.data_ptr<int>(), order.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention(Tensor s, Tensor t, Tensor sa, Tensor ta, Tensor v, Tensor a, Tensor w,
               Tensor so, Tensor to, Tensor next) {
    Launch l(v);
    if (!l.n) return;
    attention_kernel<<<l.blocks,TPB,0,l.stream>>>(l.n,l.idx(s),l.idx(t),l.f(sa),l.f(ta),l.f(v),
        l.f(a),l.f(w,D),l.f(so,so.numel()),l.f(to,so.numel()),l.f(next));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_grad(Tensor s, Tensor t, Tensor sa, Tensor ta, Tensor v, Tensor so, Tensor to,
                    Tensor dso, Tensor dto, Tensor dn, Tensor dv, Tensor ds, Tensor dt) {
    Launch l(v);
    if (!l.n) return;
    auto b = so.numel();
    attention_grad_kernel<<<l.blocks,TPB,0,l.stream>>>(l.n,l.idx(s),l.idx(t),l.f(sa),l.f(ta),l.f(v),
        l.f(so,b),l.f(to,b),l.f(dso,b),l.f(dto,b),l.f(dn),l.f(dv),l.f(ds),l.f(dt));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

using Opt = std::optional<Tensor>;
void refine(Tensor s, Tensor t, Tensor env, Tensor msg, Tensor out, Tensor a, Tensor w,
            Opt update, Opt next) {
    Launch l(msg);
    TORCH_CHECK(bool(update)==bool(next));
    if (!l.n) return;
    refine_kernel<<<l.blocks,TPB,0,l.stream>>>(l.n,l.idx(s),l.idx(t),l.f(env,out.numel()),l.f(msg),
        l.f(out,out.numel()),l.f(a),l.f(w,D),update ? l.f(*update) : nullptr,next ? l.f(*next) : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void refine_grad(Tensor s, Tensor t, Tensor env, Tensor msg, Tensor dout, Tensor dm, Tensor de) {
    Launch l(msg);
    if (!l.n) return;
    auto b = env.numel();
    refine_grad_kernel<<<l.blocks,TPB,0,l.stream>>>(l.n,l.idx(s),l.idx(t),l.f(env,b),l.f(msg),
        l.f(dout,b),l.f(dm),l.f(de,b));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void scatter(Tensor s, Tensor t, Opt c, Tensor dx, Opt dn, Tensor w, Tensor da, Tensor db, Opt dh) {
    Launch l(da);
    TORCH_CHECK(bool(c)==bool(dh));
    if (!l.n) return;
    scatter_kernel<<<l.blocks,TPB,0,l.stream>>>(l.n,l.idx(s),l.idx(t),c ? l.idx(*c) : nullptr,
        l.f(dx,(c?4:3)*l.n),dn ? l.f(*dn) : nullptr,l.f(w,D),l.f(da),
        l.f(db,db.numel()),dh ? l.f(*dh,dh->numel()) : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("normalize_", &normalize);
    m.def("attention", &attention);
    m.def("attention_grad", &attention_grad);
    m.def("refine", &refine);
    m.def("refine_grad", &refine_grad);
    m.def("scatter", &scatter);
}
