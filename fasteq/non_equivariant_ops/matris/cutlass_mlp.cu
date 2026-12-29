// FP32 MatRIS first projection. The epilogue consumes SIMT accumulators
// directly and writes the branch-major BMM input, including partial tiles.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/device/gemm.h>

namespace {
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<64,128,8>;
using Warp = cutlass::gemm::GemmShape<32,32,8>;
using Gemm = cutlass::gemm::device::Gemm<float,Row,float,Col,float,Row,float,
    cutlass::arch::OpClassSimt, cutlass::arch::Sm80, Block, Warp,
    cutlass::gemm::GemmShape<1,1,1>>;
using Mma = Gemm::GemmKernel::Mma;
static_assert(Block::kN==128 && 128 % Block::kK == 0);

__device__ float4 read4(const float *ptr) {
    return *reinterpret_cast<const float4 *>(ptr);
}
__device__ void write4(float *ptr, float4 x) {
    *reinterpret_cast<float4 *>(ptr) = x;
}
__device__ float4 plus4(float4 x, float4 y) {
    return {x.x+y.x, x.y+y.y, x.z+y.z, x.w+y.w};
}
__device__ float silu(float x) { return __fdividef(x, 1.f+__expf(-x)); }
#ifdef FASTEQ_DERIVATIVE
__device__ float silu_derivative(float x, float &d) {
    float s = __fdividef(1.f, 1.f + __expf(-x));
    d = s * (1.f + x * (1.f - s));
    return x * s;
}
#endif

template<bool Refine, bool Save>
__global__ void mlp(int n, float *angles, float *weight, const float *bonds,
    const float *atoms, const float *bias, const int64_t *src, const int64_t *dst,
    const int64_t *centers, float *hidden, float *pre,
    Mma::IteratorA::Params pa, Mma::IteratorB::Params pb) {
    __shared__ Mma::SharedStorage storage;
    int base = blockIdx.x * Block::kM;
    int branch = blockIdx.y;
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    Mma::IteratorA a(pa, angles, {n,128}, tid, {base,0});
    Mma::IteratorB b(pb, weight, {128,256}, tid, {0,branch*128});
    Mma mma(storage, tid, warp, lane);
    Mma::FragmentC acc;
    acc.clear();
    mma(128 / Block::kK, acc, a, b, acc);

    // Stage the accumulator tile on chip. Padding the pitch by one
    // float4 spreads accesses to consecutive rows across shared banks.
    constexpr int pitch = 132;
    __shared__ __align__(16) float buf[Block::kM*pitch];
    int r0 = (warp % Mma::WarpCount::kM)*Warp::kM;
    int c0 = (warp / Mma::WarpCount::kM)*Warp::kN;
    Mma::Operator::IteratorC it({buf+r0*pitch+c0, Row(pitch)}, lane);
    it.store(acc);
    __syncthreads();

    // Each warp now owns one whole angle per iteration. Lanes read
    // consecutive float4 vectors from the same source and target bonds.
    int c = lane*4;
    int q = branch*128+c;
    float4 bias4 = read4(bias+q);
    #pragma unroll
    for (int i=warp; i<Block::kM; i+=Gemm::GemmKernel::kThreadCount/32) {
        int r = base+i;
        if (r<n) {
            float4 v = read4(buf+i*pitch+c);
            if constexpr (Refine) v = plus4(v, read4(atoms+centers[r]*256+q));
            v = plus4(v, read4(bonds+dst[r]*512+q));
            v = plus4(v, read4(bonds+src[r]*512+256+q));
            v = plus4(v, bias4);
#ifdef FASTEQ_DERIVATIVE
            float4 d;
            float4 y = {silu_derivative(v.x,d.x), silu_derivative(v.y,d.y),
                        silu_derivative(v.z,d.z), silu_derivative(v.w,d.w)};
            if constexpr (Save) write4(pre+r*256+q, d);
            write4(hidden+(branch*n+r)*128+c, y);
#else
            if constexpr (Save) write4(pre+r*256+q, v);
            write4(hidden+(branch*n+r)*128+c,
                   {silu(v.x),silu(v.y),silu(v.z),silu(v.w)});
#endif
        }
    }
}

using at::Tensor;
void run(Tensor a, Tensor w, Tensor b, Tensor h, Tensor bias, Tensor s,
         Tensor t, Tensor centers, Tensor hidden, Tensor pre) {
    c10::cuda::CUDAGuard guard(a.device());
    for (auto &x : {a,w,b,h,bias,hidden,pre}) {
        TORCH_CHECK(x.device()==a.device() && x.is_contiguous() &&
            x.scalar_type()==at::kFloat && uintptr_t(x.data_ptr())%16==0,
            "Expected aligned contiguous CUDA FP32");
    }
    TORCH_CHECK(a.dim()==2 && a.size(1)==128 && a.size(0)<=INT_MAX/256);
    int n = a.size(0);
    bool refine = centers.numel()!=0, save = pre.numel()!=0;
    for (auto &x : {s,t,centers}) {
        TORCH_CHECK(x.device()==a.device() && x.is_contiguous() && x.scalar_type()==at::kLong);
    }
    TORCH_CHECK(s.numel()==n && t.numel()==n && (!refine || centers.numel()==n)
        && w.sizes()==at::IntArrayRef({256,128}) && b.dim()==2 && b.size(1)==512
        && (!refine || (h.dim()==2 && h.size(1)==256)) && bias.numel()==256
        && hidden.sizes()==at::IntArrayRef({2,n,128}) && (!save || pre.numel()==n*256));
    if (!n) return;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto launch = [&](auto refine_tag, auto save_tag) {
        mlp<decltype(refine_tag)::value,decltype(save_tag)::value>
            <<<dim3((n+Block::kM-1)/Block::kM,2),Gemm::GemmKernel::kThreadCount,0,stream>>>(
            n, a.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), h.data_ptr<float>(),
            bias.data_ptr<float>(), s.data_ptr<int64_t>(), t.data_ptr<int64_t>(),
            centers.data_ptr<int64_t>(), hidden.data_ptr<float>(), pre.data_ptr<float>(),
            Mma::IteratorA::Params(Row(128)), Mma::IteratorB::Params(Col(128)));
    };
    if (refine) {
        if (save) launch(std::true_type{},std::true_type{});
        else launch(std::true_type{},std::false_type{});
    } else {
        if (save) launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
