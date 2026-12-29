// Experimental refinement forward. Two independent 128-wide FP32 GEMMs
// per CTA, one shared tile reused for two warp reductions and gating.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/device/gemm.h>

namespace {
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Warp = cutlass::gemm::GemmShape<32,32,8>;
using at::Tensor;

__device__ float sum(float x) {
    #pragma unroll
    for(int d=16; d; d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

template<int M>
struct Dual {
    using Block = cutlass::gemm::GemmShape<M,128,8>;
    using Gemm = cutlass::gemm::device::Gemm<float,Row,float,Col,float,Row,float,
        cutlass::arch::OpClassSimt, cutlass::arch::Sm80, Block, Warp,
        cutlass::gemm::GemmShape<1,1,1>>;
    using Mma = typename Gemm::GemmKernel::Mma;
    static constexpr int threads = Gemm::GemmKernel::kThreadCount;
};

template<int M>
__global__ void tail(int n, float *x, float *w, const float *bias, const float *cw,
        const float *cb, const float *gw, const float *gb, float eps, float *out,
        typename Dual<M>::Mma::IteratorA::Params pa, typename Dual<M>::Mma::IteratorB::Params pb) {
    using Mma = typename Dual<M>::Mma;
    constexpr int pitch=132, warps=Dual<M>::threads/32, rows=M/warps;
    __shared__ typename Mma::SharedStorage storage;
    __shared__ __align__(16) float buf[M*pitch];
    int tid=threadIdx.x, warp=tid/32, lane=tid%32, base=blockIdx.x*M;
    int r0=(warp%Mma::WarpCount::kM)*32, c0=(warp/Mma::WarpCount::kM)*32;
    int c=lane*4;
    float core[rows][4];
    #pragma unroll
    for (int branch=0; branch<2; branch++) {
        typename Mma::IteratorA a(pa,x+branch*n*128,{n,128},tid,{base,0});
        typename Mma::IteratorB b(pb,w+branch*128*128,{128,128},tid,{0,0});
        Mma mma(storage,tid,warp,lane);
        typename Mma::FragmentC acc;
        acc.clear();
        mma(16,acc,a,b,acc);
        typename Mma::Operator::IteratorC it({buf+r0*pitch+c0,Row(pitch)},lane);
        it.store(acc);
        __syncthreads();
        #pragma unroll
        for (int i=0; i<rows; ++i) {
            int r=warp+i*warps;
            if(base+r<n) {
                float v[4], mean=0.f, var=0.f;
                #pragma unroll
                for(int j=0;j<4;j++) {
                    v[j]=buf[r*pitch+c+j]+bias[branch*128+c+j];
                    mean+=v[j];
                }
                mean=sum(mean)/128.f;
                #pragma unroll
                for(int j=0;j<4;j++) {
                    v[j]-=mean;
                    var+=v[j]*v[j];
                }
                float inv=rsqrtf(sum(var)/128.f+eps);
                float y[4];
                #pragma unroll
                for(int j=0;j<4;j++) {
                    float t=v[j]*inv*(branch?gw:cw)[c+j]+(branch?gb:cb)[c+j];
                    float sig=__fdividef(1.f,1.f+__expf(-t));
                    if(!branch) core[i][j]=t*sig;
                    else y[j]=core[i][j]*sig;
                }
                if(branch) *reinterpret_cast<float4*>(out+(base+r)*128+c) =
                    make_float4(y[0],y[1],y[2],y[3]);
            }
        }
        __syncthreads();
    }
}

void run(int m, Tensor x, Tensor w, Tensor bias, Tensor cw, Tensor cb, Tensor gw, Tensor gb,
         float eps, Tensor out) {
    c10::cuda::CUDAGuard guard(x.device());
    for (auto &t : {x,w,bias,cw,cb,gw,gb,out}) {
        TORCH_CHECK(t.device()==x.device() && t.scalar_type()==at::kFloat && t.is_contiguous());
    }
    TORCH_CHECK(x.dim()==3 && x.size(0)==2 && x.size(2)==128 && x.size(1)<=INT_MAX/256);
    int n=x.size(1);
    TORCH_CHECK(w.sizes()==at::IntArrayRef({2,128,128}) && bias.numel()==256 &&
        cw.numel()==128 && cb.numel()==128 && gw.numel()==128 && gb.numel()==128 &&
        out.sizes()==at::IntArrayRef({n,128}) && uintptr_t(out.data_ptr())%16==0);
    TORCH_CHECK(m==32 || m==64);
    if(!n) return;
    auto launch=[&](auto tag){
        constexpr int M=decltype(tag)::value;
        using Mma=typename Dual<M>::Mma;
        tail<M><<<(n+M-1)/M,Dual<M>::threads,0,c10::cuda::getCurrentCUDAStream().stream()>>>(
            n,x.data_ptr<float>(),w.data_ptr<float>(),bias.data_ptr<float>(),
            cw.data_ptr<float>(),cb.data_ptr<float>(),gw.data_ptr<float>(),gb.data_ptr<float>(),
            eps,out.data_ptr<float>(),typename Mma::IteratorA::Params(Row(128)),
            typename Mma::IteratorB::Params(Col(128)));
    };
    if(m==32) launch(std::integral_constant<int,32>{});
    else launch(std::integral_constant<int,64>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
