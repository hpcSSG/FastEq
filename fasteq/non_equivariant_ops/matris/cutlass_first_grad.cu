// A single output block covers all 128 channels, so each entry of dZ is
// computed exactly once. The CUTLASS A iterator also reduces projected
// atom/bond gradients before the smaller shared transposed projections.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/device/gemm.h>

namespace {
using Row = cutlass::layout::RowMajor;
using Gemm = cutlass::gemm::device::Gemm<float,Row,float,Row,float,Row,float,
    cutlass::arch::OpClassSimt,cutlass::arch::Sm80,cutlass::gemm::GemmShape<64,128,8>,
    cutlass::gemm::GemmShape<32,32,8>,cutlass::gemm::GemmShape<1,1,1>>;
using Base = Gemm::GemmKernel::Mma;
struct Input {
    using Element = float;
    using Fragment = Base::IteratorA::Fragment;
    static_assert(Fragment::kElements==2 && Gemm::GemmKernel::kThreadCount==256);
    const float *grad, *z;
    const int64_t *s, *t, *c;
    float *db, *dh;
    int n, offset;
    __device__ void clear_mask(bool disable=true) { if(disable) offset=256; }
    __device__ Input &operator++() { offset+=8; return *this; }
    __device__ void load(Fragment &f) const {
        int j=offset+threadIdx.x%8;
        #pragma unroll
        for(int k=0;k<2;k++){
            int i=blockIdx.x*64+threadIdx.x/8+k*32;
            float dz=0;
            if(j<256 && i<n){
                float a=z[i*256+j];
                float g=__fdividef(1.f,1.f+__expf(-a));
                dz=grad[((j/128)*n+i)*128+j%128]*g*(1+a*(1-g));
                atomicAdd(db+512*t[i]+j,dz);
                atomicAdd(db+512*s[i]+256+j,dz);
                atomicAdd(dh+256*c[i]+j,dz);
            }
            f[k]=dz;
        }
    }
};
using Mma = cutlass::gemm::threadblock::MmaPipelined<Base::Shape,Input,Base::SmemIteratorA,
    Base::IteratorB,Base::SmemIteratorB,float,Row,Base::Policy>;

__global__ void first_grad(Input a,float *w,float *out,Mma::IteratorB::Params pb) {
    __shared__ Mma::SharedStorage storage;
    __shared__ __align__(16) float buf[64*132];
    int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    Mma::IteratorB b(pb,w,{256,128},tid,{0,0});
    Mma mma(storage,tid,warp,lane);
    Mma::FragmentC acc;
    acc.clear();
    mma(32,acc,a,b,acc);
    Mma::Operator::IteratorC it({buf+(warp%2)*32*132+(warp/2)*32,Row(132)},lane);
    it.store(acc);
    __syncthreads();
    for(int r=warp;r<64;r+=8){
        int i=blockIdx.x*64+r;
        if(i<a.n) reinterpret_cast<float4*>(out+i*128)[lane]=reinterpret_cast<float4*>(buf+r*132)[lane];
    }
}
using at::Tensor;
void run(Tensor grad, Tensor z, Tensor w, Tensor src, Tensor dst, Tensor centers,
         Tensor db, Tensor dh, Tensor out) {
    c10::cuda::CUDAGuard guard(z.device());
    for(auto &t:{z,w,db,dh,out,grad})
        TORCH_CHECK(t.device()==z.device() && t.is_contiguous() && t.scalar_type()==at::kFloat);
    for(auto &t:{src,dst,centers})
        TORCH_CHECK(t.device()==z.device() && t.is_contiguous() &&
                    t.scalar_type()==at::kLong && t.numel()==src.numel());
    TORCH_CHECK(src.numel()<=INT_MAX/256);
    int n=src.numel();
    TORCH_CHECK(grad.sizes()==at::IntArrayRef({2,n,128}) && z.numel()==n*256 &&
                w.sizes()==at::IntArrayRef({256,128}) && db.dim()==2 && db.size(1)==512 &&
                dh.dim()==2 && dh.size(1)==256 && out.numel()==n*128 && uintptr_t(out.data_ptr())%16==0);
    if(!n) return;
    Input a{grad.data_ptr<float>(),z.data_ptr<float>(),src.data_ptr<int64_t>(),
            dst.data_ptr<int64_t>(),centers.data_ptr<int64_t>(),
            db.data_ptr<float>(),dh.data_ptr<float>(),n,0};
    first_grad<<<(n+63)/64,256,0,c10::cuda::getCurrentCUDAStream().stream()>>>(
        a,w.data_ptr<float>(),out.data_ptr<float>(),Mma::IteratorB::Params(Row(128)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
