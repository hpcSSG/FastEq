// Frozen MatRIS input derivatives. Indices are trusted internal graph tensors.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cutlass/gemm/device/gemm.h>

namespace {
using at::Tensor;
using Row = cutlass::layout::RowMajor;
using Gemm = cutlass::gemm::device::Gemm<float,Row,float,Row,float,Row,float,
    cutlass::arch::OpClassSimt,cutlass::arch::Sm80,cutlass::gemm::GemmShape<64,128,8>,
    cutlass::gemm::GemmShape<32,32,8>,cutlass::gemm::GemmShape<1,1,1>>;
using Mma = Gemm::GemmKernel::Mma;

struct Dest {
    const float *z;
    const int64_t *src, *dst, *centers;
    float *db, *dh, *dz;
    template<bool Refine>
    __device__ void store(int i, int c, float grad) const {
        float v = z[i*256+c];
#ifdef FASTEQ_DERIVATIVE
        float d = grad*v;
#else
        float g = __fdividef(1.f,1.f+__expf(-v));
        float d = grad*g*(1.f+v*(1.f-g));
#endif
        dz[i*(Refine ? 256 : 512)+c] = d;
        atomicAdd(db+dst[i]*512+c,d);
        atomicAdd(db+src[i]*512+256+c,d);
        if constexpr (Refine) atomicAdd(dh+centers[i]*256+c,d);
    }
};

// Second linear input derivative, SiLU derivative, and accumulation of
// projected bond and atom gradients. First linear transposes run once per
// block after the last tile so duplicate indices share those projections.
template<bool Refine>
__global__ void linear_scatter(int n, float *dx, float *w, Dest out,
        Mma::IteratorA::Params pa, Mma::IteratorB::Params pb) {
    __shared__ Mma::SharedStorage storage;
    __shared__ __align__(16) float buf[64*132];
    int base=blockIdx.x*64, branch=blockIdx.y;
    int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    Mma::IteratorA a(pa,dx+branch*n*128,{n,128},tid,{base,0});
    Mma::IteratorB b(pb,w+branch*16384,{128,128},tid,{0,0});
    Mma mma(storage,tid,warp,lane);
    Mma::FragmentC acc;
    acc.clear();
    mma(16,acc,a,b,acc);
    Mma::Operator::IteratorC it({buf+(warp%2)*32*132+(warp/2)*32,Row(132)},lane);
    it.store(acc);
    __syncthreads();
    #pragma unroll
    for(int r=warp;r<64;r+=8) {
        if(base+r<n) {
            #pragma unroll
            for(int j=lane;j<128;j+=32)
                out.store<Refine>(base+r,branch*128+j,buf[r*132+j]);
        }
    }
}

__device__ float sum(float x) {
    #pragma unroll
    for(int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

// Each warp normalizes eight cached refinement rows, keeping both
// LayerNorm VJPs in shared memory for the two 8 x 128 x 128 products.
__global__ void gate_scatter(int n, const float *x, const float *w, const float *bias,
        const float *cw,const float *cb,const float *gw,const float *gb,
        const float *dy,float eps,Dest out) {
    __shared__ float work[4][2][8][128];
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int base=(blockIdx.x*4+warp)*8;
    if(base>=n) return;
    auto &dx=work[warp];
    #pragma unroll 1
    for(int r=0;r<8;r++) {
        int i=base+r;
        if(i>=n) {
            #pragma unroll
            for(int b=0;b<2;b++) {
                #pragma unroll
                for(int j=0;j<4;j++) dx[b][r][lane+j*32]=0;
            }
            continue;
        }
        float u[2][4], inv[2];
        #pragma unroll
        for(int b=0;b<2;b++) {
            float mu=0, var=0;
            #pragma unroll
            for(int j=0;j<4;j++) {
                int c=lane+j*32;
                u[b][j]=x[(b*n+i)*128+c]+bias[b*128+c];
                mu+=u[b][j];
            }
            mu=sum(mu)/128.f;
            #pragma unroll
            for(int j=0;j<4;j++) {
                u[b][j]-=mu;
                var+=u[b][j]*u[b][j];
            }
            inv[b]=rsqrtf(sum(var)/128.f+eps);
            #pragma unroll
            for(int j=0;j<4;j++) u[b][j]*=inv[b];
        }
        float g[2][4];
        #pragma unroll
        for(int j=0;j<4;j++) {
            int c=lane+j*32;
            float a=u[0][j]*cw[c]+cb[c], b=u[1][j]*gw[c]+gb[c];
            float s=__fdividef(1.f,1.f+__expf(-a)), t=__fdividef(1.f,1.f+__expf(-b));
            float grad=dy[i*128+c]*s*t;
            g[0][j]=grad*(1.f+a*(1.f-s))*cw[c];
            g[1][j]=grad*a*(1.f-t)*gw[c];
        }
        #pragma unroll
        for(int b=0;b<2;b++) {
            float m=0, p=0;
            #pragma unroll
            for(int j=0;j<4;j++) {m+=g[b][j]; p+=g[b][j]*u[b][j];}
            m=sum(m)/128.f; p=sum(p)/128.f;
            #pragma unroll
            for(int j=0;j<4;j++)
                dx[b][r][lane+j*32]=(g[b][j]-m-p*u[b][j])*inv[b];
        }
    }
    __syncwarp();
    #pragma unroll 1
    for(int b=0;b<2;b++) {
        float acc[8][4]={};
        #pragma unroll 8
        for(int k=0;k<128;k++) {
            float4 f=reinterpret_cast<const float4*>(w)[(b*128+k)*32+lane];
            #pragma unroll
            for(int r=0;r<8;r++) {
                float a=dx[b][r][k];
                acc[r][0]+=a*f.x; acc[r][1]+=a*f.y;
                acc[r][2]+=a*f.z; acc[r][3]+=a*f.w;
            }
        }
        #pragma unroll
        for(int r=0;r<8;r++) if(base+r<n) {
            #pragma unroll
            for(int j=0;j<4;j++)
                out.store<true>(base+r,b*128+lane*4+j,acc[r][j]);
        }
    }
}

void run(Tensor x, Tensor w, Tensor z, Tensor src, Tensor dst, Tensor centers,
         Tensor db, Tensor dh, Tensor dz, std::vector<Tensor> gate, float eps) {
    c10::cuda::CUDAGuard guard(x.device());
    auto check=[&](const Tensor &t){
        TORCH_CHECK(t.device()==x.device() && t.is_contiguous() && t.scalar_type()==at::kFloat);
    };
    for(auto &t:{x,w,z,db,dh,dz}) check(t);
    for(auto &t:{src,dst,centers})
        TORCH_CHECK(t.device()==x.device() && t.is_contiguous() && t.scalar_type()==at::kLong);
    TORCH_CHECK(src.numel()<=INT_MAX/512);
    int n=src.numel();
    bool refine=centers.numel()!=0;
    TORCH_CHECK(dst.numel()==n && x.sizes()==at::IntArrayRef({2,n,128}) &&
                z.sizes()==at::IntArrayRef({n,256}) && w.sizes()==at::IntArrayRef({2,128,128}) &&
                db.dim()==2 && db.size(1)==512 && dz.numel()==n*(refine?256:512));
    if(refine) TORCH_CHECK(centers.numel()==n && dh.dim()==2 && dh.size(1)==256);
    if(!n) return;
    Dest out{z.data_ptr<float>(),src.data_ptr<int64_t>(),dst.data_ptr<int64_t>(),
        centers.data_ptr<int64_t>(),db.data_ptr<float>(),dh.data_ptr<float>(),dz.data_ptr<float>()};
    auto stream=c10::cuda::getCurrentCUDAStream().stream();
    if(!gate.empty()) {
        TORCH_CHECK(refine && gate.size()==6 && uintptr_t(w.data_ptr())%16==0);
        for(int j=0;j<6;j++){
            check(gate[j]);
            TORCH_CHECK(gate[j].numel()==(j==0?256:(j==5?n*128:128)));
        }
        gate_scatter<<<(n+31)/32,128,0,stream>>>(n,x.data_ptr<float>(),w.data_ptr<float>(),
            gate[0].data_ptr<float>(),gate[1].data_ptr<float>(),gate[2].data_ptr<float>(),
            gate[3].data_ptr<float>(),gate[4].data_ptr<float>(),gate[5].data_ptr<float>(),eps,out);
    } else {
        auto launch=[&](auto r) {
            linear_scatter<decltype(r)::value><<<dim3((n+63)/64,2),256,0,stream>>>(
                n,x.data_ptr<float>(),w.data_ptr<float>(),out,
                Mma::IteratorA::Params(Row(128)),Mma::IteratorB::Params(Row(128)));
        };
        if(refine) launch(std::true_type{}); else launch(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
