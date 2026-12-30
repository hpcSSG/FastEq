// Four-block MatRIS 4M. Internal operations for the paired periodic graph only.
// CUDA inputs use the official int64 d2u/u2d and int32 segment layout.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
namespace {
using T=at::Tensor;
constexpr int C=128, H=2*C;
constexpr int threads=128;

struct Graph {
    const int64_t *d2u, *first, *dst, *src, *z;
    const int *second, *ptr, *order;
};

__global__ void make_second(const int64_t *d2u, const int64_t *rep, int* second, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && rep[d2u[i]]!=i) second[d2u[i]]=i;
}

__device__ inline float silu(float x) { return x/(1.f+expf(-x)); }
__device__ inline float deriv(float x) {
    float s=1.f/(1.f+expf(-x));
    return s*(1.f+x*(1.f-s));
}
// A static offset in the first attention; thereafter two node projections,
// each evaluated once per atom. No feature or gradient crosses a time step.
template<bool Static>
__device__ inline float pre(const float* n,Graph g,int e,int c,int types,float x){
    int i=g.dst[e], j=g.src[e];
    if constexpr(Static) return x+n[(g.z[i]*types+g.z[j])*H+c];
    else return (x+n[i*2*H+c])+n[j*2*H+H+c];
}
template<bool Static,bool Score>
__global__ void project(const float* __restrict__ x, const float* __restrict__ n,
                        Graph g,int types,float* a,float* b,float* s,float* t) {
    int d=blockIdx.x, c=threadIdx.x, k=d*C+c;
    int u=g.d2u[d], j=u*(Score?4*C:H)+c;
    a[k]=silu(pre<Static>(n,g,d,c,types,x[j]));
    b[k]=silu(pre<Static>(n,g,d,c+C,types,x[j+C]));
    if constexpr(Score){ s[k]=x[j+2*C]; t[k]=x[j+3*C]; }
}
// One block owns both directions, no duplicate writes or atomic adds.
// Recompute two scalar preactivations instead of saving a [D,256] tensor.
template<bool Static,bool Score>
__global__ void vjp(const float* __restrict__ x,const float* __restrict__ n,Graph g,int types,
                    const float* a,const float* b,const float* s,const float* t,
                    float* __restrict__ dx,float* __restrict__ tmp){
    int u=blockIdx.x, c=threadIdx.x, lo=g.first[u], hi=g.second[u];
    int j=u*(Score?4*C:H)+c;
    float x0=x[j], x1=x[j+C];
    float p=a[lo*C+c]*deriv(pre<Static>(n,g,lo,c,types,x0));
    float q=b[lo*C+c]*deriv(pre<Static>(n,g,lo,c+C,types,x1));
    float r=a[hi*C+c]*deriv(pre<Static>(n,g,hi,c,types,x0));
    float z=b[hi*C+c]*deriv(pre<Static>(n,g,hi,c+C,types,x1));
    dx[j]=p+r;
    dx[j+C]=q+z;
    if constexpr (Score) {
        dx[j+2*C]=s[lo*C+c]+s[hi*C+c];
        dx[j+3*C]=t[lo*C+c]+t[hi*C+c];
    }
    if constexpr (!Static) {
        tmp[lo*H+c]=p; tmp[lo*H+C+c]=q;
        tmp[hi*H+c]=r; tmp[hi*H+C+c]=z;
    }
}
// Four warps per feature tile. Read the actual CSR ordering, including
// repeated neighbors, periodic self-images and both directions of each bond.
template<bool Weighted>
__global__ void rows(const float* __restrict__ data,const float* __restrict__ w,Graph g,
                     float* __restrict__ out) {
    int i=blockIdx.x, lane=threadIdx.x, wy=threadIdx.y;
    int c=blockIdx.y*32+lane;
    constexpr int K=Weighted?C:H;
    float x=0.f,y=0.f;
    for(int k=g.ptr[i]+wy;k<g.ptr[i+1];k+=4) {
        int e=g.order[k],u=g.d2u[e];
        if constexpr (Weighted) x=fmaf(data[e*C+c],w[u*C+c],x);
        else {
            int rev=e==g.first[u]?g.second[u]:int(g.first[u]);
            x+=data[e*H+c]; y+=data[rev*H+c];
        }
    }
    __shared__ float sums[2][4][32];
    sums[0][wy][lane]=x;
    if constexpr (!Weighted) sums[1][wy][lane]=y;
    __syncthreads();
    if(wy==0){
        int base=i*(Weighted?C:2*K)+c;
        out[base]=(sums[0][0][lane]+sums[0][1][lane])+(sums[0][2][lane]+sums[0][3][lane]);
        if constexpr (!Weighted)
            out[base+K]=(sums[1][0][lane]+sums[1][1][lane])+(sums[1][2][lane]+sums[1][3][lane]);
    }
}
__global__ void envelope_grad(const float *x,const float *w,const float *go, Graph g,
                              float *gx,float *gw) {
    int u=blockIdx.x,c=threadIdx.x,i=g.first[u],j=g.second[u];
    float a=go[g.dst[i]*C+c], b=go[g.dst[j]*C+c], v=w[u*C+c];
    gx[i*C+c]=a*v; gx[j*C+c]=b*v;
    gw[u*C+c]=a*x[i*C+c]+b*x[j*C+c];
}
// Fold the residual into the average. No intermediate zero / scatter buffer.
template<bool Back>
__global__ void average(const float *x,const float *w,const float *prev,Graph g,
                        float *y,float *dprev){
    int u=blockIdx.x,c=threadIdx.x;
    int i=g.first[u]*C+c, j=g.second[u]*C+c,k=u*C+c;
    if constexpr(Back) {
        y[i]=y[j]=.5f*x[k]; dprev[k]=x[k]*w[c];
    } else y[k]=fmaf(w[c],prev[k],.5f*(x[i]+x[j]));
}

using TT=at::TensorList;
const float* f(const T& x){return x.data_ptr<float>();}
float* ptr(T& x){return x.data_ptr<float>();}
Graph graph(TT m, const T& x){
    TORCH_CHECK(m.size()==8);
    for(const auto& v:m) TORCH_CHECK(v.device()==x.device() && v.is_contiguous());
    auto D=m[0].numel(), U=m[1].numel(), N=m[4].numel();
    TORCH_CHECK(D==2*U && D<4000000 && m[2].numel()==D && m[3].numel()==D &&
                m[5].numel()==U && m[6].numel()==N+1 && m[7].numel()==D && N>0);
    return {m[0].data_ptr<int64_t>(),m[1].data_ptr<int64_t>(),m[2].data_ptr<int64_t>(),
            m[3].data_ptr<int64_t>(),m[4].data_ptr<int64_t>(),m[5].data_ptr<int>(),
            m[6].data_ptr<int>(),m[7].data_ptr<int>()};
}
void check(const T& a,const T& ref,int64_t n){
    TORCH_CHECK(a.numel()==n && a.device()==ref.device() && a.is_contiguous() && a.scalar_type()==at::kFloat);
}
T prepare(const T& ids,const T& rep){
    c10::cuda::CUDAGuard guard(ids.device());
    TORCH_CHECK(rep.is_contiguous() && ids.is_contiguous() && ids.device()==rep.device()
                && ids.numel()==rep.numel()*2 && ids.numel()<4000000);
    auto t=at::empty({rep.numel()},rep.options().dtype(at::kInt));
    if(ids.numel()) make_second<<<(ids.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int64_t>(),rep.data_ptr<int64_t>(),t.data_ptr<int>(),ids.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return t;
}
std::vector<T> proj(const T& x,const T& n,TT m,TT grad){
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream();
    Graph g=graph(m,x);
    int D=m[0].numel(),U=m[1].numel(),N=m[4].numel();
    bool score=x.size(1)==4*C, stat=n.dim()==3;
    int types=n.size(0);
    check(x,x,U*(score?4*C:H));
    check(n,x,stat?types*types*H:N*2*H);
    TORCH_CHECK(!stat || (score && types==n.size(1)));
    if (grad.empty()){
        T a=at::empty({D,C},x.options()), b=at::empty_like(a);
        T s=score?at::empty_like(a):T(), t=score?at::empty_like(a):T();
        if (D) {
            #define PROJ(A,B) project<A,B><<<D,C,0,stream>>>(f(x),f(n),g,types,ptr(a),ptr(b),B?ptr(s):nullptr,B?ptr(t):nullptr)
            if (stat) PROJ(true,true);
            else if (score) PROJ(false,true);
            else PROJ(false,false);
            #undef PROJ
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if(score) return {a,b,s,t};
        return {a,b};
    }
    TORCH_CHECK(grad.size()==(score?4:2));
    for(auto& v:grad) check(v,x,D*C);
    T dx=at::empty_like(x), tmp=stat?T():at::empty({D,H},x.options());
    if (U) {
        #define VJP(A,B) vjp<A,B><<<U,C,0,stream>>>(f(x),f(n),g,types,f(grad[0]),f(grad[1]),B?f(grad[2]):nullptr,B?f(grad[3]):nullptr,ptr(dx),A?nullptr:ptr(tmp))
        if(stat) VJP(true,true);
        else if(score) VJP(false,true);
        else VJP(false,false);
        #undef VJP
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if(stat) return {dx};
    T dn=at::empty_like(n);
    rows<false><<<dim3(N,H/32),dim3(32,4),0,stream>>>(f(tmp),nullptr,g,ptr(dn));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx,dn};
}
std::vector<T> env(const T& x,const T& w,TT m,TT grad){
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream();
    Graph g=graph(m,x);
    int D=m[0].numel(),U=m[1].numel(),N=m[4].numel();
    check(x,x,D*C); check(w,x,U*C);
    if (grad.empty()){
        T y=at::empty({N,C},x.options());
        rows<true><<<dim3(N,C/32),dim3(32,4),0,stream>>>(f(x),f(w),g,ptr(y));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {y};
    }
    check(grad[0],x,N*C);
    T dx=at::empty_like(x),dw=at::empty_like(w);
    if(U) envelope_grad<<<U,C,0,stream>>>(f(x),f(w),f(grad[0]),g,ptr(dx),ptr(dw));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx,dw};
}
std::vector<T> avg(const T& x,const T& w,TT m,TT prev){
    c10::cuda::CUDAGuard guard(x.device());
    auto stream=at::cuda::getCurrentCUDAStream();
    Graph g=graph(m,x);
    int D=m[0].numel(),U=m[1].numel();
    check(x,x,(prev.empty()?U:D)*C); check(w,x,C);
    if (prev.empty()){
        T dx=at::empty({D,C},x.options()), dp=at::empty_like(x);
        if(U) average<true><<<U,C,0,stream>>>(f(x),f(w),nullptr,g,ptr(dx),ptr(dp));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dx,dp};
    }
    check(prev[0],x,U*C);
    T y=at::empty_like(prev[0]);
    if(U) average<false><<<U,C,0,stream>>>(f(x),f(w),f(prev[0]),g,ptr(y),nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y};
}
}
TORCH_LIBRARY(fasteq_matris_bonds, m) {
    m.def("prepare(Tensor d2u, Tensor rep) -> Tensor");
    m.def("proj(Tensor x, Tensor n, Tensor[] graph, Tensor[] grad) -> Tensor[]");
    m.def("env(Tensor x, Tensor w, Tensor[] graph, Tensor[] grad) -> Tensor[]");
    m.def("avg(Tensor x, Tensor w, Tensor[] graph, Tensor[] prev) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(fasteq_matris_bonds, CUDA, m) {
    m.impl("prepare", &prepare);
    m.impl("proj", &proj);
    m.impl("env", &env);
    m.impl("avg", &avg);
}
