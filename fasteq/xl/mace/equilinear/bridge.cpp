// Opt-in SGEMM adapter for one frozen FP32 Symmetrix XL 0.3.0 session.
// Load into a fresh benchmark process before XL. No system libraries are changed.
#include <cublas_v2.h>
#include <dlfcn.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include "eqlinear_backend_api.h"

using namespace fasteq::eqlinear;
using Gemm = decltype(&cublasSgemm_v2);
static Gemm vendor() {
    static auto fn = reinterpret_cast<Gemm>(
        dlsym(dlopen("libcublas.so.12",RTLD_NOW | RTLD_LOCAL), "cublasSgemm_v2"));
    return fn;
}

namespace {
constexpr int MAX_CALLS=64;
enum Phase { A0F, A1F, A1B, A0B, OTHER };
struct Plan {
    const EqLinearBackendApi *api=nullptr;
    void* object=nullptr;
    int impl=-1;
    bool dx=false;
    void clear() {
        if (object) (dx ? api->dgrad_destroy : api->forward_destroy)(object);
        object=nullptr;
        impl=-1;
    }
};
struct Slot {
    int trans, m, n, k;
    const float* w;
    float alpha;
    cudaStream_t stream;
    cublasHandle_t handle;
    int phase=OTHER;
    int twin=-1, partner=-1;
    Plan plans[8];
};
struct Session {
    Slot slots[MAX_CALLS]{};
    int count=0, pos=0, fail=0, active=0, selected[4]{}, hits[4]{};
    cudaEvent_t begin[4]{},end[4]{};
    cudaStream_t streams[4]{};
    float* scratch=nullptr;
    double errors[4][2]{};
    void clear() {
        for(int i=0;i<count;++i) for(auto &p:slots[i].plans) p.clear();
        if(scratch) cudaFree(scratch);
        for(int j=0;j<4;j++) if (begin[j]) {
            cudaEventDestroy(begin[j]);cudaEventDestroy(end[j]);
        }
        *this=Session{};
    }
};
thread_local Session s;
const EqLinearBackendApi* apis[2]{};
void compare(int ph,const float* a,const float* b,size_t elems,cudaStream_t stream) {
    std::vector<float> x(elems),y(elems);
    if(cudaMemcpyAsync(x.data(),a,4*elems,cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
       cudaMemcpyAsync(y.data(),b,4*elems,cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
       cudaStreamSynchronize(stream)!=cudaSuccess) {s.fail=31;return;}
    double d2=0,t2=0;
    for(size_t j=0;j<elems;++j){
        double d=double(x[j])-y[j];
        if(!std::isfinite(d)){s.fail=32;return;}
        d2+=d*d; t2+=double(y[j])*y[j];
        s.errors[ph][0]=std::max(s.errors[ph][0],std::abs(d));
    }
    s.errors[ph][1]=std::max(s.errors[ph][1],std::sqrt(d2/std::max(t2,1e-40)));
}
}

extern "C" int xl_init(const EqLinearBackendApi* fp, const EqLinearBackendApi* tf) {
    if(!vendor() || !fp || !tf || fp->abi_version!=kEqLinearAbiVersion ||
        tf->abi_version!=kEqLinearAbiVersion || fp->precision!=1 || tf->precision!=0) return -1;
    apis[0]=fp;apis[1]=tf;return 0;
}
extern "C" void xl_clear(){ s.clear(); }
extern "C" int xl_begin(int mode,int a,int b,int c,int d){
    if(s.active || mode<1 || mode>4) return -1;
    if(mode==1) s.clear();
    s.selected[0]=a;s.selected[1]=b;s.selected[2]=c;s.selected[3]=d;
    s.pos=0;s.fail=0;
    for(int j=0;j<4;++j) {
        if(s.selected[j]<0||s.selected[j]>7) return -2;
        s.hits[j]=0;s.errors[j][0]=s.errors[j][1]=0;
    }
    s.active=mode;
    return 0;
}
extern "C" int xl_stop() {
    int mode=s.active; s.active=0;
    if(mode==1) s.count=std::min(s.pos,MAX_CALLS);
    if(s.fail) return s.fail;
    return (s.pos==s.count && s.count>0) ? 0 : -1;
}
extern "C" int xl_count(){return s.count;}
extern "C" int xl_describe(int i, int* data,double* a) {
    if(i<0||i>=s.count)return -1;
    auto &t=s.slots[i];
    data[0]=t.trans;data[1]=t.m;data[2]=t.n;data[3]=t.k;
    data[4]=t.phase;data[5]=t.twin;
    for(int k=1;k<=7;++k)data[5+k]=t.plans[k].impl;
    *a=t.alpha; return 0;
}
// Verify all stage boundaries, path widths and true forward/dgrad pairings.
// Optional H1 products in between are left to XL.
extern "C" int xl_bind(int nodes,int types) {
    int r=4*types, q=s.count/2;
    if(types<1 || s.count%2 || q<r+4 || q>r+6)return 10;
    for(int g=0;g<4;++g){
        int sum=0;
        for(int t=0;t<types;++t){
            int i=g*types+t, j=s.count-r+i;
            auto &f=s.slots[i],&b=s.slots[j];
            if(f.m!=128||(f.k!=128&&f.k!=192)||b.m!=f.k||b.k!=128||f.trans||b.trans||
               f.n!=b.n||f.n!=(2*g+1)*s.slots[t].n) return 11;
            f.phase=A0F;b.phase=A0B;b.twin=i;f.partner=j;sum+=f.n;
        }
        if(sum!=nodes*(2*g+1)) return 12;
        int i=q-4+g,j=q+g;
        auto &f=s.slots[i],&b=s.slots[j];
        if(f.m!=128||f.k!=((g==0||g==3)?256:384)||b.m!=f.k||b.k!=128||
           f.n!=sum||b.n!=sum||f.trans||b.trans!=1||f.w!=b.w) return 13;
        f.phase=A1F;b.phase=A1B;b.twin=i;
    }
    for(int j=0;j<4;++j){
        if(cudaEventCreate(&s.begin[j])||cudaEventCreate(&s.end[j]))return 14;
    }
    for(int i=0;i<s.count;++i){
        auto &t=s.slots[i];
        if(t.phase==OTHER)continue;
        auto &stream=s.streams[t.phase];
        if(stream && stream!=t.stream) return 15;
        stream=t.stream;
    }
    return 0;
}
// 1/2: FP32/TF32x3, repeated 128-channel inputs. 3/4: one wide input.
// 6: split the A0 input across two equal paths for grouped TF32x3.
 // 7: use A0's opposite (pre-transposed) weight to exchange the run direction.
 // 5: use XL's pre-transposed A0 reverse weight via the FP32 forward kernel.
extern "C" int xl_prepare(int id, int phase) {
    if(id<1 || id>7 || (id>=6 && phase!=A0F && phase!=A0B) || phase<0 || phase>=4 || (id==5 && phase!=A0B))return 20;
    for(int i=0;i<s.count;++i) {
        auto &t=s.slots[i];
        if(t.phase!=phase)continue;
        auto &p=t.plans[id];
        if(p.object)continue;
        const bool dx=(id==7) ? phase==A0F : (t.twin>=0 && id!=5);
        const auto &f=dx?s.slots[id==7 ? t.partner : t.twin]:t;
        int P=id>=6 ? 2 : ((id>=3 || phase==A0F || phase==A0B) ? 1 : f.k/128);
        int dims[]={1,1,1};
        double coeff[]={t.alpha,t.alpha,t.alpha};
        EqLinearProblemC shape{t.n,P,f.k/P,P,f.m,1,dims,nullptr};
        auto api=apis[(id==2||id==4||id>=6)?1:0];
        EqLinearPlanInfo info{};
        int rc=(dx?api->dgrad_create:api->forward_create)(&shape,f.w,coeff,t.stream,&p.object,&info);
        if(rc || !p.object) {
            std::fprintf(stderr,"FastEq plan %d stage %d row %d: %d %s\n",id,phase,i,rc,api->status_string(rc));
            return 21;
        }
        p.impl=dx?info.dgrad_impl:info.forward_impl;
        p.dx=dx;p.api=api;
    }
    return 0;
}
extern "C" int xl_scratch(int enable){
    if(!enable){if(s.scratch)cudaFree(s.scratch); s.scratch=nullptr;return 0;}
    size_t n=0;
    for(int i=0;i<s.count;++i)n=std::max(n,size_t(s.slots[i].m)*s.slots[i].n);
    return s.scratch?0:int(cudaMalloc(&s.scratch,4*n));
}
extern "C" int xl_get(int* hits,double* diffs, float* timing) {
    for(int j=0;j<4;++j){
        hits[j]=s.hits[j];diffs[2*j]=s.errors[j][0];diffs[2*j+1]=s.errors[j][1];
        if(timing && cudaEventElapsedTime(&timing[j],s.begin[j],s.end[j]))return 33;
    }
    return 0;
}

extern "C" cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t ta,
        cublasOperation_t tb,int m,int n,int k,const float* alpha,const float* w,int lda,
        const float* x,int ldb,const float* beta,float* out,int ldc) {
    auto stock=[&](){return vendor()(handle,ta,tb,m,n,k,alpha,w,lda,x,ldb,beta,out,ldc);};
    if(!s.active || s.fail) return stock();
    const int i=s.pos++;
    if(i>=MAX_CALLS || (s.active!=1 && i>=s.count)) {s.fail=41;return stock();}
    auto &t=s.slots[i];
    cudaStream_t stream;
    cublasPointerMode_t mode;
    if(cublasGetStream(handle,&stream)!=CUBLAS_STATUS_SUCCESS||
       cublasGetPointerMode(handle,&mode)!=CUBLAS_STATUS_SUCCESS||mode!=CUBLAS_POINTER_MODE_HOST||
       tb!=CUBLAS_OP_N||lda!=(ta==CUBLAS_OP_N?m:k)||ldb!=k||ldc!=m||*beta!=0.f||n<=0) {
        s.fail=42; return stock();
    }
    if(s.active==1){
        t.trans=int(ta);t.m=m;t.n=n;t.k=k;t.w=w;t.alpha=*alpha;t.stream=stream;t.handle=handle;
        return stock();
    }
    if(t.trans!=int(ta)||t.m!=m||t.n!=n||t.k!=k||t.w!=w||t.alpha!=*alpha||
       t.stream!=stream||t.handle!=handle) {s.fail=43;return stock();}
    int ph=t.phase;
    if(ph==OTHER)return stock();
    bool timing=s.active==3;
    if(timing && (i==0||s.slots[i-1].phase!=ph))cudaEventRecord(s.begin[ph],stream);
    int id=s.selected[ph];
    cublasStatus_t result=CUBLAS_STATUS_SUCCESS;
    if(id==0)result=stock();
    else {
        auto &p=t.plans[id];
        if(!p.object){s.fail=44;return stock();}
        int rc=(p.dx?p.api->dgrad_run:p.api->forward_run)(p.object,x,out,stream);
        if(rc){s.fail=45;return stock();}
        ++s.hits[ph];
        if(s.active==4){
            if(!s.scratch){s.fail=46;return stock();}
            result=vendor()(handle,ta,tb,m,n,k,alpha,w,lda,x,ldb,beta,s.scratch,ldc);
            if(result==CUBLAS_STATUS_SUCCESS)compare(ph,out,s.scratch,size_t(m)*n,stream);
        }
    }
    if(timing && (i+1==s.count||s.slots[i+1].phase!=ph))cudaEventRecord(s.end[ph],stream);
    return result;
}
