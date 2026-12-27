// Per-species work list. Rebuilt on every call as XL can rebind an edge
// buffer without changing its address. No host copy or edge permutation.
namespace mp_route {
constexpr int S = 89;
__global__ void rank(int n, const int* species, int* work) {
    __shared__ int bins[S], offset[S];
    int t = threadIdx.x;
    if (t < S) bins[t] = 0;
    __syncthreads();
    int i = blockDim.x*blockIdx.x + t;
    int s = i < n ? species[i] : -1;
    int r = 0;
    if (unsigned(s) < S) r = atomicAdd(&bins[s], 1);
    __syncthreads();
    if (t < S && bins[t]) offset[t] = atomicAdd(work+t, bins[t]);
    __syncthreads();
    if (unsigned(s) < S) work[3*S+i] = offset[s]+r;
}

__global__ void prefix(int n, int ntiles, int* work) {
    __shared__ int prefix_sum[128], prefix_grid[128];
    int s = threadIdx.x, count = (s<S) ? work[s] : 0;
    int tiles=(count+FE_PM-1)/FE_PM;
    prefix_sum[s]=count;
    prefix_grid[s]=tiles;
    __syncthreads();
    #pragma unroll
    for(int k=1; k<128; k*=2) {
        int left = s>=k ? prefix_sum[s-k] : 0;
        int grid = s>=k ? prefix_grid[s-k] : 0;
        __syncthreads();
        prefix_sum[s]+=left;
        prefix_grid[s]+=grid;
        __syncthreads();
    }
    if (s<S && blockIdx.x==0) {
        int b = prefix_grid[s] - tiles;
        work[S+s]=prefix_sum[s]-count;
        work[2*S+s]=b;
    }
    // One CTA per group of tiles. Upper bound includes partial species tiles.
    int i = blockIdx.x*128 + s;
    if(i<ntiles) {
        int lo=0, hi=S;
        #pragma unroll
        for(int b=0;b<7;++b) {
            int mid=(lo+hi)/2;
            if(lo<hi) {
                if(prefix_grid[mid]<=i) lo=mid+1;
                else hi=mid;
            }
        }
        work[3*S+2*n+i]=lo;
    }
}

__global__ void scatter(int n, const int* species, int* work) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    int s=species[i];
    if(unsigned(s)<S) {
        int idx=work[S+s]+work[3*S+i];
        work[3*S+n+idx]=i;
    }
}
}  // namespace mp_route

extern "C" int fe_run(cudaStream_t stream, int n, const double* radius, const int* species,
                       const double* freq, double prefactor, const float* packed,
                       float scale0, float scale1, const float* w0, const float* w1,
                       int* work, float* h, float* out0, float* out1) {
    constexpr int S = mp_route::S;
    if(n<=0) return cudaErrorInvalidValue;
    const int rows=(n+FE_PM-1)/FE_PM+S;
    auto err=cudaMemsetAsync(work,0,S*sizeof(int),stream);
    if (err!=cudaSuccess) return err;
    mp_route::rank<<<(n+511)/512,512,0,stream>>>(n,species,work);
    mp_route::prefix<<<(rows+127)/128,128,0,stream>>>(n,rows,work);
    mp_route::scatter<<<(n+255)/256,256,0,stream>>>(n,species,work);
    fe_hidden<<<(n+FE_HIDDEN_EDGES-1)/FE_HIDDEN_EDGES,FE_HIDDEN_THREADS,0,stream>>>(
        n,radius,freq,prefactor,packed,scale0,scale1,h);
    constexpr int threads=FE_PM*FE_PN/(FE_PTM*FE_PTN);
    fe_project<<<dim3(rows,1792/FE_PN,2),threads,0,stream>>>(
        n,h,w0,w1,work+3*S+n,work,work+S,work+2*S,work+3*S+2*n,out0,out1);
    return cudaGetLastError();
}

// Exact repeats within one dispatch only. A block copies a whole edge,
// both tangents included. Use 128 threads so every load and store is a
// coalesced float4, including the tail of the 1280-channel output.
__global__ void fe_expand_kernel(int n, int unique, const long long* inverse,
                                 const float4* __restrict__ v0, const float4* __restrict__ v1,
                                 float4* __restrict__ y0, float4* __restrict__ y1) {
    const long long row = blockIdx.x;
    const long long src = inverse[row], col = threadIdx.x;
    #pragma unroll
    for (int p=0; p<2; ++p) {
        const long long s=src+static_cast<long long>(p)*unique;
        const long long d=row+static_cast<long long>(p)*n;
        y0[d*128+col] = v0[s*128+col];
        y1[d*320+col] = v1[s*320+col];
        y1[d*320+col+128] = v1[s*320+col+128];
        if (col<64) y1[d*320+col+256] = v1[s*320+col+256];
    }
}

extern "C" int fe_expand(cudaStream_t stream, int n, int unique, const long long* inverse,
                         const float4* v0, const float4* v1, float4* y0, float4* y1) {
    fe_expand_kernel<<<n,128,0,stream>>>(n,unique,inverse,v0,v1,y0,y1);
    return cudaGetLastError();
}
