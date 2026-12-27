// MP-0 medium. Use the same FE_PM for the sorted R0 schedule and launch.
// grid = (ceil(n/FE_PM)+89, 1792/FE_PN, 2), block = (FE_PM*FE_PN/(FE_PTM*FE_PTN),).
// All float tensors are contiguous and 16-byte aligned. All indices are int32.
#ifndef FE_PM
#define FE_PM 64
#endif
#ifndef FE_PN
#define FE_PN 128
#endif
#ifndef FE_PTM
#define FE_PTM 8
#endif
#ifndef FE_PTN
#define FE_PTN 4
#endif

extern "C" __global__ void fe_project(
        int n, const float* __restrict__ z, const float* __restrict__ w0,
        const float* __restrict__ w1, const int* __restrict__ ids,
        const int* __restrict__ counts, const int* __restrict__ base,
        const int* __restrict__ beg, const int* __restrict__ kind,
        float* __restrict__ out0, float* __restrict__ out1) {
    constexpr int M = FE_PM, N = FE_PN, TM = FE_PTM, TN = FE_PTN;
    constexpr int X = N / TN, Y = M / TM, T = X * Y, V = TN / 4;
    static_assert((M == 32 || M == 64) && (N == 64 || N == 128),
                  "unsupported MP-0 block");
    static_assert((TM == 4 || TM == 8) && (TN == 4 || TN == 8),
                  "unsupported MP-0 microtile");
    static_assert(T >= 32 && T <= 1024 && T % 32 == 0, "invalid CTA size");
    __shared__ float4 a[M][16];
    __shared__ float4 b[64][N / 4];

    const int bx = blockIdx.x, plane = blockIdx.z;
    const bool r0 = blockIdx.y < 512 / N;
    const int col = int(blockIdx.y) * N - (r0 ? 0 : 512);
    const int stride = r0 ? 512 : 1280;
    int row0, valid;
    const float *w;
    if (r0) {
        const int s = kind[bx];
        if (s >= 89) return;
        const int offset = (bx - beg[s]) * M;
        valid = counts[s] - offset;
        row0 = base[s] + offset;
        w = w0 + s * (64 * 512);
    } else {
        row0 = bx * M;
        valid = n - row0;
        if (valid <= 0) return;
        w = w1;
    }

    // Load the complete K dimension. The R0 gather applies only to the
    // hidden activations. Swizzle the vector index for multi-row warps.
    const int tid = threadIdx.x, tx = tid % X, ty = tid / X;
    const float4* in = reinterpret_cast<const float4*>(z)
                     + (static_cast<long long>((r0 ? 0 : 2) + plane) * n) * 16;
    const float4* wt = reinterpret_cast<const float4*>(w + col);
    #pragma unroll
    for (int i = tid; i < M * 16; i += T) {
        const int row = i / 16, j = i % 16;
        const int edge = row < valid ? (r0 ? ids[row0 + row] : row0 + row) : 0;
        a[row][j ^ (row & 15)] = in[static_cast<long long>(edge) * 16 + j];
    }
    #pragma unroll
    for (int i = tid; i < 64 * (N / 4); i += T) {
        const int k = i / (N / 4), j = i % (N / 4);
        b[k][j] = wt[k * (stride / 4) + j];
    }
    __syncthreads();

    float acc[TM][TN] = {};
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        float left[TM], right[TN];
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            const float4 t = b[k][tx + v * X];
            right[4*v] = t.x;
            right[4*v+1] = t.y;
            right[4*v+2] = t.z;
            right[4*v+3] = t.w;
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int row = ty + m * Y;
            const float4 p = a[row][(k / 4) ^ (row & 15)];
            left[m] = (k % 4 == 0) ? p.x : (k % 4 == 1) ? p.y :
                      (k % 4 == 2) ? p.z : p.w;
        }
        // LARS_BEGIN
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                acc[m][j] = __fmaf_rn(left[m], right[j], acc[m][j]);
        }
        // LARS_END
    }
    float4* dest = reinterpret_cast<float4*>(r0 ? out0 : out1);
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const int row = ty + m * Y;
        if (row < valid) {
            const int edge = r0 ? ids[row0 + row] : row0 + row;
            const long long j = (static_cast<long long>(plane) * n + edge) * (stride / 4)
                              + col / 4 + tx;
            #pragma unroll
            for (int v = 0; v < V; ++v)
                dest[j + v * X] = make_float4(acc[m][4*v], acc[m][4*v+1],
                                               acc[m][4*v+2], acc[m][4*v+3]);
        }
    }
}
