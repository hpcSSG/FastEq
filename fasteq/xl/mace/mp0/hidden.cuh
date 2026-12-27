// MP-0 medium. One warp owns EDGES / WARPS edges across both networks.
// Compile with -DFE_HIDDEN_EDGES=16 -DFE_HIDDEN_THREADS=128, launch
// (ceil(n / FE_HIDDEN_EDGES), FE_HIDDEN_THREADS, 0). Skip n == 0.
#ifndef FE_HIDDEN_EDGES
#define FE_HIDDEN_EDGES 16
#endif
#ifndef FE_HIDDEN_THREADS
#define FE_HIDDEN_THREADS 128
#endif

namespace fe_hidden_detail {
constexpr int E = FE_HIDDEN_EDGES;
constexpr int T = FE_HIDDEN_THREADS;
constexpr int W = T / 32;
static_assert(T >= 32 && T <= 1024 && T % 32 == 0, "launch whole warps");
static_assert(E > 0 && E % W == 0 && E <= 64, "equal edge tiles per warp");
constexpr int R = E / W;

__device__ __forceinline__ void basis_pair(
    double r, double w, double pref, float &value, float &deriv) {
    if (r >= 6.) {
        value = deriv = 0.f;
        return;
    }
    r = fmax(r, 0.);
    const double x = r / 6., x2 = x*x, t = 1. - x;
    const double cut = t*t*t * (1. + 3.*x + x2 * (6. + 10.*x + 15.*x2));
    const double dcut = -17.5 * x2*x2 * t*t;
    const double theta = w * r;
    double y, dy;
    if (r < 1.e-6) {
        y = w * (1. - theta*theta/6.);
        dy = -r*w*w*w/3.;
    } else {
        double s, c;
        sincos(theta, &s, &c);
        const double ir = 1. / r;
        y = s * ir;
        dy = (w*c - y) * ir;
    }
    value = float(pref * cut * y);
    deriv = float(pref * (dcut*y + cut*dy));
}

// Every lane holds a tile of 2*R rows (primal, tangent) by two channels.
// The row is broadcast from shared memory; the two columns are contiguous
// across lanes. Each input channel k is accumulated in ascending order.
template<int K, bool LAST>
__device__ __forceinline__ void layer(
    const float *src, const float *__restrict__ weights, float scale,
    float2 *state, float *out, int begin, int n) {
    const int lane = int(threadIdx.x) & 31;
    float acc[2 * R][2] = {};
    #pragma unroll 8
    for (int k = 0; k < K; ++k) {
        float x[2 * R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            if (K == 64) {
                // Each shared-memory load broadcasts a value/tangent pair.
                const float2 pair = reinterpret_cast<const float2*>(src)[64*i + k];
                x[2*i] = pair.x;
                x[2*i+1] = pair.y;
            } else {
                x[2*i] = src[(2*i)*K + k];
                x[2*i+1] = src[(2*i+1)*K + k];
            }
        }
        const float w[2] = {weights[k*64 + lane], weights[k*64 + lane + 32]};
        // LARS_H_BEGIN
        #pragma unroll
        for (int i = 0; i < 2 * R; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                acc[i][j] = __fmaf_rn(x[i], w[j], acc[i][j]);
        }
        // LARS_H_END
    }
    // All old input rows must have been consumed before in-place writes.
    if (K == 64 && !LAST) __syncwarp();
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = lane + 32*j;
            const float a = acc[2*i][j], da = acc[2*i+1][j];
            const float sig = 1.f / (1.f + expf(-a));
            const float v = a * sig * scale;
            const float d = scale * da * sig * (1.f + a * (1.f - sig));
            if (LAST) {
                const int edge = begin + i;
                if (edge < n) {
                    const long long off = 64LL * edge + col;
                    out[off] = v;
                    out[off + 64LL*n] = d;
                }
            } else {
                state[64*i + col] = make_float2(v,d);
            }
        }
    }
    __syncwarp();
}
} // namespace fe_hidden_detail

extern "C" __global__ void fe_hidden(
    int n, const double *__restrict__ radius, const double *__restrict__ freq,
    double prefactor, const float *__restrict__ packed, float scale0,
    float scale1, float *__restrict__ out) {
    using namespace fe_hidden_detail;
    __shared__ float basis[E * 2 * 10];
    __shared__ float2 state[E * 64];
    const int base = int(blockIdx.x) * E;
    for (int idx = int(threadIdx.x); idx < E*10; idx += T) {
        const int row = idx / 10, j = idx % 10;
        const int edge = base + row;
        const int at = 20 * row + j;
        const double r = edge < n ? radius[edge] : 6.;
        basis_pair(r, freq[j], prefactor, basis[at], basis[at+10]);
    }
    __syncthreads();
    const int first = (int(threadIdx.x) >> 5) * R;
    const int begin = base + first;
    if (begin >= n) return;  // warp-uniform
    float2 *buf = state + 64*first;
    const float *hidden = reinterpret_cast<const float*>(buf);
    #pragma unroll 1
    for (int net = 0; net < 2; ++net) {
        const float *p = packed + net * 138 * 64;
        const float scale = net == 0 ? scale0 : scale1;
        float *dest = out + net * (128LL*n);
        layer<10,false>(basis + 20*first, p, scale, buf, dest, begin, n);
        layer<64,false>(hidden, p + 10*64, scale, buf, dest, begin, n);
        layer<64,true>(hidden, p + 74*64, scale, buf, dest, begin, n);
    }
}
