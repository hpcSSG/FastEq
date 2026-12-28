// Shared by the native R0 translation unit and the self-contained R1 NVRTC
// packet. Do not include headers here: NVRTC has no system include path.
#ifndef FASTEQ_MP0_CONV_TILE_CUH
#define FASTEQ_MP0_CONV_TILE_CUH

namespace fasteq_mp0 {

// Both specializations consume two float4 groups per lane. The full R1
// spline table retains its ten-path pitch even when only two paths are live.
template<int Layer>
struct WarpTile {
    static_assert(Layer == 0 || Layer == 1, "Only the MP-0 layers are supported");
    static constexpr int width = 32;
    static constexpr int rows = 4;
    static constexpr int threads = width * rows;
    static constexpr int pitch = (Layer == 0 ? 256 : 1280) / 4;
    // R1 overlaps two edge contractions. R0 keeps seven float4 adjoints live.
    static constexpr int edge_unroll = Layer == 1 ? 2 : 1;

    static __device__ __forceinline__ int lane() { return threadIdx.x % width; }
    static __device__ __forceinline__ int row() { return threadIdx.x / width; }

    static __device__ __forceinline__ void horner(
        float x, float c0, float c1, float c2, float c3, float& v, float& d)
    {
        const float p = __fmaf_rn(x, c3, c2);
        const float q = __fmaf_rn(x, p, c1);
        v = __fmaf_rn(x, q, c0);
        d = __fmaf_rn(x, __fmaf_rn(x, c3, p), q);
    }

    // The R0 register cache stores the four powers contiguously.
    template<int Stride = pitch>
    static __device__ __forceinline__ void cubic(
        const float4* p, float x, float4& v, float4& d)
    {
        const float4 a = p[0], b = p[Stride], c = p[2 * Stride], e = p[3 * Stride];
        horner(x, a.x, b.x, c.x, e.x, v.x, d.x);
        horner(x, a.y, b.y, c.y, e.y, v.y, d.y);
        horner(x, a.z, b.z, c.z, e.z, v.z, d.z);
        horner(x, a.w, b.w, c.w, e.w, v.w, d.w);
    }

    // Each warp owns one receiver (R0) or source (R1). A lane first
    // prepares one edge, all lanes contract a single edge at a time,
    // then the warp writes the tile back together. Only the policy knows
    // the edge ordering, cutoff mask and harmonic/adjoint layout.
    template<class Op, class Stage, class Index>
    static __device__ __forceinline__ void reverse(
        Op& op, Stage& s, Index first, Index end)
    {
        const int id = lane();
        for (Index origin = first; origin < end; ) {
            const int count = end - origin < width ? static_cast<int>(end - origin) : width;
            op.reset();
            if (id < count) op.prepare(s, origin + id, id);
            __syncwarp();

            #pragma unroll edge_unroll
            for (int e = 0; e < count; ++e) {
                float fx = 0, fy = 0, fz = 0;
                op.contract(s, e, id, fx, fy, fz);
                #pragma unroll
                for (int delta = width / 2; delta; delta >>= 1) {
                    fx += __shfl_down_sync(0xffffffffu, fx, delta);
                    fy += __shfl_down_sync(0xffffffffu, fy, delta);
                    fz += __shfl_down_sync(0xffffffffu, fz, delta);
                }
                if (id == 0) {
                    s.force[0][e] = fx;
                    s.force[1][e] = fy;
                    s.force[2][e] = fz;
                }
            }
            __syncwarp();
            if (id < count) {
                double* dst = op.destination(s, origin + id, id);
                if (dst) {
                    #pragma unroll
                    for (int k = 0; k < 3; ++k)
                        dst[k] -= static_cast<double>(s.force[k][id]);
                }
            }
            __syncwarp();
            origin += count;
        }
    }
};

} // namespace fasteq_mp0
#endif
