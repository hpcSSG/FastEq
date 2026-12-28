// MP-0 R0 specialization. Included after xl_cuda_first.cuh in the native
// XL CUDA build. R1 uses the same WarpTile implementation in its NVRTC unit.
#pragma once
#include "conv_tile.cuh"
#include <stdexcept>

namespace xl_cuda {

using ReceiverTile = fasteq_mp0::WarpTile<0>;

inline bool r0_reverse_cache_enabled()
{
    const char* flag = std::getenv("XL_R0_REVERSE_CACHE");
    if (!flag || std::string_view(flag) == "1") return true;
    if (std::string_view(flag) == "0") return false;
    throw std::invalid_argument("XL_R0_REVERSE_CACHE must be 0 or 1.");
}

inline bool use_packed_r0(const R0Args& a, bool reverse)
{
    const char* pack = std::getenv("XL_R0_PACK");
    const char* tile = std::getenv("XL_R0_TILE");
    const char* deterministic = std::getenv("XL_DETERMINISTIC");
    const float* row = reverse ? a.output_adjoint : a.output;
    return (!pack || std::string_view(pack) != "0")
        && (!tile || std::string_view(tile) == "32")
        && (!deterministic || std::string_view(deterministic) == "0")
        && (!reverse || use_r0_tile(a))
        && a.packed_coefficients && a.packed_channels && row
        && a.active_type_count == 1 && !a.receiver_base
        && !a.workspace_edge_begin && !a.edge_begin && a.num_edges > 0
        && reinterpret_cast<std::uintptr_t>(a.packed_coefficients) % alignof(float4) == 0
        && reinterpret_cast<std::uintptr_t>(a.packed_channels) % alignof(int4) == 0
        && reinterpret_cast<std::uintptr_t>(row) % alignof(float4) == 0;
}

// Lanes 0..9, 10..19 and 20..31 cover l=1,2,3. Each lane also handles
// four consecutive scalar channels. A negative column denotes padding.
struct R0Columns {
    int first, count;
    int4 index;

    __device__ __forceinline__ R0Columns(const R0Args& a, int lane)
        : first(lane < 10 ? 1 : (lane < 20 ? 4 : 9)),
          count(lane < 10 ? 3 : (lane < 20 ? 5 : 7)),
          index(reinterpret_cast<const int4*>(a.packed_channels + 128)[lane]) {}

    __device__ __forceinline__ float4 gather(const float* row, int j) const
    {
        const float* q = row + (first + j) * 128;
        return make_float4(j < count && index.x >= 0 ? q[index.x] : 0.f,
                           j < count && index.y >= 0 ? q[index.y] : 0.f,
                           j < count && index.z >= 0 ? q[index.z] : 0.f,
                           j < count && index.w >= 0 ? q[index.w] : 0.f);
    }

    __device__ __forceinline__ void scatter(float* row, int j, float4 value) const
    {
        if (j >= count) return;
        float* q = row + (first + j) * 128;
        if (index.x >= 0) q[index.x] = value.x;
        if (index.y >= 0) q[index.y] = value.y;
        if (index.z >= 0) q[index.z] = value.z;
        if (index.w >= 0) q[index.w] = value.w;
    }
};

struct R0Stage {
    const float4* coeff[ReceiverTile::width];
    float alpha[ReceiverTile::width], y[ReceiverTile::width][17];

    __device__ __forceinline__ bool load(const R0Args& a, std::int64_t edge, int slot)
    {
        const double r = a.radius[edge];
        coeff[slot] = nullptr;
        if (!(r < a.cutoff)) return false;
        // Reuse the native FP64 interval/clipping rules. The compact table
        // has the same intervals and exactly half the coefficient pitch.
        const float* p = r0_interval(a, a.neigh_types[edge], r, alpha[slot]);
        const auto offset = (p - a.radial.coefficients) / 2;
        coeff[slot] = reinterpret_cast<const float4*>(a.packed_coefficients + offset);
        #pragma unroll
        for (int k = 0; k < 16; ++k) y[slot][k] = a.harmonics[16 * edge + k];
        return true;
    }
};

// One entry per lane, valid within this warp's tile. The coefficient base
// identifies both sender species and interval. Even on a hit each edge
// evaluates its own polynomial and angular factors.
struct R0SplineCache {
    const float4* last;
    float4 scalar[4], higher[4];

    __device__ __forceinline__ void reset() { last = nullptr; }

    __device__ __forceinline__ void load(const float4* base, int lane)
    {
        if (last == base) return;
        last = base;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4* p = base + k * ReceiverTile::pitch + lane;
            scalar[k] = p[0];
            higher[k] = p[ReceiverTile::width];
        }
    }
};

// Keep the original forward polynomial order so packing does not change
// the inputs of the nonlinear M0 contraction.
__device__ __forceinline__ float4 r0_value(const float4* p, float x, float xx, float xxx)
{
    const float4 a = p[0], b = p[1], c = p[2], d = p[3];
    return make_float4(a.x + b.x*x + c.x*xx + d.x*xxx,
                       a.y + b.y*x + c.y*xx + d.y*xxx,
                       a.z + b.z*x + c.z*xx + d.z*xxx,
                       a.w + b.w*x + c.w*xx + d.w*xxx);
}

__device__ __forceinline__ void r0_accumulate(float4& a, float4 v, float g)
{
    a.x = fmaf(v.x, g, a.x);
    a.y = fmaf(v.y, g, a.y);
    a.z = fmaf(v.z, g, a.z);
    a.w = fmaf(v.w, g, a.w);
}

static __global__ __launch_bounds__(ReceiverTile::threads)
void xl_r0_packed_forward(R0Args a)
{
    using Tile = ReceiverTile;
    const int lane = Tile::lane();
    const std::size_t n = static_cast<std::size_t>(blockIdx.x) * Tile::rows + Tile::row();
    if (n >= a.num_nodes) return;
    __shared__ R0Stage stages[Tile::rows];
    auto& s = stages[Tile::row()];
    const R0Columns cols(a, lane);
    float4 sums[8] = {};
    float* dst = a.output + n * 2048;
    auto* out = reinterpret_cast<float4*>(dst);
    // A0 can alias the previous evaluation's adjoints. Clear every skipped
    // column before scattering live columns, including on empty rows.
    #pragma unroll
    for (int m = 1; m < 16; ++m) out[m * 32 + lane] = make_float4(0, 0, 0, 0);
    __syncwarp();

    const std::int64_t first = a.first_neigh[n], end = first + a.num_neigh[n];
    for (auto start = first; start < end; ) {
        const int len = end - start < Tile::width ? static_cast<int>(end - start) : Tile::width;
        if (lane < len) s.load(a, start + lane, lane);
        __syncwarp();
        R0SplineCache cache;
        cache.reset();
        #pragma unroll 1
        for (int i = 0; i < len; ++i) {
            const float4* p = s.coeff[i];
            if (!p) continue;
            cache.load(p, lane);
            const float x = s.alpha[i], xx = x * x, xxx = xx * x;
            const float4 scalar = r0_value(cache.scalar, x, xx, xxx);
            const float4 higher = r0_value(cache.higher, x, xx, xxx);
            r0_accumulate(sums[0], scalar, s.y[i][0]);
            #pragma unroll
            for (int j = 0; j < 7; ++j)
                r0_accumulate(sums[1 + j], higher, s.y[i][cols.first + j]);
        }
        __syncwarp();
        start += len;
    }
    out[lane] = sums[0];
    #pragma unroll
    for (int j = 0; j < 7; ++j) cols.scatter(dst, j, sums[1 + j]);
}

struct R0ReverseStage : R0Stage {
    float grad[ReceiverTile::width][49];
    float unit[3][ReceiverTile::width], force[3][ReceiverTile::width];
};

template<bool Cache>
struct R0Reverse {
    const R0Args& a;
    int first;
    float4 scalar, adj[7];
    R0SplineCache cache;

    __device__ __forceinline__ R0Reverse(const R0Args& args, std::size_t n, int lane)
        : a(args)
    {
        const R0Columns cols(a, lane);
        const float* src = a.output_adjoint + n * 2048;
        first = cols.first;
        scalar = reinterpret_cast<const float4*>(src)[lane];
        #pragma unroll
        for (int j = 0; j < 7; ++j) adj[j] = cols.gather(src, j);
    }

    __device__ __forceinline__ void reset()
    {
        if constexpr (Cache) cache.reset();
    }

    __device__ __forceinline__ void prepare(R0ReverseStage& s, std::int64_t edge, int slot)
    {
        if (!s.load(a, edge, slot)) return;
        const float* xyz = static_cast<const float*>(a.coordinates) + edge * 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) s.unit[k][slot] = xyz[k];
        symmetrix::normalized_spherical_harmonic_gradients_from_direction<3,float,true>(
            xyz, static_cast<float>(a.radius[edge]), s.grad[slot]);
    }

    __device__ __forceinline__ void contract(R0ReverseStage& s, int i, int lane,
                                              float& fx, float& fy, float& fz)
    {
        const float4* p = s.coeff[i];
        if (!p) return;
        const float x = s.alpha[i];
        float4 v0, d0, v, d;
        if constexpr (Cache) {
            cache.load(p, lane);
            ReceiverTile::cubic<1>(cache.scalar, x, v0, d0);
            ReceiverTile::cubic<1>(cache.higher, x, v, d);
        } else {
            ReceiverTile::cubic(p + lane, x, v0, d0);
            ReceiverTile::cubic(p + ReceiverTile::width + lane, x, v, d);
        }
        float dr = r0_dot4(scalar, d0) * s.y[i][0];
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            const int k = first + j;
            dr = fmaf(r0_dot4(d, adj[j]), s.y[i][k], dr);
            const float angular = r0_dot4(v, adj[j]);
            fx = fmaf(angular, s.grad[i][k], fx);
            fy = fmaf(angular, s.grad[i][k + 16], fy);
            fz = fmaf(angular, s.grad[i][k + 32], fz);
        }
        fx = fmaf(dr, s.unit[0][i], fx);
        fy = fmaf(dr, s.unit[1][i], fy);
        fz = fmaf(dr, s.unit[2][i], fz);
    }

    __device__ __forceinline__ double* destination(
        R0ReverseStage& s, std::int64_t edge, int slot)
    {
        return s.coeff[slot] ? a.directed_forces + 3 * edge : nullptr;
    }
};

template<bool Cache>
static __global__ __launch_bounds__(ReceiverTile::threads)
void xl_r0_packed_reverse(R0Args a)
{
    using Tile = ReceiverTile;
    const std::int64_t n = static_cast<std::int64_t>(blockIdx.x) * Tile::rows + Tile::row();
    if (n >= a.num_nodes) return;
    const std::int64_t first = a.first_neigh[n], stop = first + a.num_neigh[n];
    const std::int64_t end = stop < a.num_edges ? stop : a.num_edges;
    if (first >= end) return;
    __shared__ R0ReverseStage stages[Tile::rows];
    R0Reverse<Cache> op(a, n, Tile::lane());
    Tile::reverse(op, stages[Tile::row()], first, end);
}

} // namespace xl_cuda
