// Self-contained NVRTC policy inserted after XL's direct harmonic helpers.
// Only the two scalar output paths of fixed-weight MP-0 use this policy.
namespace fasteq_mp0 {

using R1Tile = WarpTile<1>;
using R1Source = SymmetrixJitCudaR1SourceArgsV2;
using R1Edge = SymmetrixJitCudaR1EdgeArgsV2;

struct R1Stage {
    // Last derivative is at 2*16+3. Use a stride coprime to 32.
    float gradients[R1Tile::width][37];
    int edges[R1Tile::width], receivers[R1Tile::width], intervals[R1Tile::width];
    float alpha[R1Tile::width], unit[3][R1Tile::width];
    float4 harmonics[R1Tile::width];
    float force[3][R1Tile::width];
};

// Only one route runs per block. Reusing the same storage for unaligned
// inputs avoids reserving a second, 7 KiB tile on the common fast path.
struct R1ScalarStage {
    float force[3][4][R1Tile::width], gradients[R1Tile::width][37];
    int edges[R1Tile::width], receivers[R1Tile::width];
    int types[R1Tile::width], intervals[R1Tile::width];
    float alpha[R1Tile::width], unit[3][R1Tile::width];
};

union R1Workspace {
    R1Stage warp[R1Tile::rows];
    R1ScalarStage scalar;
};
static_assert(sizeof(R1Workspace) == sizeof(R1Stage) * R1Tile::rows,
              "Scalar fallback must fit in the vectorized tile");

struct R1Reverse {
    const R1Source& source;
    const R1Edge& edge;
    float4 h[4], accum[4];
    int previous;
    float4 a0, a1;

    __device__ __forceinline__ void reset() { previous = -1; }

    __device__ __forceinline__ void prepare(R1Stage& s, int scheduled, int lane)
    {
        const int i = source.source_edges[scheduled];
        if (!edge_is_active(source.cutoff, source.radius[i])) {
            s.receivers[lane] = -1;
            return;
        }
        s.edges[lane] = i;
        s.receivers[lane] = source.edge_receivers[i];
        const EvaluationPoint point = evaluation_point(source.radial, source.radius[i]);
        s.intervals[lane] = point.interval;
        s.alpha[lane] = point.x;
        const std::size_t off = static_cast<std::size_t>(i) * 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (edge.coordinates_are_unit && edge.coordinate_scalar_size == sizeof(float)) {
                s.unit[k][lane] = static_cast<const float*>(edge.xyz)[off + k];
            } else {
                const double x = static_cast<const double*>(edge.xyz)[off + k];
                s.unit[k][lane] = static_cast<float>(
                    edge.coordinates_are_unit ? x : x / edge.radius[i]);
            }
        }
        // Each edge keeps a physical stride of 16 floats even after pruning.
        s.harmonics[lane] = static_cast<const float4*>(edge.harmonics_values)[
            static_cast<std::size_t>(i) * 4];
        if (!edge.harmonics_gradients)
            direct_harmonic_gradients(edge.xyz, edge.coordinate_scalar_size,
                edge.coordinates_are_unit, off, edge.radius[i], s.gradients[lane], 4);
    }

    template<int K>
    static __device__ __forceinline__ float& component(float4& v)
    {
        return K == 0 ? v.x : K == 1 ? v.y : K == 2 ? v.z : v.w;
    }

    // Accumulate four channels before the single Cartesian projection.
    template<int K>
    __device__ __forceinline__ void channel(
        float4 y, float4 v0, float4 v1, float4 d0, float4 d1, float4& force)
    {
        const float a = component<K>(a1) * 0.57735026918962584f;
        const float b0 = component<K>(a0)*y.x, b1 = a*y.y, b2 = a*y.z, b3 = a*y.w;
        const float h0 = component<K>(h[0]), h1 = component<K>(h[1]);
        const float h2 = component<K>(h[2]), h3 = component<K>(h[3]);
        const float v = component<K>(v1);
        const float r1 = (h1*b1 + h3*b3) + h2*b2;
        component<K>(accum[0]) += component<K>(v0)*b0;
        component<K>(accum[1]) += v*b1;
        component<K>(accum[2]) += v*b2;
        component<K>(accum[3]) += v*b3;
        force.x += component<K>(d1)*r1 + component<K>(d0)*(h0*b0);
        force.y += a*(v*h1);
        force.z += a*(v*h2);
        force.w += a*(v*h3);
    }

    __device__ __forceinline__ void contract(
        R1Stage& s, int e, int lane, float& fx, float& fy, float& fz)
    {
        const int receiver = s.receivers[e];
        if (receiver < 0) return;
        if (receiver != previous) {
            // Two live rows, but the external output still has 40 rows.
            const auto* adj = static_cast<const float4*>(source.output_adjoint)
                + static_cast<std::size_t>(receiver) * (40 * R1Tile::width) + lane;
            a0 = adj[0];
            a1 = adj[R1Tile::width];
            previous = receiver;
        }
        const float4* p = static_cast<const float4*>(edge.radial.coefficients)
            + s.intervals[e] * (4 * R1Tile::pitch) + lane;
        const float x = s.alpha[e];
        float4 v0, v1, d0, d1;
        R1Tile::cubic(p, x, v0, d0);
        R1Tile::cubic(p + R1Tile::width, x, v1, d1);
        const float4 y = s.harmonics[e];
        float4 f = {};
        channel<0>(y, v0, v1, d0, d1, f);
        channel<1>(y, v0, v1, d0, d1, f);
        channel<2>(y, v0, v1, d0, d1, f);
        channel<3>(y, v0, v1, d0, d1, f);
        const float* g = edge.harmonics_gradients
            ? static_cast<const float*>(edge.harmonics_gradients)
                + static_cast<std::size_t>(s.edges[e]) * 48
            : s.gradients[e];
        fx += f.x*s.unit[0][e];
        fy += f.x*s.unit[1][e];
        fz += f.x*s.unit[2][e];
        fx += f.y*g[1];  fx += f.z*g[2];  fx += f.w*g[3];
        fy += f.y*g[17]; fy += f.z*g[18]; fy += f.w*g[19];
        fz += f.y*g[33]; fz += f.z*g[34]; fz += f.w*g[35];
    }

    __device__ __forceinline__ double* destination(R1Stage& s, int, int lane)
    {
        if (s.receivers[lane] < 0) return nullptr;
        return edge.directed_forces + static_cast<std::size_t>(s.edges[lane]) * 3;
    }
};

// The strides in this specialization preserve alignment. Branch once per
// launch, before any float4 dereference or non-uniform source iteration.
__device__ __forceinline__ bool r1_aligned(const R1Source& source, const R1Edge& edge)
{
    const std::size_t bits = reinterpret_cast<std::size_t>(edge.neighbor_features)
        | reinterpret_cast<std::size_t>(source.source_adjoint)
        | reinterpret_cast<std::size_t>(source.output_adjoint)
        | reinterpret_cast<std::size_t>(edge.radial.coefficients)
        | reinterpret_cast<std::size_t>(edge.harmonics_values);
    return (bits & (alignof(float4) - 1)) == 0;
}

__device__ __forceinline__ void r1_warp_reverse(
    const R1Source& source, const R1Edge& edge, R1Stage* stages)
{
    const auto* h = static_cast<const float4*>(edge.neighbor_features);
    auto* dh = static_cast<float4*>(source.source_adjoint);
    const int lane = R1Tile::lane(), row = R1Tile::row();
    for (std::int64_t n = static_cast<std::int64_t>(blockIdx.x)*R1Tile::rows + row;
         n < source.num_nodes; n += static_cast<std::int64_t>(gridDim.x)*R1Tile::rows) {
        const std::size_t base = static_cast<std::size_t>(n)*(4 * R1Tile::width) + lane;
        R1Reverse op{source, edge, {}, {}, -1, {}, {}};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            op.h[j] = h[base + j*R1Tile::width];
        R1Tile::reverse(op, stages[row], source.source_offsets[n], source.source_offsets[n + 1]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::size_t index = base + j*R1Tile::width;
            float4 prev = dh[index];
            prev.x += op.accum[j].x;
            prev.y += op.accum[j].y;
            prev.z += op.accum[j].z;
            prev.w += op.accum[j].w;
            dh[index] = prev;
        }
    }
}

} // namespace fasteq_mp0
