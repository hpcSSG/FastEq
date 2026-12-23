"""H100 FP32 profiles for XL staged R1 after the FastEq spline grouping pass.

Transform only the exact source pairs that were profiled. A new renderer,
unknown model, or different baseline keeps its existing kernels unchanged.
"""
from hashlib import sha256
import re

# Each profile is keyed by model, then (baseline, specialized) in forward,
# reverse order. The output digest guards the implementation of this pass.
_PROFILES = {
    "off": (
        (
            "0e1dd0127e80d0cd8425a9fde1585b1f13a5fd0a75c3f26abf366383b6d41e05",
            "0e1dd0127e80d0cd8425a9fde1585b1f13a5fd0a75c3f26abf366383b6d41e05",
        ),
        (
            "b39f4231d3c78d248346eb6e4ec4530e85c510bc0f2cfff676c8badcdb9552fd",
            "e2cb81df288097bc7cc0c649dfe7738e4cdd47fb88293478e16d7405f57dd685",
        ),
    ),
    "omat": (
        (
            "368308bcdf9c6052726b7672d3d568229b327ef969a3f8f890ffcbc1a2d4ec22",
            "33aa4984c25144e4b423c0c3322b050c7553b2e56f10f405b6c2727bded355d8",
        ),
        (
            "bebaad36b1322dd881adaf5633431d1eedff970180a3bf3165b9089f7f2f8b53",
            "ea8f736f58ab0da680ae986bfb2f3539af45a90f9ed69467238f8d575f6e7e51",
        ),
    ),
}


def _once(code, before, after):
    if code.count(before) != 1:
        raise ValueError("Unexpected R1 template near " + before[:48])
    return code.replace(before, after, 1)


def _joint(code, parallel):
    # b = c1 + c2*x + c3*x^2, g = c2 + 2*c3*x. d = b + x*g.
    # The two equivalent forms of g have different rounding/dependencies.
    start = code.index("__device__ __forceinline__ void pipeline_r1_cubic_static(")
    end = code.index("\n}", start)
    old = """    value = c0 + x * (c1 + x * (c2 + x * c3));
    derivative = c1 + x * (2.0f * c2 + x * 3.0f * c3);"""
    new = (
        """    const float a = __fmaf_rn(x, c3, c2);
    const float b = __fmaf_rn(x, a, c1);
    value = __fmaf_rn(x, b, c0);
    const float g = """
        + ("__fmaf_rn(2.0f*x, c3, c2);" if parallel else "__fmaf_rn(x, c3, a);")
        + """
    derivative = __fmaf_rn(x, g, b);"""
    )
    return code[:start] + _once(code[start:end], old, new) + code[end:]


def _off_reverse(code):
    # Four receiver-private stages per block. Each warp processes the same
    # channel range on a different receiver, permitting L1 coefficient reuse.
    code = _once(
        code,
        "float partial[4][4 * pipeline_r1_reverse_stage_tile];",
        "float partial[4 * pipeline_r1_reverse_stage_tile];",
    )
    code = _once(
        code,
        "__shared__ PipelineR1Stage staged;",
        """__shared__ PipelineR1Stage storage[4];
    PipelineR1Stage& staged = storage[threadIdx.x >> 5];""",
    )
    code = _once(
        code,
        """    const long long receiver = packet.row_begin
        + static_cast<long long>(blockIdx.x);
    const int channel = static_cast<int>(threadIdx.x);""",
        """    const long long stripe_warp=4LL*blockIdx.x+(threadIdx.x >> 5);
    const long long receiver=packet.row_begin+stripe_warp%gridDim.x;
    const int channel=32*(stripe_warp/gridDim.x)+(threadIdx.x & 31);""",
    )
    code = _once(code, "const int tx = threadIdx.x;", "const int tx = threadIdx.x & 31;")
    code = _once(code, "        const int warp = tx >> 5;\n", "")
    # Rank edges by low coefficient-row bits. Actual loads always use
    # the full row ID, and ties preserve the original lane order.
    code = _once(
        code,
        """        const unsigned peers=__match_any_sync(0xffffffffu,key);
        key=__ffs(peers)-1;""",
        "",
    )
    code = _once(code, "for (int j=0;j<5;++j)", "for (int j=0;j<10;++j)")
    code = _once(code, "staged.partial[threadIdx.x >> 5] + 4 * slot", "staged.partial + 4 * slot")
    a = code.index("        // The packed butterfly leaves")
    b = code.index("        __syncthreads();", a)
    # The edge projection is linear. Accumulate four projections atomically
    # because the four channel slices need not reside in the same block.
    code = (
        code[:a]
        + """        if (tx < tile_count) {
            const float4 g=*reinterpret_cast<const float4*>(staged.partial + 4*tx);
            const float x=staged_ux[tx], y=staged_uy[tx], z=staged_uz[tx];
            const float a=g.x, gx=g.y, gy=g.w, gz=g.z;
            const float ug=x*gx+y*gy+z*gz;
            const float dx=-(a*x+gx-x*ug), dy=-(a*y+gy-y*ug), dz=-(a*z+gz-z*ug);
            float* dst=packet.directed_forces+3LL*staged_edge[tx];
            atomicAdd(dst,dx);
            atomicAdd(dst+1,dy);
            atomicAdd(dst+2,dz);
        }
"""
        + code[b:]
    )
    return _joint(code.replace("__syncthreads();", "__syncwarp();"), parallel=True)


def _omat_reverse(code):
    # Bypass L1 for receiver adjoints and H1, leaving the coefficients
    # on the ordinary load path. This changes no sample indices.
    for var, count in (("h1", 4), ("packet.phi1_adj", 40)):
        pat = r"= (" + re.escape(var) + r"\[pipeline_r1_\w+(?:<\d+>)?\([^;\n]+\)\]);"
        code, n = re.subn(pat, r"= __ldcg(&\1);", code)
        if n != count:
            raise ValueError("Expected " + str(count) + " loads of " + var)
    return "// P0 cachehint: stream_nodes\n" + _joint(code, parallel=False)


def _omat_forward(code):
    # Permute complete 32-receiver windows, retaining the original grid
    # and channel slicing. Degree ties and partial windows keep their order.
    return _once(
        code,
        "const long long receiver = packet.row_begin + warp % gridDim.x;",
        """const unsigned logical = (unsigned)(warp % gridDim.x);

    unsigned chosen=logical;
    const unsigned origin=logical&~31u;
    if(origin+32<=gridDim.x && origin+32<=packet.row_count) {
        const unsigned l=threadIdx.x&31;
        const long long rr=packet.row_begin+origin+l;
        const int start=packet.receiver_offsets[rr];
        const int stop=packet.receiver_offsets[rr+1];
        unsigned key=stop-start;
        unsigned prior=(1u<<l)-1u;
        #pragma unroll
        for(int b=0;b<7;b++){
            const unsigned bit=0u-((key>>b)&1u);
            const unsigned ones=__ballot_sync(0xffffffffu,bit);
            prior=(prior&~ones)|((prior|~ones)&bit);
        }
        const unsigned match=__ballot_sync(0xffffffffu,__popc(prior)==(logical&31u));
        chosen=origin+__ffs(match)-1;
    }
    const long long receiver=packet.row_begin+chosen;""",
    )


def specialize_grouped(code, model):
    """Return a new {'forward': ..., 'reverse': ...} mapping, or the original."""
    profile = _PROFILES.get(model)
    if profile is None:
        return code
    keys = ("forward", "reverse")

    def hashes(pair):
        return tuple(sha256(pair[k].encode()).hexdigest() for k in keys)

    if hashes(code) != tuple(h[0] for h in profile):
        return code
    result = code.copy()
    if model == "off":
        result["reverse"] = _off_reverse(code["reverse"])
    elif model == "omat":
        result["forward"] = _omat_forward(code["forward"])
        result["reverse"] = _omat_reverse(code["reverse"])
    if hashes(result) != tuple(h[1] for h in profile):
        raise RuntimeError("Unexpected R1 specialization")
    return result
