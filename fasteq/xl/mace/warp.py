"""FastEq/XL R1 reverse specializations, FP32 and 128-thread CTAs.

Each CTA owns its edge interval whenever gridDim.y == 1. Other launches
preserve the atomic update across groups. All variants preserve accumulated
directed forces as well as the existing H1 gradient reduction.
"""
import re


def variants():
    return ["warp_xyz", "warp_late", "warp_unique", "warp_soa", "warp_late_unique"]


def _replace(src, before, after):
    if src.count(before) != 1:
        raise ValueError("Incompatible R1 source: " + before[:64])
    return src.replace(before, after, 1)


def _gradient_table(src, soa):
    """Stage the 35 coefficients only once per unique unsigned product."""
    start = src.index("    float d[pipeline_r1_grad_terms_padded];")
    end = src.index("\n}", start)
    rows = re.findall(r"d\[(\d+)\] = (-?)([0-9.eE+-]+f \* rinv \* s\[\d+\]);", src[start:end])
    if [int(i) for i, _, _ in rows] != list(range(35)):
        raise ValueError("Unexpected R1 derivative table")
    products = list(dict.fromkeys(expr for _, _, expr in rows))
    width = len(products)
    if soa:
        # Consecutive staging lanes write consecutive slots in each plane.
        stores = [
            f"    grad_terms[{i} * pipeline_r1_reverse_stage_tile] = {expr};"
            for i, expr in enumerate(products)
        ]
        src = _replace(
            src,
            "staged_grad_terms + slot * pipeline_r1_grad_terms_padded",
            "staged_grad_terms + slot",
        )
    else:
        # Retain the templated 128-bit store loop, with a shorter stride.
        width = (width + 3) // 4 * 4
        stores = ["    float d[pipeline_r1_grad_terms_padded] = {};"]
        stores.extend(f"    d[{i}] = {expr};" for i, expr in enumerate(products))
        stores.append(src[src.index("#pragma unroll", start) : end])
    src = src[:start] + "\n".join(stores) + src[end:]
    src = _replace(
        src, "pipeline_r1_grad_terms_padded = 36;", f"pipeline_r1_grad_terms_padded = {width};"
    )
    for i, sign, expr in rows:
        k = products.index(expr)
        addr = (
            f"{k} * pipeline_r1_reverse_stage_tile + slot"
            if soa
            else f"slot * pipeline_r1_grad_terms_padded + {k}"
        )
        src = _replace(
            src,
            f"staged_grad_terms[slot * pipeline_r1_grad_terms_padded + {i}]",
            f"({sign}staged_grad_terms[ {addr} ])",
        )
    return src


_REDUCE_XYZ = """
        // A warp produced one xyz vector per edge. Reduce the four vectors
        // into the existing force in contiguous component order.
        for (int t = threadIdx.x; t < 3*tile_count; t += 128) {
            const float delta = (staged.partial[0][t] + staged.partial[1][t])
                              + (staged.partial[2][t] + staged.partial[3][t]);
            float* dst = packet.directed_forces + 3LL*(tile_begin-packet.slab_edge_begin) + t;
            if (AllGroups) *dst += delta;
            else atomicAdd(dst, delta);
        }
"""

_REDUCE_LATE = """
        // The packed butterfly leaves the four sums at lanes 0,8,16,24
        // in the order radial,x,z,y. Project only once per edge.
        if (threadIdx.x < tile_count) {
            const int t = threadIdx.x;
            float total[4];
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const int j = 4*t+i;
                total[i] = (staged.partial[0][j]+staged.partial[1][j])
                         + (staged.partial[2][j]+staged.partial[3][j]);
            }
            const float x=staged_ux[t], y=staged_uy[t], z=staged_uz[t];
            const float a=total[0], gx=total[1], gy=total[3], gz=total[2];
            const float ug=x*gx+y*gy+z*gz;
            const float dx=-(a*x+gx-x*ug), dy=-(a*y+gy-y*ug), dz=-(a*z+gz-z*ug);
            float* dst = packet.directed_forces + 3LL*staged_edge[t];
            if (AllGroups) {
                dst[0]+=dx; dst[1]+=dy; dst[2]+=dz;
            } else {
                atomicAdd(dst,dx); atomicAdd(dst+1,dy); atomicAdd(dst+2,dz);
            }
        }
"""


def _tile_reduction(src, late):
    width = 4 if late else 3
    anchor = "struct __align__(16) PipelineR1Stage {"
    src = _replace(
        src, anchor, anchor + f"\n    float partial[4][{width} * pipeline_r1_reverse_stage_tile];"
    )
    if late:
        first = src.index("    const float A = __shfl_sync(~0u, c, 0);")
        end = src.index("\n}", first)
        src = src[:first] + "    if ((lane & 7) == 0) dst[lane >> 3] = c;" + src[end:]
    else:
        src = _replace(
            src, "atomicAdd(dst + lane, -(A*u + g - u*ug));", "dst[lane] = -(A*u + g - u*ug);"
        )
    src = _replace(
        src,
        "pipeline_r1_warp_force(packet.directed_forces + 3 * edge,",
        f"pipeline_r1_warp_force(staged.partial[threadIdx.x >> 5] + {width} * slot,",
    )
    first = src.index("pipeline_r1_warp_force(staged.partial")
    pos = src.index("__syncthreads();", first) + len("__syncthreads();")
    return (
        src[:pos]
        + (_REDUCE_LATE if late else _REDUCE_XYZ)
        + "        __syncthreads();"
        + src[pos:]
    )


def transform(src, name):
    if name not in variants() or "__launch_bounds__(128," not in src:
        raise ValueError("Unknown variant or unsupported block size")
    if name in ("warp_unique", "warp_soa", "warp_late_unique"):
        src = _gradient_table(src, name == "warp_soa")
    if name in ("warp_xyz", "warp_late", "warp_late_unique"):
        src = _tile_reduction(src, name != "warp_xyz")
    return src
