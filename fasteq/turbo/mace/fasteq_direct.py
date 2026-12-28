"""Render the measured MP-0 FP32 Horner schedule into XL's direct R1 module.

The permutations describe FastEq's frozen H100 LARS forward placement and
grouped reverse for the 86-term R1 topology. Extract coefficients from XL at
build time. This keeps model exports, staged modules, and the Python scheduler
out of the isolated inference process.
"""

import hashlib
import os
from dataclasses import replace
from itertools import groupby
from pathlib import Path
import re

REV = "4ac2b55e4c6165bbcc7d68d20b0d4b50fa2d183c"
NATIVE_SHA = "98aca97cf5e5a6d1a0006b9fdcd4670bc8ccf64f5220b8614260c6f0c138aa24"
HORNER_SHA = "3a136b950fd9e34197fec5aa45d9315a87983eefc2119aa8ba4167d8df5d0f95"

TILED_SHA = "5e92f5e3560d55040739797ead42af1343cf9fa7f9bfc74a4a5ceb4273f5c532"
PRUNED_HORNER_SHA = "6c863180a21d0807e55acf53a9b1c349b390b7db0d844a51d2009132dfd94464"
PRUNED_TILED_SHA = "39fd0a94f8a33815bc69aff8f1c1b5b76530c1bf751e4ca1bb15c202a773dee7"
PRUNED_WARP_SHA = "2279c377af4f2b8a700934027e3427a941084db9a5683a07e89d3859f4fca04a"

# Positions in the direct renderer's accumulation order. The input digest
# guards both permutations and all register lifetimes.
# fmt: off
FORWARD = (
    0,62,60,63,61,59,58,64,45,51,41,48,55,52,38,57,56,37,42,49,46,53,
    39,43,40,44,47,50,54,7,9,8,81,84,82,85,83,68,65,69,66,67,11,19,10,
    20,77,79,78,80,18,17,74,14,75,76,15,16,70,71,13,12,73,72,21,22,23,
    24,25,33,35,34,36,26,29,28,27,30,31,32,1,2,3,4,5,6,
)
REVERSE = (
    52,51,45,55,41,48,38,57,49,43,42,39,53,46,37,56,54,40,50,44,47,64,
    63,62,61,60,59,58,11,20,16,18,19,14,10,12,13,17,15,84,85,76,69,68,
    80,79,73,65,66,82,81,74,71,70,77,78,72,83,75,67,25,24,23,22,21,26,
    27,30,33,35,36,32,29,31,34,28,1,3,2,6,5,4,9,8,7,0,
)
# fmt: on
RADIAL = (None, 1, 1, 3, 10, 1, 1, 3, 3, 1)
HARMONIC = (1, 7, 6, 3, 8, 4, 17, 13, 3, 9, 8, 5, 7, 4, 6, 10)
SOURCE = (2, 16, 9, 11)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def require(flag, why):
    if not flag:
        raise ValueError("FastEq-XL direct R1: " + why)


def cg_terms(src):
    products = {
        int(i): (int(p), int(h), int(x))
        for i, p, h, x in re.findall(
            r"const Scalar product_(\d+) = radial_(\d+)\s*\* [^\n]*\[edge_offset \+ (\d+)\]"
            r"\s*\* [^\n]*\[\(source_offset \+ (\d+)\) \* 128 \+ channel\]",
            src,
        )
    }
    terms = []
    for out, v, i in re.findall(r"value_(\d+) \+= Scalar\(([^)]+)\) \* product_(\d+);", src):
        coeff = (v if abs(float(v)) == 1 else format(float(v), ".17g")) + "f"
        terms.append((int(out), *products[int(i)], coeff))
    require(len(terms) == 86, "unexpected direct CG layout")
    return terms


def forward(terms, *, prune=False):
    # The two scalar paths need no register reuse across different outputs.
    lines = [] if prune else [f"float fe_r{i};" for i in range(18)]
    regs = {}

    def bind(expr, slot):
        if prune or slot is None:
            return expr
        if expr not in regs:
            regs[expr] = f"fe_r{slot}"
            lines.append(f"{regs[expr]} = {expr};")
        return regs[expr]

    for i in FORWARD:
        out, p, h, x, coeff = terms[i]
        if prune and out >= 2:
            continue
        radial = bind(f"radial_value[{p}]", RADIAL[p])
        node = bind(f"source_{x}", SOURCE[x])
        harmonic = bind(f"edge_harmonics[{h}]", HARMONIC[h])
        lines.append(f"value_{out} += ({coeff} * {harmonic}) * ({radial} * {node});")
    body = "\n".join(lines) + "\n\n            "
    paths = 2 if prune else 10
    return (
        f"""
        // FastEq-XL LARS forward, using the native node-major view.
        const float* edge_harmonics=static_cast<const float*>(args->harmonics_values)+edge_offset;
        const float* fe_node=static_cast<const float*>(args->neighbor_features)+source_offset*128+channel;
        const float source_0=fe_node[0], source_1=fe_node[128], source_2=fe_node[256], source_3=fe_node[384];
        float radial_value[{paths}];
        #pragma unroll
        for (int p=0;p<{paths};++p) radial_value[p]=evaluate_radial(args->radial,edge_type,point,p*128+channel);
    """
        + body
    )


def reverse(terms, *, prune=False):
    # Keep each (path, source) product live until all its harmonics are consumed.
    ordered = (terms[i] for i in REVERSE if not prune or terms[i][0] < 2)
    bins = [(p, list(group)) for p, group in groupby(ordered, key=lambda t: t[1])]
    lines = ["Scalar radial_force = Scalar(0);"]
    declared = set()
    ahead = 0
    for pos, (p, group) in enumerate(bins):
        while ahead < min(pos + 3, len(bins)):
            q = bins[ahead][0]
            lines.append(
                f"evaluate_radial(edge_args.radial,edge_type,point,{q}*128+channel,"
                f"radial_value[{q}],radial_derivative[{q}]);"
            )
            ahead += 1
        lines.append(f"float dr{p} = 0;")
        for x, rows in groupby(group, key=lambda t: t[3]):
            rows = list(rows)
            for _, _, h, _, _ in rows:
                if h not in declared:
                    lines.append(f"Scalar angular_{h} = Scalar(0);")
                    declared.add(h)
            lines.extend(
                ["{", f"const float wx = radial_value[{p}] * source_{x};", "float dot = 0;"]
            )
            for h, terms_h in groupby(rows, key=lambda t: t[2]):
                expr = " + ".join(f"({t[4]} * receiver_adj[{t[0]}])" for t in terms_h)
                lines.extend(
                    [
                        f"const float t{h} = {expr};",
                        f"dot += t{h} * sh_reg[{h}];",
                        f"angular_{h} += t{h} * wx;",
                    ]
                )
            lines.extend(
                [
                    f"source_grad_{x} += radial_value[{p}] * dot;",
                    f"dr{p} += source_{x} * dot;",
                    "}",
                ]
            )
        lines.append(f"radial_force += radial_derivative[{p}] * dr{p};")
    part = "\n".join(lines)
    # Direct API supplies dY/dxyz in physical coordinates, so the derivative
    # projection from the staged path must not run a second time.
    paths, outputs, harmonics = (2, 2, 4) if prune else (10, 40, 16)
    index = ("static_cast<std::size_t>(receiver)*5120+j*128+channel" if prune
             else "static_cast<std::size_t>(receiver*40+j)*128+channel")
    return (
        f"""
        // FastEq-XL grouped reverse, native source-owned reduction.
        const float* sh_reg=harmonics_values+edge_offset;
        const float source_0=source_features[channel],source_1=source_features[128+channel];
        const float source_2=source_features[256+channel],source_3=source_features[384+channel];
        float source_grad_0=0,source_grad_1=0,source_grad_2=0,source_grad_3=0;
        float radial_value[{paths}],radial_derivative[{paths}];
        if (receiver != previous_receiver) {{
            const float* adj = static_cast<const float*>(source_args.output_adjoint);
            // Widen the row index before applying the channel stride.
            #pragma unroll
            for (int j=0; j<{outputs}; ++j)
                receiver_adj[j] = adj[{index}];
            previous_receiver = receiver;
        }}
    """
        + part
        + """
        source_values[channel]+=source_grad_0;
        source_values[channel+128]+=source_grad_1;
        source_values[channel+256]+=source_grad_2;
        source_values[channel+384]+=source_grad_3;
        local_force_x+=radial_force*x_over_r;
        local_force_y+=radial_force*y_over_r;
        local_force_z+=radial_force*z_over_r;
    """
        + "\n".join(
            "        local_force_%s+=angular_%d*edge_gradients[%d];" % (axis, i, a * 16 + i)
            for a, axis in enumerate("xyz")
            for i in range(1, harmonics)
        )
        + "\n"
    )


def rep(s, key, replacement, n=1):
    require(s.count(key) == n, "expected %d instances of %s" % (n, key[:55]))
    return s.replace(key, replacement)


def wide_reverse(src):
    """One hardware thread per R1 channel, one block per source, no atomics."""
    src = rep(
        src,
        "symmetrix_factorized_reverse_threads_per_block =\n    64;",
        "symmetrix_factorized_reverse_threads_per_block =\n    128;",
    )
    name = "void symmetrix_factorized_reverse_fused_v2("
    begin = src.rindex("__launch_bounds__(", 0, src.index(name))
    end = src.index('\nextern "C"', src.index(name))
    block = src[begin:end]
    block = rep(block, "__launch_bounds__(reverse_threads_per_block)", "__launch_bounds__(128)")
    block = rep(block, "    __shared__ Scalar source_values[512];\n", "")
    block = rep(block, "    __shared__ Scalar source_features[512];\n", "")
    block = rep(block, "_partials[2];", "_partials[4];", 3)
    a = block.index("        for (std::int32_t index = threadIdx.x;")
    b = block.index("        for (std::int32_t scheduled", a)
    block = (
        block[:a]
        + """
        const int channel=threadIdx.x;
        const std::size_t base=static_cast<std::size_t>(source)*512+channel;
        const float source_0=neighbor_features[base],source_1=neighbor_features[base+128];
        const float source_2=neighbor_features[base+256],source_3=neighbor_features[base+384];
        float accum0=0,accum1=0,accum2=0,accum3=0;
"""
        + block[b:]
    )
    a = block.index("            for (std::int32_t channel = threadIdx.x;")
    b = block.index("        float source_grad_0=", a)
    block = (
        block[:a]
        + "            {\n        const float* sh_reg=harmonics_values+edge_offset;\n"
        + block[b:]
    )
    for j, slot in enumerate(["", "+128", "+256", "+384"]):
        block = rep(block, "source_values[channel" + slot + "]+=", "accum%d+=" % j)
    a = block.index("            if (subgroup == 0) {")
    b = block.index("        for (std::int32_t index = threadIdx.x;", a)
    block = (
        block[:a]
        + """
            if(threadIdx.x==0) {
"""
        + "".join(
            "                edge_args.directed_forces[coordinate_offset+%d]-=static_cast<double>((force_%s_partials[0]+force_%s_partials[2])+(force_%s_partials[1]+force_%s_partials[3]));\n"
            % (j, c, c, c, c)
            for j, c in enumerate("xyz")
        )
        + """
            }
            __syncthreads();
        }
        source_adjoint[base]+=accum0;
        source_adjoint[base+128]+=accum1;
        source_adjoint[base+256]+=accum2;
        source_adjoint[base+384]+=accum3;
    }
}"""
    )
    require(
        "source_values" not in block and "source_features" not in block,
        "invalid channel ownership",
    )
    return src[:begin] + block + src[end:]


def horner(src, *, prune=False):
    """Use the paired value and derivative Horner sequence on the XL spline layout."""
    cubic = """    const float a = __fmaf_rn(x, c3, c2);
    const float b = __fmaf_rn(x, a, c1);
    value = __fmaf_rn(x, b, c0);
    const float g = __fmaf_rn(x, c3, a);
    derivative = __fmaf_rn(x, g, b);"""
    # mp-shared.patch materializes one R1 pair with 10 paths x 128 channels.
    # Keep the original XL helpers generic. Only fe_cubic has this layout.
    b = src.index("    value = c0", src.index("inline void evaluate_radial("))
    fn = (
        """__device__ __forceinline__ void fe_cubic(
    const SymmetrixJitCudaRadialSplineV2& radial, int edge_type,
    const EvaluationPoint& point, int function, float& value, float& derivative) {
    const float x = point.x;
    const float* coeff = static_cast<const float*>(radial.coefficients);
    const float c0 = coeff[(point.interval*4+0)*1280+function];
    const float c1 = coeff[(point.interval*4+1)*1280+function];
    const float c2 = coeff[(point.interval*4+2)*1280+function];
    const float c3 = coeff[(point.interval*4+3)*1280+function];
"""
        + cubic
        + """
}
__device__ __forceinline__ float fe_cubic(
    const SymmetrixJitCudaRadialSplineV2& radial, int edge_type,
    const EvaluationPoint& point, int function) {
    float value, derivative;
    fe_cubic(radial,edge_type,point,function,value,derivative);
    return value;
}
"""
    )
    a = src.index("__device__", b)
    src = src[:a] + fn + src[a:]
    src = rep(
        src,
        "=evaluate_radial(args->radial,edge_type,point,p*128+channel);",
        "=fe_cubic(args->radial,edge_type,point,p*128+channel);",
    )
    return rep(
        src,
        "evaluate_radial(edge_args.radial,edge_type,point,",
        "fe_cubic(edge_args.radial,edge_type,point,",
        2 if prune else 10,
    )


def _scalar_rows(src, terms):
    """Keep only 0 x 0 -> 0 and 1 x 1 -> 0. The external row strides stay fixed."""
    require(
        [t[:4] for t in terms if t[0] < 2]
        == [(0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 2, 2), (1, 1, 3, 3)],
        "unexpected scalar CG paths",
    )
    # The scalar A1 implementation never reads the skipped Phi1 columns.
    start = src.index("void r1_forward_owner(")
    end = src.index("\n}", start)
    owner = src[start:end]
    a = owner.index("    Scalar value_2 =")
    b = owner.index("    const std::int32_t receiver_type =", a)
    c = owner.index("    output[2 * (128)", b)
    return src[:start] + owner[:a] + owner[b:c].rstrip() + src[end:]


def render(src, mode="horner", *, prune=False, warp=False):
    require(mode == "horner", "unsupported R1 mode")
    require(not warp or prune, "warp reverse requires a pruned R1")
    require(digest(src.encode()) == NATIVE_SHA, "expected XL 0.3.0 MP-0 FP32 direct module")
    # Pin the exact R1 body and reject unsupported kernel topology.
    ib = src.index("void r1_forward_owner(")
    a = src.index("const Scalar radial_0 = evaluate_radial(", ib)
    b = src.index("\n    }\n    output[0 * (128)", a)
    terms = cg_terms(src[a:b])
    src = src[:a] + forward(terms, prune=prune) + src[b:]
    if prune:
        src = _scalar_rows(src, terms)
    start = src.index("void symmetrix_factorized_reverse_fused_v2(")
    a = src.index("#pragma unroll 1", src.index("channel += blockDim.x) {", start))
    b = src.index(
        "\n            }\n            }\n            for (std::int32_t offset = 16;", a
    )
    src = src[:a] + reverse(terms, prune=prune) + src[b:]
    src = horner(wide_reverse(src), prune=prune)
    result = "// FastEq-XL native R1 " + mode + " " + REV + "\n" + src
    require(
        digest(result.encode()) == (PRUNED_HORNER_SHA if prune else HORNER_SHA),
        "generated Horner source does not match the validated module",
    )
    tiled = tile_source(result, prune=prune)
    return warp_source(tiled) if warp else tiled


def tile_source(src, *, prune=False):
    """Prepare 32 edges per CTA and defer force reduction to the end of each tile.

    Reuse the validated channel math. The receiver adjoints, accumulation order
    within one source, and the original four-warp reduction tree are unchanged.
    """
    require(digest(src.encode()) == (PRUNED_HORNER_SHA if prune else HORNER_SHA),
            "expected validated Horner module")
    start = src.index('void symmetrix_factorized_reverse_fused_v2(')
    end = src.index('\nextern "C"',start)
    b = src[start:end]
    a = b.index('    __shared__ Scalar force_x_partials')
    tail = b.index('    const std::int32_t lane')
    pre = b[:a]+'''    // One lane prepares each edge. Stride 49 avoids bank conflicts.
    constexpr int Tile = 32;
    __shared__ Scalar force[3][4][Tile];
    __shared__ Scalar gradients[Tile][49];
    __shared__ int edges[Tile], receivers[Tile], types[Tile], intervals[Tile];
    __shared__ float alpha[Tile], unit[3][Tile];
'''+b[tail:b.index('        for (std::int32_t scheduled = first_scheduled;')]
    setup = b[b.index('            const std::int32_t edge = source_args.source_edges[scheduled];'):b.index('            const Scalar* edge_gradients;')]
    setup = setup[:setup.index('            const std::size_t edge_offset')]+setup[setup.index('            const Scalar x_over_r'):]
    body = b[b.index('            Scalar local_force_x ='):b.index('            if (lane == 0) {')]
    prefix = '''
        for (int origin = first_scheduled; origin < scheduled_end; ) {
            const int count = scheduled_end-origin < Tile ? scheduled_end-origin : Tile;
            const int slot=threadIdx.x;
            if (slot < count) {
                const int scheduled=origin+slot;
'''
    middle = '''
                edges[slot]=edge;
                receivers[slot]=edge_active ? receiver : -1;
                types[slot]=edge_type;
                intervals[slot]=point.interval;
                alpha[slot]=point.x;
                unit[0][slot]=x_over_r; unit[1][slot]=y_over_r; unit[2][slot]=z_over_r;
                if (!harmonics_gradients && edge_active)
                    direct_harmonic_gradients(edge_args.xyz,edge_args.coordinate_scalar_size,
                        edge_args.coordinates_are_unit,coordinate_offset,
                        edge_args.radius[edge],gradients[slot]);
            }
            __syncthreads();
            // Periodic images share the receiver adjoint, never the edge geometry.
            float receiver_adj[40];
            int previous_receiver = -1;
            // Each channel still visits edges in the original order.
            #pragma unroll 1
            for (int j_edge=0; j_edge<count; ++j_edge) {
                const int receiver=receivers[j_edge];
                const bool edge_active=receiver>=0;
                const int edge_type=types[j_edge];
                const EvaluationPoint point{intervals[j_edge],alpha[j_edge],0,0};
                const std::size_t edge_offset=static_cast<std::size_t>(edges[j_edge])*16;
                const Scalar* edge_gradients=harmonics_gradients ?
                    harmonics_gradients+3*edge_offset : gradients[j_edge];
                const float x_over_r=unit[0][j_edge],y_over_r=unit[1][j_edge],z_over_r=unit[2][j_edge];
'''
    post = '''
                if (lane==0) {
                    force[0][subgroup][j_edge]=local_force_x;
                    force[1][subgroup][j_edge]=local_force_y;
                    force[2][subgroup][j_edge]=local_force_z;
                }
            }
            __syncthreads();
            if (slot<count) {
                const std::size_t off=static_cast<std::size_t>(edges[slot])*3;
                #pragma unroll
                for (int k=0;k<3;++k) {
                    const float sum=(force[k][0][slot]+force[k][2][slot])
                                   +(force[k][1][slot]+force[k][3][slot]);
                    edge_args.directed_forces[off+k]-=static_cast<double>(sum);
                }
            }
            __syncthreads();
            origin+=count;
        }
'''
    rest = b[b.index("        source_adjoint[base]+=accum0;"):]
    result = src[:start] + pre + prefix + setup + middle + body + post + rest + src[end:]
    if prune:
        # R1 reads l=0,1 only. Limit the inline derivative helper to four
        # harmonics here, preserving the physical [3,16] gradient strides.
        result = rep(result, "float receiver_adj[40];", "float receiver_adj[2];")
        result = rep(result, "    Scalar* gradients)\n{\n    Scalar ux;",
                     "    Scalar* gradients, int count = 16)\n{\n    Scalar ux;")
        result = rep(result, "lm < 16; ++lm", "lm < count; ++lm")
        result = rep(result, "edge_args.radius[edge],gradients[slot]);",
                     "edge_args.radius[edge],gradients[slot],4);")
        # Last active gradient is at 32+3. Use a stride coprime to 32.
        result = rep(result, "Stride 49 avoids", "Stride 37 avoids")
        result = rep(result, "gradients[Tile][49]", "gradients[Tile][37]")
    require(digest(result.encode()) == (PRUNED_TILED_SHA if prune else TILED_SHA),
            "unvalidated tiled reverse module")
    return result


def _cache_forward_coefficients(src):
    """Keep the last two-path spline coefficients per receiver and channel."""
    start = src.index("void r1_forward_owner(")
    end = src.index("\n}", start)
    loop = "    for (std::int32_t edge = edge_begin; edge < edge_end; ++edge) {"
    owner = rep(src[start:end], loop, """    int cached_interval = -1;
    float cache[8];
""" + loop)
    # R1 uses a single shared table across species. Only the interval
    # selects coefficients. The local x and harmonics still vary per edge.
    owner = rep(owner, """        #pragma unroll
        for (int p=0;p<2;++p) radial_value[p]=fe_cubic(args->radial,edge_type,point,p*128+channel);""",
        """        if (cached_interval != point.interval) {
            cached_interval = point.interval;
            const float* coeff = static_cast<const float*>(args->radial.coefficients);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    cache[p*4+k] = coeff[(point.interval*4+k)*1280+p*128+channel];
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float a = __fmaf_rn(point.x, cache[p*4+3], cache[p*4+2]);
            const float b = __fmaf_rn(point.x, a, cache[p*4+1]);
            radial_value[p] = __fmaf_rn(point.x, b, cache[p*4]);
        }""")
    return src[:start] + owner + src[end:]


def warp_source(src):
    """Inject the shared tile and R1 policy into the pinned NVRTC packet."""
    require(digest(src.encode()) == PRUNED_TILED_SHA, "expected pruned Tile32 module")
    src = _cache_forward_coefficients(src)
    prelude = "\n".join(
        Path(__file__).with_name(name).read_text(encoding="utf-8")
        for name in ("conv_tile.cuh", "r1_warp.cuh")
    )
    start = src.index('void symmetrix_factorized_reverse_fused_v2(')
    decl = src.rindex('extern "C"', 0, start)
    body = src.index("\n{\n", start) + 3
    # A uniform predicate keeps the legacy CTA barriers safe on the rare
    # scalar fallback. Both paths implement the same direct v2 ABI.
    guard = """    __shared__ fasteq_mp0::R1Workspace workspace;
    if (fasteq_mp0::r1_aligned(source_args, edge_args)) {
        fasteq_mp0::r1_warp_reverse(source_args, edge_args, workspace.warp);
        return;
    }
"""
    begin = src.index("    __shared__ Scalar force[", body)
    end = src.index("    const std::int32_t lane", begin)
    aliases = "".join(
        f"    auto& {name} = workspace.scalar.{name};\n"
        for name in ("force", "gradients", "edges", "receivers", "types", "intervals", "alpha", "unit")
    )
    result = src[:decl] + prelude + "\n" + src[decl:body] + guard + src[body:begin] + aliases + src[end:]
    require(digest(result.encode()) == PRUNED_WARP_SHA,
            "unvalidated warp reverse module or modified CUDA headers")
    return result


def warp_reverse(prune):
    policy = os.getenv("XL_R1_WARP", "auto")
    require(policy in ("auto", "0", "1"), "XL_R1_WARP must be auto, 0 or 1")
    eligible = prune and os.getenv("XL_DETERMINISTIC", "0") == "0"
    require(policy != "1" or eligible,
            "XL_R1_WARP=1 requires a pruned R1 and XL_DETERMINISTIC=0")
    return eligible and policy != "0"


def zero_projection(evaluator):
    """Select the matched R1, A1 and M1 specializations for this calculator."""
    policy = os.getenv("XL_R1_PRUNE", "auto")
    require(policy in ("auto", "0", "1"), "XL_R1_PRUNE must be auto, 0 or 1")
    if policy == "0":
        return False
    eligible = bool(getattr(evaluator, "_fasteq_zero_projection_eligible", False)
                    and callable(getattr(evaluator, "_fasteq_activate_scalar_r1", None)))
    require(policy != "1" or eligible,
            "XL_R1_PRUNE=1 requires mp-zero.patch and exact zero non-scalar A1 weights")
    return eligible


def configure_tile32():
    """Validate the dedicated XL process before initializing its calculator."""
    required = {
        "XL_R1_TILE": "32", "XL_RADIAL": "spline", "XL_MP_CUDA": "1",
        "XL_A1_FUSED": "1", "XL_DETERMINISTIC": "0", "XL_ACCUM64": "0",
    }
    for key, value in required.items():
        require(os.getenv(key, value) == value, f"Tile32 requires {key}={value}")
    require(not os.getenv("XL_MP_CUDA_SKIP"), "Tile32 requires all CUDA operators")
    for key, value in required.items():
        os.environ.setdefault(key, value)


def customize(instance, attempt, plan):
    mode = getattr(instance, "fasteq_r1_mode", None)
    if mode is None:
        return attempt
    require(
        plan.backend == "cuda"
        and int(plan.normalized_target) == 90
        and attempt.compiler == "nvrtc",
        "only NVRTC on sm90 is supported",
    )
    require(
        instance.alchemical is None and instance.evaluator.first_interaction_residual,
        "only non-alchemical MP residual inference is supported",
    )
    prune = zero_projection(instance.evaluator)
    warp = warp_reverse(prune)
    source = render(attempt.source, mode, prune=prune, warp=warp)
    identity = dict(
        backend="fasteq.xl.mace.direct",
        git=REV,
        mode=mode,
        zero_projection=prune,
        warp_reverse=warp,
        paths=2 if prune else 10,
        original_sha=digest(attempt.source.encode()),
        source_sha=digest(source.encode()),
    )
    args = dict(attempt.arguments)
    args["build"] = dict(args["build"], fasteq_r1=identity)
    instance.fasteq_r1_info = identity
    return replace(attempt, source=source, arguments=args)


def check_loaded(calc):
    info = getattr(calc, "fasteq_r1_info", None)
    require(info is not None and calc.jit_artifact_path, "renderer was not called")
    require(
        calc.evaluator.jit_cuda_plugin_ready
        and calc.evaluator.factorized_execution_profile == "direct_fixed_weight",
        "direct R1 was not selected",
    )
    path = Path(calc.jit_artifact_path).parent / "module.cu"
    require(
        path.is_file() and digest(path.read_bytes()) == info["source_sha"],
        "loaded artifact source mismatch: " + str(path),
    )
    if info["zero_projection"]:
        expected = PRUNED_WARP_SHA if info["warp_reverse"] else PRUNED_TILED_SHA
        require(info["source_sha"] == expected, "expected scalar R1 module")
        calc.evaluator._fasteq_activate_scalar_r1()
    else:
        require(not info["warp_reverse"] and info["source_sha"] == TILED_SHA,
                "expected full R1 module")
    info["path"] = str(path)
