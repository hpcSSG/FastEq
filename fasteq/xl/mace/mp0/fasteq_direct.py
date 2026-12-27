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
HORNER_SHA = "9456cbdb45c326a692c250bf7f304dfeec9e72e205a03c99315ccfa9f693b9a4"

TILED_SHA = "69e1d6b2dc8d1558b0a40bb45962678782c0e9bf5e644c125d36b7af68a6cb4f"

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


def forward(terms):
    lines = [f"float fe_r{i};" for i in range(18)]
    regs = {}

    def bind(expr, slot):
        if slot is None:
            return expr
        if expr not in regs:
            regs[expr] = f"fe_r{slot}"
            lines.append(f"{regs[expr]} = {expr};")
        return regs[expr]

    for i in FORWARD:
        out, p, h, x, coeff = terms[i]
        radial = bind(f"radial_value[{p}]", RADIAL[p])
        node = bind(f"source_{x}", SOURCE[x])
        harmonic = bind(f"edge_harmonics[{h}]", HARMONIC[h])
        lines.append(f"value_{out} += ({coeff} * {harmonic}) * ({radial} * {node});")
    body = "\n".join(lines) + "\n\n            "
    return (
        """
        // FastEq-XL LARS forward, using the native node-major view.
        const float* edge_harmonics=static_cast<const float*>(args->harmonics_values)+edge_offset;
        const float* fe_node=static_cast<const float*>(args->neighbor_features)+source_offset*128+channel;
        const float source_0=fe_node[0], source_1=fe_node[128], source_2=fe_node[256], source_3=fe_node[384];
        float radial_value[10];
        #pragma unroll
        for (int p=0;p<10;++p) radial_value[p]=evaluate_radial(args->radial,edge_type,point,p*128+channel);
    """
        + body
    )


def reverse(terms):
    # Keep each (path, source) product live until all its harmonics are consumed.
    bins = [
        (p, list(group))
        for p, group in groupby((terms[i] for i in REVERSE), key=lambda t: t[1])
    ]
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
    return (
        """
        // FastEq-XL grouped reverse, native source-owned reduction.
        const float* sh_reg=harmonics_values+edge_offset;
        const float source_0=source_features[channel],source_1=source_features[128+channel];
        const float source_2=source_features[256+channel],source_3=source_features[384+channel];
        float source_grad_0=0,source_grad_1=0,source_grad_2=0,source_grad_3=0;
        float radial_value[10],radial_derivative[10],receiver_adj[40];
        #pragma unroll
        for (int j=0;j<40;++j)
            receiver_adj[j]=__ldcg(static_cast<const float*>(source_args.output_adjoint)
                                  +(static_cast<std::size_t>(receiver)*40+j)*128+channel);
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
            for i in range(1, 16)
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
    block = rep(
        block,
        "__ldcg(static_cast<const float*>(source_args.output_adjoint)",
        "*(static_cast<const float*>(source_args.output_adjoint)",
    )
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


def horner(src):
    """Use the paired value and derivative Horner sequence on the XL spline layout."""
    cubic = """    const float a = __fmaf_rn(x, c3, c2);
    const float b = __fmaf_rn(x, a, c1);
    value = __fmaf_rn(x, b, c0);
    const float g = __fmaf_rn(x, c3, a);
    derivative = __fmaf_rn(x, g, b);"""
    # Scope the optimized helper to the imported R1 kernels.
    a = src.index("    const Scalar c0 = ", src.index("inline void evaluate_radial("))
    b = src.index("    value = c0", a)
    fn = (
        """__device__ __forceinline__ void fe_cubic(
    const SymmetrixJitCudaRadialSplineV2& radial, int edge_type,
    const EvaluationPoint& point, int function, float& value, float& derivative) {
    const float x = point.x;
"""
        + src[a:b]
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
        10,
    )


def render(src, mode="horner"):
    require(mode == "horner", "unsupported R1 mode")
    require(digest(src.encode()) == NATIVE_SHA, "expected XL 0.3.0 MP-0 FP32 direct module")
    # Pin the exact R1 body and reject unsupported kernel topology.
    ib = src.index("void r1_forward_owner(")
    a = src.index("const Scalar radial_0 = evaluate_radial(", ib)
    b = src.index("\n    }\n    output[0 * (128)", a)
    terms = cg_terms(src[a:b])
    src = src[:a] + forward(terms) + src[b:]
    start = src.index("void symmetrix_factorized_reverse_fused_v2(")
    a = src.index("#pragma unroll 1", src.index("channel += blockDim.x) {", start))
    b = src.index(
        "\n            }\n            }\n            for (std::int32_t offset = 16;", a
    )
    src = src[:a] + reverse(terms) + src[b:]
    src = horner(wide_reverse(src))
    result = "// FastEq-XL native R1 " + mode + " " + REV + "\n" + src
    require(
        digest(result.encode()) == HORNER_SHA,
        "generated Horner source does not match the validated module",
    )
    return result


def tile_source(src):
    """Prepare 32 edges per CTA and defer force reduction to the end of each tile.

    Reuse the validated channel math. The receiver adjoints, accumulation order
    within one source, and the original four-warp reduction tree are unchanged.
    """
    require(digest(src.encode()) == HORNER_SHA, "expected validated Horner module")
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
    require(digest(result.encode()) == TILED_SHA, "unvalidated tiled reverse module")
    return result


def network_source(src):
    """Add the MP-0 per-edge R1 packet variant to a pinned direct module."""
    source_id = digest(src.encode())
    require(source_id in (TILED_SHA, HORNER_SHA), "expected the validated R1 kernel")
    index = "edges[j_edge]" if source_id == TILED_SHA else "edge"
    # Ordinary packets have positive interval counts. Only the scoped
    # network dispatcher supplies the alternative [2, E, 1280] layout.
    check = "    const Scalar local_radius ="
    src = rep(src, check, "    if (!radial.intervals) return EvaluationPoint{0,0,0,0};\n" + check)
    original = "fe_cubic(args->radial,edge_type,point,p*128+channel)"
    src = rep(src, original,
              "args->radial.intervals ? " + original + " : "
              "static_cast<const float*>(args->radial.coefficients)"
              "[std::size_t(edge)*1280+p*128+channel]")
    pos = src.index('__device__ __forceinline__ float fe_cubic(')
    src = src[:pos] + r'''
__device__ __forceinline__ void fe_network_reverse(
    const SymmetrixJitCudaRadialSplineV2& radial, int edge_type,
    const EvaluationPoint& point, std::size_t edge, std::size_t count,
    int function, float& value, float& derivative) {
    if (radial.intervals) {
        fe_cubic(radial,edge_type,point,function,value,derivative);
        return;
    }
    const float* values = static_cast<const float*>(radial.coefficients);
    value = values[edge*1280 + function];
    derivative = values[(count+edge)*1280 + function];
}
''' + src[pos:]
    src = rep(src, "fe_cubic(edge_args.radial,edge_type,point,",
              f"fe_network_reverse(edge_args.radial,edge_type,point,{index},edge_args.num_edges,", 10)
    # The host checks this symbol before passing a per-edge buffer to NVRTC.
    return src + '\nextern "C" __global__ void fasteq_network_v1() {}\n'



def _reverse_precision(src, ordered, mixed):
    """Specialize the source-owned fused reverse only, for the MP-0 network.

    Each block owns one source at a time and visits its presorted source-edge
    list in order. One thread owns each of 128 channels. Lane zero of each
    warp writes a separate partial and a single lane merges all four. The
    graph builder must provide stable edge numbers and stable source lists.
    """
    if not (ordered or mixed):
        return src
    require(digest(src.encode()) ==
            "cc8eaede37fb35f0c53efb883e742f25918d847b47d84c951ae0f9216ac8cf45",
            "reverse precision options require the MP-0 network R1 tile=32")
    begin = src.index("void symmetrix_factorized_reverse_fused_v2(")
    end = src.index('\nextern "C"', begin)
    block = src[begin:end]
    require("atomic" not in block and "source_args.source_edges[scheduled]" in block
            and "source_index += gridDim.x" in block and "slot<count" in block
            and "const int channel=threadIdx.x" in block, "unexpected R1 ownership")
    dtype = "double" if mixed else "float"
    add = "__dadd_rn" if mixed else "__fadd_rn"
    if mixed:
        # Accumulate each reduction in double. Keep both operands of each
        # product in float, rounding intermediate dot products at the next
        # multiplication. Final source adjoints use the original float ABI.
        for old, new, count in [
            ("__shared__ Scalar force[", "__shared__ double force[", 1),
            ("Scalar local_force_", "double local_force_", 3),
            ("float accum0=", "double accum0=", 1),
            ("float source_grad_0=", "double source_grad_0=", 1),
            ("Scalar radial_force =", "double radial_force =", 1),
            ("Scalar angular_", "double angular_", 16),
            ("float dot = 0;", "double dot = 0;", 22),
            ("float dr", "double dr", 10),
        ]:
            block = rep(block, old, new, count)
        # CG terms with multiple coefficients: keep each coefficient
        # multiplication FP32 and sum before converting for the next dot.
        block = rep(block, "const float t", "const double t", 76)
        block, count = re.subn(
            r"\(([-+0-9.eE]+f) \* (receiver_adj\[\d+\])\)",
            r"double(__fmul_rn(\1,\2))", block)
        require(count == 86, "expected 86 FP32 CG products")
        block, count = re.subn(
            r"(\b(?:dot|angular_\d+|source_grad_\d|dr\d|radial_force|local_force_[xyz]))"
            r"\s*\+=\s*([\w\[\]]+)\s*\*\s*([\w\[\]]+);",
            r"\1 += double(__fmul_rn(float(\2),float(\3)));", block)
        require(count == 76 + 76 + 22 + 22 + 10 + 48,
                "unexpected reverse contractions")
    # Explicit round-to-nearest additions keep the finite reduction tree
    # independent of reassociation and FMA contraction in the caller.
    for axis in "xyz":
        v = "local_force_" + axis
        shuffle = "__shfl_down_sync(0xffffffffu, " + v + ", offset, 32)"
        block = rep(block, f"{v} += {shuffle};", f"{v} = {add}({v}, {shuffle});")
    block = rep(block,
                "const float sum=(force[k][0][slot]+force[k][2][slot])\n"
                "                                   +(force[k][1][slot]+force[k][3][slot]);",
                f"const {dtype} sum={add}({add}(force[k][0][slot],force[k][2][slot]),"
                f"{add}(force[k][1][slot],force[k][3][slot]));")
    for j, offset in enumerate(("", "+128", "+256", "+384")):
        block = rep(block, f"accum{j}+=source_grad_{j};",
                    f"accum{j}={add}(accum{j},source_grad_{j});")
        dest = f"source_adjoint[base{offset}]"
        block = rep(block, f"{dest}+=accum{j};",
                    f"{dest}=float({add}({dtype}({dest}),accum{j}));")
    marker = f"// FastEq-XL reverse: ordered={int(ordered)} accum64={int(mixed)}\n"
    return marker + src[:begin] + block + src[end:]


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
    source = render(attempt.source, mode)
    width = os.environ.get("XL_R1_TILE", "0")
    require(width in ("0", "32"), "XL_R1_TILE must be 0 or 32")
    if width == "32":
        source = tile_source(source)
    network = os.environ.get("XL_RADIAL", "spline") == "network"
    if network:
        source = network_source(source)
    ordered = os.environ.get("XL_DETERMINISTIC", "0")
    mixed = os.environ.get("XL_ACCUM64", "0")
    require(ordered in ("0", "1") and mixed in ("0", "1"),
            "XL_DETERMINISTIC and XL_ACCUM64 must each be 0 or 1")
    source = _reverse_precision(source, ordered == "1", mixed == "1")
    identity = dict(
        backend="fasteq.xl.mace.direct",
        git=REV,
        mode=mode,
        original_sha=digest(attempt.source.encode()),
        source_sha=digest(source.encode()),
    )
    args = dict(attempt.arguments)
    if network:
        identity["network"] = True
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
    info["path"] = str(path)
