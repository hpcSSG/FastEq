"""Warp-local FP32 forward row scheduling for the FastEq-XL R1 renderer.

Every edge is read by its original lane and staged in a new, unique position.
The low bits influence ordering only. Memoization requires an exact row match
and evaluates the cubic at each edge's own local coordinate.
"""
import re


def variants():
    return [
        "pad16",
        "pad32",
        "pad64",
        "bits16_5",
        "bits32_3",
        "bits32_5",
        "bits32_7",
        "bits32_11",
        "match32",
        "bits64_3",
        "bits64_5",
        "bits64_7",
        "bits64_11",
        "raw32_7",
        "memo32_7",
        "memo64_7",
    ]


def _once(s, old, new):
    if s.count(old) != 1:
        raise ValueError("Incompatible staging template: " + old[:65])
    return s.replace(old, new, 1)


def _stage(tile, nbits, match, stride):
    # Rank all edges at once with one ballot per bit and 32-edge plane.
    # At each bit, peers with equal bit keep their previous ordering.
    # If my bit is one, add the peers with a zero. Otherwise remove the
    # peers with a one. Columns are independent, including the tail column.
    cols = tile // 32 if tile >= 32 else 1
    lines = ["const int lane=threadIdx.x & 31;"]
    for i in range(cols):
        lines.append(f"const int e{i}=lane+{32*i};")
        if match or nbits:
            lines.extend(
                [
                    f"const auto local{i}=tile_begin+e{i}-packet.slab_edge_begin;",
                    f"unsigned key{i}=0xffffffffu;",
                    f"if(e{i}<tile_count) key{i}=packet.pair_types[local{i}]*packet.r1_intervals"
                    f"+packet.r1_spline_intervals[local{i}];",
                ]
            )
    if match:
        # Group full row IDs by first occurrence, preserving order inside
        # each group. Inactive lanes form their own group at the end.
        lines.extend(
            [
                "const unsigned peers=__match_any_sync(0xffffffffu,key0);",
                "const int leader=__ffs(peers)-1;",
                "int total=(lane==leader) ? __popc(peers) : 0;",
                "#pragma unroll",
                "for(int d=1;d<32;d*=2){",
                "    const int lower=__shfl_up_sync(0xffffffffu,total,d);",
                "    if(lane>=d) total+=lower;",
                "}",
                "const int dst0=__shfl_sync(0xffffffffu,total,leader)-__popc(peers & (0xffffffffu<<lane));",
            ]
        )
    elif nbits:
        for i in range(cols):
            lines.append(f"const unsigned active{i}=__ballot_sync(0xffffffffu,e{i}<tile_count);")
            for j in range(cols):
                init = "0xffffffffu" if j < i else ("(1u<<lane)-1u" if j == i else "0u")
                lines.append(f"unsigned earlier{i}{j}={init};")
        lines.extend(["#pragma unroll", f"for(int b=0;b<{nbits};++b){{"])
        for j in range(cols):
            lines.extend(
                [
                    f"    const unsigned bit{j}=(key{j}>>b)&1u;",
                    f"    const unsigned zeros{j}=~__ballot_sync(0xffffffffu,bit{j});",
                ]
            )
        for i in range(cols):
            for j in range(cols):
                x = f"earlier{i}{j}"
                lines.append(f"    {x}=({x}&zeros{j}) | (({x}|zeros{j})&(0u-bit{i}));")
        lines.append("}")
        for i in range(cols):
            rank = "+".join(f"__popc(earlier{i}{j}&active{j})" for j in range(cols))
            lines.append(f"const int dst{i}={rank};")
    else:
        lines.extend(f"const int dst{i}=e{i};" for i in range(cols))
    for i in range(cols):
        lines.extend(
            [
                f"if(e{i}<tile_count){{",
                f"    const int slot=dst{i};",
                f"    pipeline_r1_stage_common(packet,tile_begin+e{i},&staged_source_row[slot],",
                "        &staged_pair[slot],&staged_interval[slot],&staged_x[slot],",
                f"        staged_harmonics+slot*{stride});",
                "}",
            ]
        )
    return "        " + "\n        ".join(lines) + "\n"


def _memo(s):
    # Cache ten *values* for at most one adjacent edge. Each float4 expires
    # after the two Horner evaluations. This only touches the forward path.
    start = s.index("pipeline_r1_cubic_at(r1_coeff_base")
    end = s.index("radial_derivative[9]);", start) + len("radial_derivative[9]);")
    if s[start:end].count("pipeline_r1_cubic_at") != 10:
        raise ValueError("Unexpected radial calls")
    s = (
        s[:start]
        + """if(memo_ready) {
                    #pragma unroll
                    for(int p=0;p<10;p++) radial_value[p]=memo[p];
                    memo_ready=false;
                } else {
                    const bool same=slot+1<tile_count && staged_pair[slot+1]==pair;
                    const float next_x=same ? staged_x[slot+1] : 0.0f;
                    #pragma unroll
                    for(int p=0;p<10;p++){
                        const float4 c=*reinterpret_cast<const float4*>(r1_coeff_base+p*512);
                        radial_value[p]=c.x+x*(c.y+x*(c.z+x*c.w));
                        if(same) memo[p]=c.x+next_x*(c.y+next_x*(c.z+next_x*c.w));
                    }
                    memo_ready=same;
                }"""
        + s[end:]
    )
    loop = "for (int slot = 0; slot < tile_count; ++slot) {"
    return _once(s, loop, "float memo[10]; bool memo_ready=false;\n        " + loop)


def transform(src, name):
    if name not in variants() and not re.fullmatch(r"raw(?:16|32|64)_(?:[0-9]|10|11)", name):
        raise ValueError(name)
    if (
        "pipeline_r1_channels = 128;" not in src
        or "packet.pair_types[local]*packet.r1_intervals + packet.r1_spline_intervals[local]"
        not in src
    ):
        raise ValueError("Expected FastEq-XL flattened FP32 row indexing")
    mode, count, bits = re.fullmatch(r"([a-z]+)(\d+)(?:_(\d+))?", name).groups()
    stride = 16 if mode == "raw" else 17
    s = _once(src, "pipeline_r1_warp_tile = 16;", f"pipeline_r1_warp_tile = {count};")
    s = _once(
        s,
        "float harmonics[pipeline_r1_warp_tile * pipeline_r1_edge_harmonics];",
        f"float harmonics[pipeline_r1_warp_tile * {stride}];",
    )
    a = s.index("        if (threadIdx.x % 32 < tile_count) {")
    b = s.index("        __syncwarp();", a)
    s = s[:a] + _stage(int(count), int(bits or 0), mode == "match", stride) + s[b:]
    s = _once(s, "+ slot * pipeline_r1_edge_harmonics;", f"+ slot * {stride};")
    return _memo(s) if mode == "memo" else s
