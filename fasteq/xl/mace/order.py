"""In-kernel stable permutation of XL active edges. Only the staging destination changes."""
import re
from .fw import _once as once


def variants():
    return [
        "w2",
        "w4",
        "w5",
        "w7",
        "w8",
        "w11",
        "match",
        "mix5",
        "mix7",
        "range5",
        "range7",
        "half7",
        "w7t96",
        "w11t96",
        "w7t32",
        "plain96",
        "w7pad",
        "w7read",
        "w7t96pad",
        "b7",
        "b11",
        "b5",
        "b7t96",
        "b7pad",
        "b7read",
        "b7t96pad",
        "b11t96",
        "b8t96",
    ]


def transform(s, name):
    m = re.fullmatch(r"(w|b|half|mix|range|match|plain)(\d*)(?:t(\d+))?(pad|read|packed)?", name)
    if not m:
        raise ValueError(name)
    alg, bits, tile, variant = m.groups()
    if alg == "plain":
        tile, bits = bits, None
    bits = int(bits or 5)
    tile = int(tile or 64)
    assert tile in (32, 64, 96, 128) and 1 <= bits <= 12
    if tile != 64:
        s = once(
            s, "pipeline_r1_reverse_stage_tile = 64;", f"pipeline_r1_reverse_stage_tile = {tile};"
        )
    if alg == "plain":
        return s
    if variant in ("pad", "packed"):
        # Reindex only storage, keep every component in the derivative and harmonic tables.
        s = once(
            s,
            "pipeline_r1_harmonics_slot_stride = 20;",
            f'pipeline_r1_harmonics_slot_stride = {16 if variant=="packed" else 20};',
        )
        s = once(s, "pipeline_r1_grad_terms_padded = 24;", "pipeline_r1_grad_terms_padded = 28;")
        s = once(s, "d[23] = 0.0f;", "d[23] = d[24] = d[25] = d[26] = d[27] = 0.0f;")
    anchor = """if (threadIdx.x < tile_count) {
            const int slot = static_cast<int>(threadIdx.x);
            pipeline_r1_stage_reverse(packet, tile_begin + slot,"""
    # Comparing bit planes avoids a barrier at each step of a sorting network.
    # Lower bits are considered first; ties are resolved by original edge index.
    key = {"half": "interval", "mix": "(row ^ (row>>5))", "range": "(row >> 2)"}.get(alg, "row")
    code = f"""
        const int tx = threadIdx.x;
        const int lane = tx & 31;
        const int warp = tx >> 5;
        const int local = tile_begin+tx-packet.slab_edge_begin;
        const bool active = tx < tile_count;
        const int interval = active ? packet.r1_spline_intervals[local] : 0;
        const int row = active ? packet.pair_types[local]*packet.r1_intervals + interval : 0;
        int key = active ? {key} : -1;
"""
    if alg == "match":
        code += """
        const unsigned peers=__match_any_sync(0xffffffffu,key);
        key=__ffs(peers)-1;
"""
    if alg == "b":
        groups = tile // 32
        head = "struct __align__(16) PipelineR1Stage {"
        # Everything after this table, in particular float4 stores, must stay 16-byte aligned.
        s = once(s, head, head + f"\n    unsigned planes[{groups}][{(bits+3)//4*4}];")
        code += f"""
        if (tx < {tile}) {{
            #pragma unroll
            for(int j=0;j<{bits};++j) {{
                unsigned ones=__ballot_sync(0xffffffffu,(key>>j)&1);
                if(lane==j) staged.planes[warp][j]=ones;
            }}
        }}
        __syncthreads();
        int rank=0;
        if(active) {{
            #pragma unroll
            for(int w=0;w<{groups};++w) {{
                unsigned lt = w<warp ? ~0u : w==warp ? ((1u<<lane)-1) : 0u;
                #pragma unroll
                for(int j=0;j<{bits};++j){{
                    const unsigned ones=staged.planes[w][j];
                    const unsigned bit=0u-unsigned((key>>j)&1);
                    // majority(lt,bit,~ones)
                    asm("lop3.b32 %0,%1,%2,%3,0xd4;" : "=r"(lt) : "r"(lt),"r"(bit),"r"(ones));
                }}
                rank+=__popc(lt);
            }}
        }}
"""
    else:
        code += f"""
        unsigned lt=(1u<<lane)-1;
        #pragma unroll
        for (int j=0;j<{bits};++j) {{
            const unsigned bit=0u-unsigned((key>>j)&1);
            const unsigned ones=__ballot_sync(0xffffffffu,bit);
            asm("lop3.b32 %0,%1,%2,%3,0xd4;" : "=r"(lt) : "r"(lt),"r"(bit),"r"(ones));
        }}
        int rank = (tx & ~31)+__popc(lt);
"""
    if variant == "read":
        # Scatter only the permutation, then stage full edge records in destination order.
        if alg == "b":
            head = "struct __align__(16) PipelineR1Stage {"
            s = once(s, head, head + f"\n    int perm[{tile}];")
            code += """
        if(active) staged.perm[rank]=tx;
        __syncthreads();
        if(active) {
            const int slot=tx;
            pipeline_r1_stage_reverse(packet, tile_begin + staged.perm[tx],"""
        else:
            head = "struct __align__(16) PipelineR1Stage {"
            s = once(s, head, head + f"\n    int perm[{tile}];")
            code += """
        if(active) staged.perm[rank]=tx;
        __syncwarp();
        if(active) {
            const int slot=tx;
            pipeline_r1_stage_reverse(packet, tile_begin + staged.perm[tx],"""
    else:
        code += """
        if(active) {
            const int slot=rank;
            pipeline_r1_stage_reverse(packet, tile_begin + tx,"""
    return once(s, anchor, code)
