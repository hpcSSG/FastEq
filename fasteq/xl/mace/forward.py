"""FastEq Uniform1D CUDA emitter for a streamed XL receiver. No edge weights tensor."""
import re
from .._schedule import forward_plan

TERM = re.compile(
    r"if \(AllGroups \|\| pipeline_r1_group == (\d+)\) values\[(\d+)\] \+= ([-+.\deE]+)f \* radial_value\[(\d+)\] \* edge_harmonics\[(\d+)\] \* source_(\d+);"
)


def extract(src):
    required = (
        "pipeline_r1_channels = 128;",
        "pipeline_r1_output_components = 40;",
        "pipeline_r1_path_count = 10;",
        "pipeline_r1_source_harmonics = 4;",
        "using Scalar = float;",
        "pipeline_r1_warp_tile = 4;",
    )
    matches = list(TERM.finditer(src))
    if (
        len(matches) != 86
        or not all(x in src for x in required)
        or any(src[i.end() : j.start()].strip() for i, j in zip(matches, matches[1:]))
    ):
        raise ValueError(
            "expected XL 0.3.0 FP32 R1, 128 channels / 40 components / 86 sparse terms"
        )
    terms = [
        (int(g), int(v), c + "f", int(w), int(y), int(x))
        for g, v, c, w, y, x in (m.groups() for m in matches)
    ]
    return terms, matches[0].start(), matches[-1].end()


def emit(terms, plan, cfg):
    threads = cfg.get("threads", 128)
    scope = cfg.get("scope", "receiver")
    if scope not in ("receiver", "edge"):
        raise ValueError(scope)
    # A receiver-level accumulator lives across the complete edge loop.
    # Only edge-local accumulators can be aliased at a last-use token.
    def operand(t):
        if t.startswith("d:"):
            return binding(t[2:])
        if t.startswith("s"):
            return f"fe_shared[{int(t[1:])}][threadIdx.x]"
        return "fe_" + t

    def binding(ref):
        name, idx = ref[:-1].split("[")
        return {
            "x": f"source_{idx}",
            "y": f"edge_harmonics[{idx}]",
            "w": f"radial_value[{idx}]",
            "out": f"values[{idx}]",
        }[name]

    out = []
    if plan.shared_slots:
        out.append(f"__shared__ volatile float fe_shared[{plan.shared_slots}][{threads}];")
    out.extend(f"float fe_r{i};" for i in range(plan.placement_summary["register_slots"]))
    order = iter(plan.path_order)
    for inst in plan.instructions:
        op, a = inst.op, inst.args
        if op in ("load", "load_shared"):
            out.append(f"{operand(a[0])} = {binding(a[1])};")
        elif op == "init_acc":
            if scope == "edge":
                out.append(f"{operand(a[0])} = 0.0f;")
        elif op == "store_acc_placed":
            if scope == "edge":
                out.append(f"{binding(a[0])} += {operand(a[1])};")
        elif op == "fma_u1d_placed":
            v, o, x, y, w, cf = a
            g, vv, c, *_ = terms[next(order)]
            if v != vv or float(c[:-1]) != cf:
                raise ValueError("order mismatch")
            dst = operand(o) if scope == "edge" else f"values[{v}]"
            expr = f"({c} * {operand(y)}) * ({operand(w)} * {operand(x)})"
            if not cfg.get("reuse", True):
                expr = f"{c} * {operand(w)} * {operand(y)} * {operand(x)}"
            out.append(f"if (AllGroups || pipeline_r1_group == {g}) {dst} += {expr};")
        elif op not in ("release", "release_shared"):
            raise ValueError(op)
    return "\n".join(out)


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError("unexpected XL source for " + old[:40])
    return src.replace(old, new, 1)


def generate(src, cfg):
    terms, i, j = extract(src)
    p = forward_plan(terms, cfg)
    body = emit(terms, p, cfg)
    f = src[:i] + body + "\n" + src[j:]
    b = cfg.get("threads", 128)
    tile = cfg.get("tile", 16)
    occ = cfg.get("blocks", 4)
    if b not in (32, 64, 128, 256) or tile not in (4, 8, 16, 32) or occ not in (1, 2, 3, 4, 5, 6):
        raise ValueError(cfg)
    f = once(f, "pipeline_r1_warp_tile = 4;", f"pipeline_r1_warp_tile = {tile};")
    f = once(f, "__launch_bounds__(128)", f"__launch_bounds__({b}, {occ})")
    if b != 128:
        f = once(f, "4LL * blockIdx.x", f"{b//32}LL * blockIdx.x")
        f = once(f, "storage[4]", f"storage[{b//32}]")
        f = once(f, "warp % gridDim.x", "warp % packet.row_count")
        f = once(f, "warp / gridDim.x", "warp / packet.row_count")
    if cfg.get("mapping", "channel") == "receiver":
        f = once(f, "warp % " + ("gridDim.x" if b == 128 else "packet.row_count"), "warp / 4")
        f = once(f, "warp / " + ("gridDim.x" if b == 128 else "packet.row_count"), "warp % 4")
    if cfg.get("row", True):
        # This index counts spline rows, not coefficient elements.
        f = once(
            f,
            """*pair_slot = packet.pair_types[local];
    *interval_slot = packet.r1_spline_intervals[local];""",
            """*pair_slot = packet.pair_types[local]*packet.r1_intervals + packet.r1_spline_intervals[local];
    *interval_slot = 0;""",
        )
        f = once(
            f,
            """((static_cast<long long>(pair)
                        * packet.r1_intervals + interval)
                        * r1_dense_functions + channel) * 4""",
            "(static_cast<long long>(pair)*r1_dense_functions + channel)*4",
        )
    return f
