"""Emit R1 receiver-owned reverse kernels for the XL packed-edge ABI.

gx accumulates H1 adjoints, gw contracts the radial derivative, and gy
contracts the tangent derivative. The last two add into directed forces.
Launch every split entry on the same stream, without clearing outputs in
between. The packed XL warp force helper uses atomic accumulation.
"""
from __future__ import annotations

import re
from .._schedule import backward_plan


def _emit_math(terms, order, grad, scope):
    """Use path-local updates or group repeated (w,x) products and reductions."""
    gx, gy, gw = (grad in ("all", k) for k in ("gx", "gy", "gw"))
    lines = []
    bins = {}
    for i in order:
        g, v, c, w, y, x = terms[i]
        weighted = f"({c} * receiver_adj[{v}])"
        if scope == "group":
            bins.setdefault((g, w, x), {}).setdefault(y, []).append(weighted)
            continue
        lines.append(f"if (AllGroups || pipeline_r1_group == {g}) {{")
        if gx:
            lines.append(
                f"source_grad_{x} += {weighted} * edge_harmonics[{y}] * radial_value[{w}];"
            )
        if gy:
            lines.append(f"angular_{y} += {weighted} * source_{x} * radial_value[{w}];")
        if gw:
            lines.append(f"dr{w} += {weighted} * edge_harmonics[{y}] * source_{x};")
        lines.append("}")
    for (g, w, x), harmonics in bins.items():
        lines.append(f"if (AllGroups || pipeline_r1_group == {g}) {{")
        if gy:
            lines.append(f"const float wx = radial_value[{w}] * source_{x};")
        if gx or gw:
            lines.append("float dot = 0;")
        for y, exprs in harmonics.items():
            lines.append(f"const float t{y} = " + " + ".join(exprs) + ";")
            if gx or gw:
                lines.append(f"dot += t{y} * edge_harmonics[{y}];")
            if gy:
                lines.append(f"angular_{y} += t{y} * wx;")
        if gx:
            lines.append(f"source_grad_{x} += radial_value[{w}] * dot;")
        if gw:
            lines.append(f"dr{w} += source_{x} * dot;")
        lines.append("}")
    return lines


def _placed(terms, plan, grad, threads):
    """Lower the same placed instruction stream as FastEq, with XL gradient sinks."""

    def bind(name):
        kind, i = name[:-1].split("[")
        return {
            "x": f"source_{i}",
            "y": f"edge_harmonics[{i}]",
            "w": f"radial_value[{i}]",
            "grad_out": f"receiver_adj[{i}]",
            "grad_x": f"source_grad_{i}",
            "grad_y": f"angular_{i}",
            "grad_w": f"dr{i}",
        }[kind]

    def value(t):
        if t.startswith("d:"):
            return bind(t[2:])
        if t.startswith("s"):
            return f"scratch_{grad}[{int(t[1:])}][threadIdx.x]"
        return "lr_" + t

    lines = ["{"]
    if plan.shared_slots:
        lines.append(f"__shared__ volatile float scratch_{grad}[{plan.shared_slots}][{threads}];")
    lines.extend(f"float lr_r{i};" for i in range(plan.placement_summary["register_slots"]))
    order = iter(plan.path_order)
    for ins in plan.instructions:
        op, a = ins.op, ins.args
        if op in ("load", "load_shared"):
            lines.append(f"{value(a[0])} = {bind(a[1])};")
        elif op == "init_acc":
            lines.append(f"{value(a[0])}=0;")
        elif op == "store_acc_placed":
            lines.append(f"{bind(a[0])} += {value(a[1])};")
        elif op in ("bwd_fma_placed", "bwd_split_fma_placed"):
            g, v, c, *_ = terms[next(order)]
            if op == "bwd_fma_placed":
                _, _, _, gw, gx, gy, w, x, y, go, _, _ = a
            else:
                target, _, tok, w, x, y, go, _ = a
                gw, gx, gy = [tok if k == target else "" for k in ("gw", "gx", "gy")]
            lines.append(f"if (AllGroups || pipeline_r1_group == {g}) {{")
            lines.append(f"const float weighted={c} * {value(go)};")
            for dest, u, b in [(gw, x, y), (gx, w, y), (gy, w, x)]:
                if dest:
                    lines.append(f"{value(dest)} += weighted * {value(u)} * {value(b)};")
            lines.append("}")
        elif op not in ("release", "release_shared"):
            raise ValueError(op)
    return lines + ["}"]


def _body(orig, terms, cfg, grads, suffix):
    scope = cfg.get("scope", "group")
    if scope not in ("path", "group", "placed"):
        raise ValueError(scope)
    gx, gy, gw = ("all" in grads or k in grads for k in ("gx", "gy", "gw"))
    lines = []
    if gw:
        lines += [f"float dr{i} = 0;" for i in range(10)]
    # Gradients are private to a lane. A receiver adjoint survives across
    # all edges, so different GO indices must never alias shared slots even
    # when their single-edge LARS live intervals are disjoint.
    priority = {}
    for grad in grads:
        plan = backward_plan(terms, cfg, grad)
        if scope == "placed":
            lines += _placed(terms, plan, grad, cfg.get("threads", 128))
            continue
        for st in plan.variable_stats.values():
            if st["kind"] == "grad_out" and st["placement"] == "shared":
                priority[st["index"]] = max(st["lifetime"], priority.get(st["index"], 0))
        lines += _emit_math(terms, plan.path_order, grad, scope)
    if gw:
        lines += [f"radial_force += radial_derivative[{i}] * dr{i};" for i in range(10)]
    start = orig.index("Scalar r1_hoist_hs_0 =")
    atom = orig.index("atomicAdd(h1_adj", start)
    angular = orig.index("Scalar angular_grad_x =", atom)
    force = orig.index("pipeline_r1_warp_force(", angular)
    end = orig.index(";", force) + 1
    if gx:
        lines.append(orig[atom:angular])
    if gy:
        lines.append(orig[angular:force])
    if gy or gw:
        call = orig[force:end]
        if not gy:
            call = re.sub(r"angular_grad_[xyz]", "0.0f", call)
        lines.append(call)
    body = orig[:start] + "\n".join(lines) + orig[end:]
    if not gy:
        # gx and gw need angular values, but no Cartesian harmonic derivatives.
        i = body.index("pipeline_r1_stage_reverse(packet, tile_begin")
        j = body.index(";", i) + 1
        prep = """pipeline_r1_stage_common(packet, tile_begin + slot,
                &staged_source_row[slot], &staged_pair[slot], &staged_interval[slot],
                &staged_x[slot], staged_harmonics + slot * pipeline_r1_harmonics_slot_stride);"""
        if gw:
            prep += """
            const int e = tile_begin + slot - packet.slab_edge_begin;
            staged_edge[slot] = e;
            staged_ux[slot] = packet.geometry[4LL*e];
            staged_uy[slot] = packet.geometry[4LL*e+1];
            staged_uz[slot] = packet.geometry[4LL*e+2];"""
        body = body[:i] + prep + body[j:]
        if not gw:
            body = body.replace("const int edge = staged_edge[slot];", "")
    cap = int(cfg.get("shared_slots", 16))
    if not 0 <= cap <= 40:
        raise ValueError("shared_slots must be in 0..40")
    slots = sorted(priority, key=lambda k: (-priority[k], k))[:cap]
    for slot, idx in enumerate(slots):
        body = body.replace(f"receiver_adj[{idx}]", f"staged.fasteq_go[{slot}][threadIdx.x]")
    body = body.replace("pipeline_r1_reverse_group", "pipeline_r1_reverse_group" + suffix)
    body = body.replace(
        "void symmetrix_foundation_r1_reverse(",
        "void symmetrix_foundation_r1_reverse" + suffix + "(",
    )
    return body, len(slots)


def generate(r, terms, cfg):
    """Generate a fused entry or 2/3 ordered standalone CUDA entries.

    With threads=32/64 replay grid.x must be row_count * (128 // threads).
    Retain 128 for XL's native stage launch contract.
    """
    mode = cfg.get("mode", "fused")
    launches = {
        "fused": [("all",)],
        "split2": [("gx",), ("gw", "gy")],
        "split3": [("gx",), ("gw",), ("gy",)],
    }[mode]
    tile, blocks = int(cfg.get("tile", 64)), int(cfg.get("blocks", 4))
    threads = int(cfg.get("threads", 128))
    if threads not in (32, 64, 128):
        raise ValueError("reverse channel partitions require 32, 64 or 128 threads")
    if tile not in (8, 16, 32, 64) or blocks not in (2, 3, 4, 5):
        raise ValueError("unsupported reverse tile or launch bounds")
    if len(terms) != 86 or "pipeline_r1_channels = 128;" not in r:
        raise ValueError("reverse emitter requires 128 channels and 86 terms")
    r, n = re.subn(
        r"constexpr int pipeline_r1_reverse_stage_tile = [^;]+;",
        f"constexpr int pipeline_r1_reverse_stage_tile = {tile};",
        r,
    )
    if n != 1 or "__launch_bounds__(128, 4)" not in r:
        raise ValueError("unexpected packed-edge template")
    r = r.replace("__launch_bounds__(128, 4)", f"__launch_bounds__({threads}, {blocks})")
    if cfg.get("row"):
        for idx in ("edge", "local"):
            pair = f"*pair_slot = packet.pair_types[{idx}];"
            interval = f"*interval_slot = packet.r1_spline_intervals[{idx}];"
            if r.count(pair) != 1 or r.count(interval) != 1:
                raise ValueError("unexpected radial staging")
            r = r.replace(
                pair,
                f"*pair_slot = packet.pair_types[{idx}]*packet.r1_intervals + packet.r1_spline_intervals[{idx}];",
            )
            r = r.replace(interval, "*interval_slot = 0;")
        old = "* pipeline_r1_spline_intervals + interval) * functions"
        if r.count(old) != 1:
            raise ValueError("unexpected static radial function")
        r = r.replace(old, ") * functions")
    if cfg.get("compact"):
        r = r.replace(
            "pipeline_r1_harmonics_slot_stride = 20;", "pipeline_r1_harmonics_slot_stride = 16;"
        )
    if cfg.get("scope") == "placed":
        r = r.replace(
            "float receiver_adj[pipeline_r1_output_components];",
            "float receiver_adj[pipeline_r1_output_components] = {};",
        )
    if threads < 128:
        parts = 128 // threads
        # Each CTA owns a disjoint warp-aligned segment of the channels.
        # XL's edge forces already use cross-warp atomic reductions.
        before = "static_cast<long long>(blockIdx.x);"
        channel = "const int channel = static_cast<int>(threadIdx.x);"
        stage = """if (threadIdx.x < tile_count) {
            const int slot = static_cast<int>(threadIdx.x);"""
        if any(r.count(key) != 1 for key in (before, channel, stage)):
            raise ValueError("unexpected XL thread mapping")
        r = r.replace(before, f"static_cast<long long>(blockIdx.x / {parts});")
        r = r.replace(
            channel, f"const int channel = (blockIdx.x % {parts}) * {threads} + threadIdx.x;"
        )
        r = r.replace(
            stage, f"for (int slot = threadIdx.x; slot < tile_count; slot += {threads}) {{"
        )
    first = r.rindex("template<bool AllGroups>", 0, r.index("void pipeline_r1_reverse_group("))
    head, orig = r[:first], r[first:]
    kernels = [
        _body(orig, terms, cfg, grads, "" if mode == "fused" else f"_{i}")
        for i, grads in enumerate(launches)
    ]
    count = max(c for _, c in kernels)
    if count:
        anchor = "struct __align__(16) PipelineR1Stage {"
        if anchor not in head:
            raise ValueError("unexpected shared memory layout")
        head = head.replace(
            anchor, anchor + f"\n    volatile float fasteq_go[{count}][{threads}];"
        )
    return head + "\n".join(code for code, _ in kernels)
