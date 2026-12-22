"""P1/P2 experiments for FastEq XL R1 FP32 reverse (86 sparse paths).

All transforms leave source-gradient scatter, output layout, and the XL entry
point intact.  Run on the grouped, single-entry reverse kernel before applying
additional source-to-source transformations.
"""
from collections import defaultdict
from math import isqrt
import re


def variants():
    return ["cg_cse", "cg_direct", "cg_last", "cg_l", "cg_stream", "cg_project"]


def _replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError("unexpected XL template: " + old[:70])
    return src.replace(old, new, 1)


_CONTRACT = re.compile(
    r"angular_grad_([xyz]) \+= staged_grad_terms\[slot \* pipeline_r1_grad_terms_padded "
    r"\+ (\d+)\] \* angular_(\d+);"
)
_DERIVATIVE = re.compile(r"d\[(\d+)\] = (-?)([0-9.]+f \* rinv \* s\[\d+\]);")
_BIN = re.compile(
    r"if \(AllGroups \|\| pipeline_r1_group == \d+\) \{\n"
    r"const float wx = radial_value\[(\d+)\] \* source_\d+;\n[^{}]*?\n\}"
)
_DY = re.compile(r"angular_(\d+) \+= t\1 \* wx;")
_CUBIC = re.compile(r"pipeline_r1_cubic_static\(packet,[^\n]+?radial_value\[(\d+)\][^\n]+?;")


def _table(src, project):
    """Generate an edge-local Jacobian and its transpose contraction together."""
    d = {int(k): (sign, expr) for k, sign, expr in _DERIVATIVE.findall(src)}
    links = _CONTRACT.findall(src)
    if sorted(d) != list(range(35)) or sorted(int(k) for _, k, _ in links) != list(range(35)):
        raise ValueError("expected XL lmax=3 sparse angular Jacobian")

    unique = {}
    by_y = defaultdict(list)
    raw = defaultdict(list)
    for axis, k, y in links:
        sign, expr = d[int(k)]
        j = unique.setdefault(expr, len(unique))
        by_y[int(y)].append((axis, sign, j))
        raw[int(y), axis].append(sign + expr)

    if project:
        # Project each Jacobian column into physical Cartesian coordinates
        # once per edge, shared by all 128 channels.  The force reduction
        # below must no longer subtract the radial projection.
        by_y.clear()
        code = []
        for y in range(1, 16):
            code.append("{")
            for axis in "xyz":
                terms = raw[y, axis]
                code.append(f"const float g{axis} = " + (" + ".join(terms) or "0.0f") + ";")
            code.append("const float proj = ux*gx + uy*gy + uz*gz;")
            for i, axis in enumerate("xyz"):
                j = (y - 1) * 3 + i
                code.append(f"d[{j}] = g{axis} - u{axis} * proj;")
                by_y[y].append((axis, "", j))
            code.append("}")
        count = 45
        src = _replace(src, "const float ug = ux*GX + uy*GY + uz*GZ;", "const float ug = 0.0f;")
    else:
        # Reuse equal entries up to sign. Sign changes in IEEE-754 are exact.
        code = [f"d[{j}] = {expr};" for expr, j in unique.items()]
        count = len(unique)

    stride = (count + 3) // 4 * 4
    code += [f"d[{j}] = 0.0f;" for j in range(count, stride)]
    src = _replace(
        src, "pipeline_r1_grad_terms_padded = 36;", f"pipeline_r1_grad_terms_padded = {stride};"
    )
    start = src.index("d[0] =", src.index("float d[pipeline_r1_grad_terms_padded];"))
    end = src.index("d[35] = 0.0f;", start) + len("d[35] = 0.0f;")
    return src[:start] + "\n".join(code) + src[end:], by_y


def _contract(by_y, y, value):
    return [
        f"angular_grad_{axis} {'-=' if sign else '+='} "
        f"staged_grad_terms[slot * pipeline_r1_grad_terms_padded + {j}] * {value};"
        for axis, sign, j in by_y[y]
    ]


def transform(src, name, lookahead=2, descending=True):
    if name not in variants():
        raise ValueError(name)
    src, by_y = _table(src, name == "cg_project")
    if name == "cg_cse":
        # Keep the original instruction order for the pure table ablation.
        consumed = defaultdict(int)

        def rewrite(m):
            y = int(m[3])
            index = consumed[y]
            consumed[y] += 1
            return _contract(by_y, y, f"angular_{y}")[index]

        return _CONTRACT.sub(rewrite, src)

    bins = []
    for m in _BIN.finditer(src):
        ys = [int(y) for y in _DY.findall(m[0])]
        degrees = {isqrt(y) for y in ys}
        if len(degrees) != 1:
            raise ValueError("unexpected mixed-degree radial bin")
        bins.append((degrees.pop(), int(m[1]), ys, m[0]))
    if len(bins) != 22 or set(y for _, _, ys, _ in bins for y in ys) != set(range(16)):
        raise ValueError("expected 22 grouped (path, source) products")

    # Each bin maps one edge harmonic degree.  Keep LARS order within
    # degree, complete the higher degrees first and retire their adjoints.
    if name in ("cg_l", "cg_stream", "cg_project"):
        bins.sort(key=lambda b: -b[0] if descending else b[0])
    last_y, last_w, order = {}, {}, []
    for i, (_, w, ys, _) in enumerate(bins):
        for y in ys:
            last_y[y] = i
        last_w[w] = i
        if w not in order:
            order.append(w)

    cubics = {int(m[1]): m[0] for m in _CUBIC.finditer(src)}
    if len(cubics) != 10 or set(order) != set(cubics):
        raise ValueError("unexpected XL radial evaluations")
    stream = name == "cg_stream"
    if stream:
        # Move radial evaluation to two paths ahead of consumption.
        src = _CUBIC.sub("", src)
    lines = [f"Scalar angular_grad_{axis} = Scalar(0);" for axis in "xyz"]
    if stream:
        lines.extend(cubics[w] for w in order[:lookahead])
    started_w, started_y = set(), set()
    for i, (_, w, ys, body) in enumerate(bins):
        if w not in started_w:
            if stream and len(started_w) + lookahead < len(order):
                lines.append(cubics[order[len(started_w) + lookahead]])
            lines.append(f"float dr{w} = 0;")
            started_w.add(w)
        if name == "cg_direct":
            # Consume each CG derivative directly without retaining dY.
            def direct(m):
                y = int(m[1])
                if not y:
                    return ""
                return "\n".join(
                    [f"const float dy{y} = t{y} * wx;"] + _contract(by_y, y, f"dy{y}")
                )

            body = _DY.sub(direct, body)
        else:
            for y in ys:
                if y not in started_y:
                    lines.append(f"Scalar angular_{y} = Scalar(0);")
                    started_y.add(y)
        lines.append(body)
        if last_w[w] == i:
            lines.append(f"radial_force += radial_derivative[{w}] * dr{w};")
        if name != "cg_direct":
            for y in ys:
                if last_y[y] == i:
                    lines.extend(_contract(by_y, y, f"angular_{y}"))

    start = src.index("Scalar angular_0 = Scalar(0);")
    atom = src.index("atomicAdd(h1_adj", start)
    dec = src.index("Scalar angular_grad_x =", atom)
    warp = src.index("pipeline_r1_warp_force(", dec)
    if src[atom:dec].count("atomicAdd(h1_adj") != 4:
        raise ValueError("unexpected source-gradient scatter")
    return src[:start] + "\n".join(lines) + "\n" + src[atom:dec] + src[warp:]
