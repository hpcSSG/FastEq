"""Emit the MP-0 radial microtiles using FastEq's Uniform1D scheduler."""
from functools import lru_cache
from importlib import import_module, util
import hashlib
import os
from pathlib import Path
import sys


@lru_cache(None)
def scheduling():
    # The XL engine can run as a standalone script. Import the original
    # Python scheduler package without starting a second GPU frontend.
    here = Path(__file__).resolve()
    root = Path(os.environ.get("FASTEQ_ROOT", here.parents[3]))
    path = (root / "ops" / "auto_schedule").resolve()
    if not (path / "schedulers.py").is_file():
        raise ImportError("Set FASTEQ_ROOT to the fasteq package containing ops/auto_schedule")
    name = "_fasteq_mp0_schedule_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name not in sys.modules:
        spec = util.spec_from_file_location(name, path/"__init__.py",
                                           submodule_search_locations=[str(path)])
        package = util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return (import_module(name+".schedulers").LARSUniform1DScheduler,
            import_module(name+".python_tuning").select_best,
            import_module(name+".multi_size_tuning").benchmark_sizes)


@lru_cache(None)
def microtile(m, n):
    # A single fixed-k outer product. The uniform scalar y[0] is one.
    # Each output has one path, so scheduling cannot reorder a dot product.
    scheduler, _, _ = scheduling()
    paths = [(i, 0, j, i*n+j, 1.0) for i in range(m) for j in range(n)]
    plan = scheduler(paths, enable_secondary_affinity=True).schedule()
    if sorted(plan.path_order) != list(range(m*n)):
        raise ValueError("Incomplete Uniform1D path schedule")
    return tuple((paths[p][0], paths[p][2]) for p in plan.path_order)


def _emit(src, name, rows, cols, left, right):
    start, end = f"// {name}_BEGIN", f"// {name}_END"
    if src.count(start) != 1 or src.count(end) != 1 or src.index(start) >= src.index(end):
        raise ValueError("Invalid CUDA microtile template " + name)
    body = []
    for i, j in microtile(rows, cols):
        body.append(f"        acc[{i}][{j}] = __fmaf_rn({left}[{i}], {right}[{j}], acc[{i}][{j}]);")
    return (src[:src.index(start)] + f"// FastEq LARS Uniform1D {rows}x{cols}\n" +
            "\n".join(body) + src[src.index(end)+len(end):])


def lower(source, config):
    warps = config["FE_HIDDEN_THREADS"] // 32
    rows = 2 * (config["FE_HIDDEN_EDGES"] // warps)
    source = _emit(source, "LARS_H", rows, 2, "x", "w")
    return _emit(source, "LARS", config["FE_PTM"], config["FE_PTN"], "left", "right")
