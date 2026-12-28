"""Exercise both specializations, scalar fallbacks and cutoff tiles on CUDA."""
import argparse
import gc
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def boundary_graph(cutoff):
    """Star graphs with empty, partial and full tiles plus padded edges."""
    degrees = np.array([0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65], dtype=np.int32)
    sizes = degrees + 1
    n = int(sizes.sum())
    cells = np.repeat((np.eye(3) * (4 * cutoff))[None], len(sizes), axis=0)
    xyz = np.zeros((n, 3))
    numbers = np.resize(np.array([6, 8, 14], dtype=np.int32), n)
    rows, cols = [], []
    rng = np.random.default_rng(1234)
    start = 0
    for d in degrees:
        unit = rng.normal(size=(d, 3))
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        xyz[start+1:start+d+1] = unit * rng.uniform(0.4*cutoff, 0.95*cutoff, (d, 1))
        if d == 33:
            # MP-0 has 255 intervals. Vary the offset and direction on hits,
            # then change only the species part of the R0 coefficient key.
            # Repeat a key across the tile boundary into the odd tail.
            for offset in (0, 28):
                leaves = slice(start + 1 + offset, start + 6 + offset)
                radii = (cutoff / 255) * np.array([130.1, 130.8, 130.5, 131.2, 131.7])
                xyz[leaves] = unit[offset:offset+5] * radii[:, None]
                numbers[leaves] = [6, 6, 8, 8, 8]
        if d == 65:
            # An inactive lane in each tile and an inactive last partial tile.
            for j in (1, 33, 65):
                xyz[start+j] = [cutoff + (j > 1) * 1.e-5, 0, 0]
        for j in range(start+1, start+d+1):
            rows.extend((start, j))
            cols.extend((j, start))
        start += d + 1
    raw = np.array(rows + cols + [0] * (3*len(rows)), dtype=np.int32)
    return xyz, cells, (sizes, numbers, raw)


def evaluate_cases(engine, model, cache, storage, warp):
    import torch
    calc, info = engine.load_model(model, "horner", cache)
    if info["r1_warp"] != warp:
        raise AssertionError("R1 source selection mismatch")
    calc.evaluator._set_harmonic_storage_policy(storage)
    graph = engine.SegmentedMACE(calc)
    xyz, cells, topo = boundary_graph(float(calc.cutoff))
    graph.evaluate(xyz, cells, topo)
    retained = storage == "retained"
    original = "xl_r0_coordinate_reverse"
    cases = [
        ("0", "0", "1", "xl_r0_forward_all_l", original),
        ("32", "0", "1", "xl_r0_forward_all_l", original if retained else "xl_r0_reverse_tile"),
        ("32", "1", "1", "xl_r0_packed_forward", original if retained else "xl_r0_packed_reverse<true>"),
    ]
    if not retained:
        cases.append(("32", "1", "0", "xl_r0_packed_forward", "xl_r0_packed_reverse<false>"))
    results = []
    for step in range(3):
        if step == 1:
            xyz[3, 1] += 1.e-4
        elif step == 2:
            xyz[-1, 0] = float(calc.cutoff) - 0.2
        for tile, pack, reuse, forward, reverse in cases:
            with patch.dict(os.environ, XL_R0_TILE=tile, XL_R0_PACK=pack,
                            XL_R0_REVERSE_CACHE=reuse):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    result = graph.evaluate(xyz, cells)
                    torch.cuda.synchronize()
                for name in (forward, reverse, "symmetrix_factorized_reverse_fused_v2"):
                    if not any(name in event.name for event in prof.events()):
                        raise AssertionError(f"Expected {name} in CUDA profile")
                results.append((step, tile, pack, reuse, tuple(np.array(v, copy=True) for v in result)))
    return results


def check(model, cache):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import engine
    for storage in ("y-only-direct-v1", "retained"):
        refs = {}
        for warp in (False, True):
            with patch.dict(os.environ, XL_R0_PACK="1", XL_R0_TILE="32",
                            XL_R1_PRUNE="1", XL_R1_WARP=str(int(warp))):
                results = evaluate_cases(engine, model, cache, storage, warp)
            for step, tile, pack, reuse, values in results:
                ref = refs.setdefault(step, values)
                for key, a, b in zip(("energy", "forces", "stress"), ref, values):
                    if not np.isfinite(b).all():
                        raise AssertionError(f"Nonfinite {key}")
                    rel = np.linalg.norm(a-b) / max(np.linalg.norm(a), 1.e-30)
                    print(storage, warp, step, tile, pack, reuse, key, "relative L2", rel)
                    if key == "energy":
                        np.testing.assert_array_equal(a, b)
                    elif rel > 2.e-6:
                        raise AssertionError(f"{key} relative L2 {rel}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    check(args.model.resolve(), args.cache.resolve())
    gc.collect()
    from symmetrix import symmetrix as native
    if native._kokkos_live_object_count() == 0:
        native._finalize_kokkos()
