"""GPU regression check for the compiled MP-0 profile, using a prepared COO input."""

import argparse
import gc
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cuda", action="store_true",
                        help="Compare the direct CUDA path with the optimized Kokkos baseline.")
    args = parser.parse_args()
    os.environ.pop("XL_MP_CUDA_SKIP", None)
    os.environ["XL_MP_CUDA"] = "0"
    sys.path.insert(0, str(args.engine.resolve()))
    import engine

    with np.load(args.graph, allow_pickle=False) as data:
        x, h = data["x"].astype("d"), data["h"].astype("d").reshape(-1, 3, 3)
        sizes = data["sizes"] if "sizes" in data else [len(x)]
        topology = (np.asarray(sizes, "i"), data["z"].astype("i"), data["raw"].astype("i"))
    with TemporaryDirectory() as tmp:
        calculator, _ = engine.load_model(args.model.resolve(), "horner", Path(tmp))
    runner = engine.SegmentedMACE(calculator)

    def policy(r, f, m):
        if args.cuda:
            os.environ["XL_MP_CUDA"] = "0" if f == "stock" else "1"
            r, f, m = "warp16", "fused", "channel"
        os.environ.update(XL_R0_REVERSE=r, XL_R0_FORWARD=f, XL_M1_REVERSE=m)

    def evaluate(positions, graph=None):
        values = runner.evaluate(positions, h, graph)
        torch.cuda.synchronize()
        assert all(np.isfinite(a).all() for a in values)
        return tuple(a.copy() for a in values)

    # Alternate old and new paths on the same positions, including graph
    # rebuilds. Force a few edges outside the cutoff without changing topology.
    rng = np.random.default_rng(27)
    policy("edge16", "stock", "stock")
    evaluate(x, topology)
    errors = np.zeros(3)
    for step in range(10):
        pos = x if not step else x + rng.normal(scale=0.001, size=x.shape)
        policy("edge16", "stock", "stock")
        expected = evaluate(pos, topology if step in (2, 7) else None)
        for route in (("warp16",) if args.cuda else ("warp16", "auto")):
            policy(route, "fused", "channel")
            got = evaluate(pos)
            for i, (a, b) in enumerate(zip(got, expected)):
                errors[i] = max(errors[i], float(np.max(np.abs(a-b))))
                np.testing.assert_allclose(a, b, atol=(1e-6, 1e-5, 1e-6)[i], rtol=2e-6)

    policy("warp16", "fused", "channel")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                          torch.profiler.ProfilerActivity.CUDA]) as trace:
        evaluate(x)
    names = [event.name for event in trace.events()]
    if args.cuda:
        for label in ("xl_r0_forward_all_l", "xl_r0_coordinate_reverse", "xl_m1_reverse_channel",
                      "symmetrix_factorized_forward", "symmetrix_factorized_reverse",
                      "xl_cuda::reduce_forces", "xl_cuda::stress_tiles"):
            assert any(label in name for name in names), f"Missing CUDA kernel {label}"
        leftover = [name for name in names if "Kokkos::Impl::cuda_parallel_launch" in name]
        assert not leftover, leftover
        print("PASS native CUDA", len(x), runner.calls, "max_abs_delta", errors.tolist())
        return
    for label in ("standard_r0::launch_forward_all_l", "standard_m1::launch_reverse_device_channel"):
        assert any(label in name for name in names), f"Missing CUDA kernel {label}"
    assert any("standard_r0::launch_coordinate_reverse<" in name and
               "integral_constant<int, 16>" in name for name in names), "Missing warp16"
    print("PASS", len(x), runner.calls, "max_abs_delta", errors.tolist())


if __name__ == "__main__":
    main()
    gc.collect()
    import symmetrix
    if symmetrix.symmetrix._kokkos_live_object_count() == 0:
        symmetrix.symmetrix._finalize_kokkos()
