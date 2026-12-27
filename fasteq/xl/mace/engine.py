"""MP-0 whole-module inference on a segmented periodic COO graph.

Run this file directly in the XL Python environment. This keeps the process
independent of the Python ABI and CUDA dependencies used by its caller.
"""

import argparse
import gc
import hashlib
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import time

import numpy as np


PROTOCOL = 1


def _load_xl():
    import typing
    if not hasattr(typing, "Self"):  # Python 3.10 and XL 0.3
        from typing_extensions import Self
        typing.Self = Self
    import symmetrix
    symmetrix.load_backend()
    return symmetrix


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def describe():
    _load_xl()
    from symmetrix import calculator, foundation_pipeline_artifact, symmetrix as native

    extension = sys.modules[native._model_metadata.__module__]
    return dict(protocol=PROTOCOL, engine=_digest(__file__),
                cache=_digest(Path(__file__).with_name("model_cache.py")),
                frontend=_digest(calculator.__file__), native=_digest(extension.__file__),
                artifact=_digest(foundation_pipeline_artifact.__file__))


def load_model(model, backend, cache_dir):
    """Construct a single frozen calculator in a dedicated service process."""
    radial_mode = os.environ.get("XL_RADIAL", "spline")
    if radial_mode not in ("spline", "network"):
        raise ValueError("XL_RADIAL must be spline or network")
    if radial_mode == "network" and (
        backend != "horner" or os.environ.get("XL_MP_CUDA", "1") != "1"
        or os.environ.get("XL_MP_CUDA_SKIP")
    ):
        raise ValueError("Network radials require the full MP-0 direct CUDA Horner profile")
    if __package__:
        from .model_cache import cached_xl_model
    else:
        from model_cache import cached_xl_model

    start = time.perf_counter()
    xl = _load_xl()
    options = dict(dtype="float32", execution_pipeline="whole-module",
                   streamed_edges="direct", execution_profile="speed", neighbor_skin=0.0001)
    with cached_xl_model(model, cache_dir) as stats:
        if backend == "horner":
            from symmetrix.calculator import FastEqSymmetrix
            calculator = FastEqSymmetrix(str(model), fasteq_r1_mode="horner", **options)
        elif backend == "native":
            calculator = xl.Symmetrix(str(model), **options)
        else:
            raise ValueError(f"Unknown backend {backend}")
    evaluator = calculator.evaluator
    if not (evaluator.first_interaction_residual
            and evaluator.factorized_execution_profile == "direct_fixed_weight"):
        raise ValueError("Expected a residual MP-0 model with direct fixed-weight execution")
    module = Path(calculator.jit_artifact_path).parent / "module.cu"
    if radial_mode == "network":
        if __package__:
            from .mp0.network_dispatch import NetworkDispatch
        else:
            from mp0.network_dispatch import NetworkDispatch
        calculator.fasteq_network = NetworkDispatch(model, calculator)
    info = dict(protocol=PROTOCOL, sha=_digest(module), backend=backend,
                graph="segmented_coo", cutoff=float(calculator.cutoff), pid=os.getpid(),
                init_s=time.perf_counter() - start, jit_origin=calculator.jit_origin, cache=stats)
    if radial_mode == "network":
        info["radial_mode"] = radial_mode
        info["network_impl"] = calculator.fasteq_network.impl
    info.update(ordered=os.getenv("XL_DETERMINISTIC","0") == "1",
                accum64=os.getenv("XL_ACCUM64","0") == "1")
    return calculator, info


class SegmentedMACE:
    """One prepared XL graph. Supply new topology whenever graph membership changes."""

    def __init__(self, calculator):
        from symmetrix import family_registry

        self.calculator = calculator
        self.ordered = os.getenv("XL_DETERMINISTIC","0") == "1"
        self.ev = calculator.evaluator
        family = calculator._resolved_family_entry()
        self.prepare, _ = family_registry.require_surface(family, self.ev, "prepared")
        self.compute, = family_registry.require_surface(family, self.ev, "prepared_positions")
        numbers = np.asarray(self.ev.atomic_numbers, dtype=np.int32)
        self.lookup = np.full(int(numbers.max()) + 1, -1, dtype=np.int32)
        self.lookup[numbers] = np.arange(len(numbers))
        self.generation = None
        self.builds = self.calls = 0

    def bind(self, x, cells, sizes, numbers, raw):
        n = len(x)
        if (len(sizes) != len(cells) or (sizes <= 0).any() or sizes.sum() != n
                or len(numbers) != n or not len(raw) or len(raw) % 5):
            raise ValueError("Invalid graph sizes or COO record")
        if (numbers < 1).any() or (numbers >= len(self.lookup)).any():
            raise ValueError("Invalid atomic number")
        types = self.lookup[numbers]
        if (types < 0).any():
            raise ValueError("Unsupported species in XL model")
        m = len(raw) // 5
        i, j, shifts = raw[:m], raw[m:2*m], raw[2*m:]
        if min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= n:
            raise ValueError("COO index outside batch")
        if self.ordered:
            sx, sy, sz = shifts.reshape(-1,3).T
            perm = np.lexsort((sz,sy,sx,j,i))
            i, j = i[perm], j[perm]
            shifts = shifts.reshape(-1,3)[perm].reshape(-1)
        elif (i[1:] < i[:-1]).any():
            order = np.argsort(i, kind="stable")
            i, j = i[order], j[order]
            shifts = shifts.reshape(-1, 3)[order].reshape(-1)
        owner = np.repeat(np.arange(len(cells), dtype=np.int32), sizes)
        if (owner[i] != owner[j]).any():
            raise ValueError("Cross-crystal COO edge")
        ptr = np.cumsum(np.r_[0, sizes], dtype=np.int64)
        degree = np.bincount(i, minlength=n).astype(np.int32)
        edge_ptr = np.cumsum(np.r_[0, degree], dtype=np.int64)[ptr]
        self.calculator._apply_kernel_launch_tuning(n, m, ["energy", "forces", "stress"])
        self.calculator._apply_polar_graph_inputs(None)
        generation = self.prepare(n, types, degree, j, types[j])
        self.calculator._sync_low_memory_policy_state()
        self.ev._prepare_factorized_batch(generation, edge_ptr)
        self.ev._prepare_factorized_segment_geometry(
            generation, x.reshape(-1), shifts, cells.reshape(-1))
        self.generation = generation
        self.ptr, self.edge_ptr = ptr, edge_ptr
        self.i, self.j = i, j
        self.zeros = np.zeros((m, 3), dtype=np.float64)
        self.builds += 1

    def evaluate(self, x, cells, topology=None):
        """Return one energy and symmetric stress per crystal and one force per atom."""
        n = len(x)
        volumes = np.abs(np.linalg.det(cells))
        if not np.isfinite(volumes).all() or (volumes <= 0).any() or not np.isfinite(x).all():
            raise ValueError("Invalid periodic geometry")
        if topology is not None:
            self.bind(x, cells, *topology)
        elif (self.generation is None or self.ptr[-1] != n or len(self.ptr) != len(cells) + 1):
            raise ValueError("New topology required for this batch")
        else:
            self.ev._update_factorized_segment_cells(self.generation, cells.reshape(-1))
        network = getattr(self.calculator, "fasteq_network", None)
        if network is None:
            self.compute(self.generation, x.reshape(-1))
        else:
            network.compute(self.compute, self.generation, x.reshape(-1), len(self.i))
        node_energy = getattr(self.ev, "_node_energies", None)
        values = node_energy(n) if callable(node_energy) else self.ev.node_energies
        energy = np.add.reduceat(np.asarray(values, dtype=np.float64)[:n], self.ptr[:-1])
        forces = self.ev._reduce_atom_forces(n, self.i, self.j, self.generation)
        stress = self.ev._reduce_segmented_stress(volumes, self.edge_ptr, self.zeros)
        stress = np.asarray(stress, dtype=np.float64).reshape(len(cells), 3, 3)
        self.calls += 1
        if (self.ev.factorized_jit_forward_launch_count != self.calls
                or self.ev.factorized_jit_reverse_launch_count != self.calls):
            raise RuntimeError("Unexpected R1 forward or reverse launch count")
        return (energy.reshape(len(cells)), np.asarray(forces, dtype=np.float64).reshape(n, 3),
                0.5 * (stress + stress.transpose(0, 2, 1)))


def serve(link, model, backend, cache_dir):
    calculator, info = load_model(model, backend, cache_dir)
    engine = SegmentedMACE(calculator)
    link.send_bytes(json.dumps(info).encode())
    while True:
        try:
            header = link.recv_bytes(12)
        except EOFError:
            break
        if not header:
            break
        rebuild, n, b = map(int, np.frombuffer(header, np.int32))
        if rebuild not in (0, 1) or not 1 <= b <= n:
            raise ValueError("Invalid XL request")
        geom = np.frombuffer(link.recv_bytes(), np.float32).astype(np.float64)
        x = geom[:3*n].reshape(n, 3)
        cells = geom[3*n:].reshape(b, 3, 3)
        topology = None
        if rebuild:
            topology = tuple(np.frombuffer(link.recv_bytes(), np.int32) for _ in range(3))
        energy, forces, stress = engine.evaluate(x, cells, topology)
        output = np.concatenate((energy, forces.ravel(), stress.ravel()))
        if not np.isfinite(output).all():
            raise RuntimeError("Non-finite XL output")
        link.send_bytes(output)
    print(json.dumps(dict(calls=engine.calls, graph_builds=engine.builds)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--fd", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--backend", choices=("native", "horner"), default="horner")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.describe:
        print("XL_RUNTIME " + json.dumps(describe()), flush=True)
        return  # The identity probe never initialized Kokkos.
    if args.fd is None or args.model is None or args.cache_dir is None:
        parser.error("Supply --fd, --model and --cache-dir")
    with Connection(args.fd) as link:
        serve(link, args.model.resolve(strict=True), args.backend, args.cache_dir)
    gc.collect()
    from symmetrix import symmetrix as native
    if native._kokkos_live_object_count() == 0:
        native._finalize_kokkos()


if __name__ == "__main__":
    main()
