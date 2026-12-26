"""High-resolution MP-0 radial tables for the XL direct CUDA profile."""
import ctypes as ct
import hashlib
import json
import sys
from pathlib import Path
from contextlib import contextmanager

import numpy as np

INTERVALS = 4096
MODEL_SHA = "12870e3436cf7c33c0b3420012d436da7d6f15efb325bedee33a499ce85e2d07"


def values(model, radii):
    """Evaluate both exported networks in float64, including the p=5 cutoff."""
    radial = model["compact_radial"]
    r = np.asarray(radii, dtype=np.float64).reshape(-1, 1)
    x = r / 6
    cutoff = (1 - x)**3 * (1 + 3*x + 6*x**2 + 10*x**3 + 15*x**4)
    w = np.asarray(radial["basis"]["weights"], dtype=np.float64)
    basis = radial["basis"]["prefactor"] * cutoff * w * np.sinc(r*w/np.pi)
    result = []
    for key, width in (("R0", 512), ("R1", 1280)):
        net = radial["networks"][key]
        dims = net["shape"]
        if dims != [w.size, 64, 64, 64, width] or net["activation"] != "silu":
            raise ValueError("Expected MP-0 medium radial network")
        z = basis
        for i, weights in enumerate(net["weights"]):
            z = z @ np.asarray(weights, dtype=np.float64).reshape(dims[i+1], dims[i]).T
            if i < 3:
                z = net["activation_scale"] * z / (1 + np.exp(-z))
        result.append(z)
    return result


def tables(model_path):
    from scipy.interpolate import CubicSpline
    raw = Path(model_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Unvalidated MP-0 export")
    model = json.loads(raw)
    grid = np.linspace(0, 6, INTERVALS + 1)
    h0 = np.asarray(model["H0_weights"], np.float32).reshape(-1, 128)
    a0 = model["A0_weights"]
    if any(row != a0[0] for row in a0[1:]):
        raise ValueError("Receiver-dependent A0 is unsupported")
    # XL indexes [interval, power, function]. The type dependence stays in H0.
    coeff = [np.ascontiguousarray(CubicSpline(grid, z).c[::-1].transpose(1, 0, 2),
                                   dtype=np.float32) for z in values(model, grid)]
    return (*coeff, h0, np.asarray(a0[0], np.float32).reshape(4, 128, 128))


class Spline4096:
    """One owner per CUDA device and segmented calculator. Use only with prepared graphs."""

    def __init__(self, model_path, calculator, nodes):
        import torch
        from symmetrix import symmetrix as native
        if not getattr(calculator, "fasteq_r1_info", {}).get("spline4096"):
            raise ValueError("Use the patched direct renderer with XL_RADIAL=spline4096")
        if int(nodes) != nodes or not 0 < nodes < 2**31:
            raise ValueError("Expected a positive node count")
        self.device = torch.cuda.current_device()
        self.nodes = int(nodes)
        self.buffers = [torch.from_numpy(t).cuda() for t in tables(model_path)]
        self.buffers.append(torch.empty((nodes, 2048), dtype=torch.float32, device='cuda'))
        torch.cuda.synchronize()
        lib = ct.CDLL(sys.modules[native._model_metadata.__module__].__file__)
        self.begin = lib.fasteq_spline4096_begin
        self.begin.argtypes = [ct.c_void_p]*6 + [ct.c_int64]*2
        self.begin.restype = ct.c_int
        self.end = lib.fasteq_spline4096_end
        self.end.argtypes = []
        self.end.restype = ct.c_uint
        self.blas = ct.CDLL("libcublas.so.12")
        self.handle = ct.c_void_p()
        if self.blas.cublasCreate_v2(ct.byref(self.handle)):
            raise RuntimeError("cuBLAS handle creation failed")
        self.calls = 0

    def resize(self, nodes):
        """Keep both tables when the batch changes size."""
        import torch
        if not self.handle or not 0 < nodes < 2**31:
            raise ValueError("Invalid workspace size or closed dispatch")
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            self.buffers[-1] = torch.empty((nodes, 2048), dtype=torch.float32, device='cuda')
            self.nodes = nodes

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def compute(self, fn, generation, positions, num_edges):
        """Adapter for a prepared XL positions call."""
        if len(positions) != self.nodes * 3:
            raise ValueError("Rebuild the spline dispatch for the new graph size")
        with self.activate(num_edges):
            return fn(generation, positions)

    @contextmanager
    def activate(self, num_edges):
        """Scope one complete EFS call on the current host thread."""
        import torch
        if not self.handle or self.device != torch.cuda.current_device():
            raise RuntimeError("Closed handle or changed CUDA device")
        if not 0 < num_edges < 2**31:
            raise ValueError("Expected a positive edge count")
        if self.begin(*(v.data_ptr() for v in self.buffers), self.handle, self.nodes, num_edges):
            raise RuntimeError("Invalid or nested spline dispatch")
        try:
            yield
        finally:
            mask = self.end()
        if mask != 15:
            raise RuntimeError(f"Incomplete R0/R1 forward and reverse: {mask:#x}")
        self.calls += 1

    def close(self):
        import torch
        if self.handle:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize()
                self.blas.cublasDestroy_v2(self.handle)
                self.handle = None
                self.buffers.clear()
