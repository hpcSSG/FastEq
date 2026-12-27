"""Feed the original MP-0 radial networks to the segmented CUDA engine."""

import ctypes as ct
import os
import sys

import torch

from .exact_radial import ExactRadial


_Prepare = ct.CFUNCTYPE(
    ct.c_int, ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
)


class _View:
    def __init__(self, pointer, count, kind):
        self.__cuda_array_interface__ = {
            "shape": (count,), "typestr": kind, "data": (pointer, False),
            "version": 2,
        }


class NetworkDispatch:
    """Use the evaluator's existing radii, species order, and CUDA stream.

    The host callback borrows the Kokkos buffers for a single dispatch. Both
    radial results are held until the forward and reverse launches complete
    on that same stream. No device-to-host edge transfers are needed.
    """

    def __init__(self, model, calculator):
        from symmetrix import symmetrix as native

        if not getattr(calculator, "fasteq_r1_info", {}).get("network"):
            raise RuntimeError("Rebuild the network-compatible FastEq frontend")
        path = sys.modules[native._model_metadata.__module__].__file__
        lib = ct.CDLL(path)
        self.begin = lib.fasteq_mp0_network_begin
        self.begin.argtypes = [ct.c_int64, _Prepare]
        self.begin.restype = ct.c_int
        self.end = lib.fasteq_mp0_network_end
        self.end.argtypes = []
        self.end.restype = ct.c_uint
        self.impl = os.environ.get("XL_NETWORK_IMPL", "torch")
        if self.impl == "triton":
            from .triton_radial import TritonRadial
            self.network = TritonRadial(model)
        elif self.impl == "torch":
            self.network = ExactRadial(model)
        elif self.impl in ("cuda", "uniform1d"):
            from .cuda_radial import CudaRadial
            self.network = CudaRadial(model, impl=self.impl)
        else:
            raise ValueError("XL_NETWORK_IMPL must be torch, triton, cuda or uniform1d")
        self.device = self.network.w.device
        if tuple(calculator.evaluator.atomic_numbers) != self.network.atomic_numbers:
            raise ValueError("The evaluator's species order differs from the export")
        self.calls = 0
        self.error = self.buffers = None
        self.callback = _Prepare(self._prepare)

    def _prepare(self, edges, radius, types, stream, out0, out1):
        try:
            if torch.cuda.current_device() != self.device.index:
                raise RuntimeError("XL and the radial MLP must share a CUDA device")
            cuda_stream = torch.cuda.ExternalStream(stream or 0, device=self.device)
            with torch.cuda.stream(cuda_stream), torch.autocast("cuda", enabled=False):
                r = torch.as_tensor(_View(radius, edges, "<f8"), device=self.device)
                z = torch.as_tensor(_View(types, edges, "<i4"), device=self.device)
                if r.data_ptr() != radius or z.data_ptr() != types:
                    raise RuntimeError("Expected borrowed GPU edge arrays")
                self.buffers = self.network(r, z)
                v0, v1 = self.buffers
                for v, width in ((v0, 512), (v1, 1280)):
                    if (v.shape != (2, edges, width) or v.dtype != torch.float32
                            or v.device != self.device or not v.is_contiguous()):
                        raise RuntimeError("Expected contiguous FP32 radial packets")
                out0[0], out1[0] = v0.data_ptr(), v1.data_ptr()
            return 0
        except BaseException as exc:
            self.error = exc
            return 1

    def compute(self, fn, generation, positions, num_edges):
        if self.begin(num_edges, self.callback) != 0:
            raise RuntimeError("Invalid graph or nested radial network evaluation")
        try:
            fn(generation, positions)
        finally:
            stages = self.end()
            self.buffers = None
            if self.error is not None:
                err, self.error = self.error, None
                raise RuntimeError("Failed to compute MP-0 network radials") from err
        if stages != 15:
            raise RuntimeError(f"Incomplete forward/reverse radial execution: {stages:#x}")
        self.calls += 1
