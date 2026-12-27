"""Fused FP32 direct radial kernels for the MP-0 medium XL engine."""
import ctypes as ct
import statistics
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch
from .exact_radial import ExactRadial

_ROOT = Path(__file__).resolve().parent
_HEADER = "#include <cuda_runtime.h>\n#include <cmath>\n"
_FILES = ("hidden.cuh", "project.cuh", "radial_ops.cuh")
_BASE = dict(FE_HIDDEN_EDGES=32, FE_HIDDEN_THREADS=128,
             FE_PM=64, FE_PN=128, FE_PTM=4, FE_PTN=8)


def _source(config):
    source = [_HEADER] + [f"#define {k} {int(config[k])}" for k in _BASE]
    source += [(_ROOT / name).read_text(encoding="utf8") for name in _FILES]
    return "\n".join(source)


def _digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


@lru_cache(None)
def _compiler(device):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("Put nvcc on PATH to build the fused MP-0 radial kernels")
    target = "sm_%d%d" % torch.cuda.get_device_capability(device)
    version = subprocess.check_output([nvcc, "--version"], text=True)
    return nvcc, target, version


def _cache():
    return Path(os.getenv("XL_RADIAL_CACHE", "~/.cache/fasteq/mp0_radial")).expanduser()


@lru_cache(None)
def _compile(source, compiler, cache):
    nvcc, target, version = compiler
    flags = ["-std=c++17", "-O3", "--shared", "-Xcompiler=-fPIC", "-arch=" + target]
    key = _digest(source + version + str(flags))
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    libpath = cache / (key + ".so")
    if not libpath.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as build:
            temp = Path(build)
            cu = temp / "radial.cu"
            cu.write_text(source, encoding="utf8")
            so = temp / "radial.so"
            cmd = [nvcc, *flags, str(cu), "-o", str(so)]
            result = subprocess.run(cmd, stderr=subprocess.STDOUT, stdout=subprocess.PIPE, text=True)
            if result.returncode:
                raise RuntimeError("Fused radial compilation failed:\n" + result.stdout[-3000:])
            os.replace(cu, cache / (key + ".cu"))
            os.replace(so, libpath)
    lib = ct.CDLL(str(libpath))
    p = ct.c_void_p
    lib.fe_run.argtypes = [p, ct.c_int, p, p, p, ct.c_double, p, ct.c_float, ct.c_float, p, p, p, p, p, p]
    lib.fe_run.restype = ct.c_int
    lib.fe_expand.argtypes = [p, ct.c_int, ct.c_int, p, p, p, p, p]
    lib.fe_expand.restype = ct.c_int
    return lib


class CudaRadial(ExactRadial):
    """Inputs are trusted XL geometry buffers and zero-based sender types."""
    def __init__(self, model, *, impl="cuda", device="cuda"):
        super().__init__(model, device=device)
        if not (self.w.is_cuda and self.w.numel() == 10 and len(self.atomic_numbers) == 89):
            raise ValueError("Expected the MP-0 medium CUDA profile")
        self.impl = impl
        self.reuse = os.getenv("XL_RADIAL_REUSE", "0") == "1"
        self.packed = torch.cat([w for weights, _ in self.mlps for w in weights[:-1]], 0).contiguous()
        self.w1 = self.mlps[1][0][-1].contiguous()
        v = self.mlps[0][0][-1].double().reshape(1, 64, 4, 128)
        self.w0 = torch.einsum("sikc,kco->siko", v*self.h0.double()[:,None,None,:],
                              self.a0.double()).float().contiguous()
        self.params = (self.w.data_ptr(), self.prefactor, self.packed.data_ptr(),
                       self.mlps[0][1], self.mlps[1][1], self.w0.data_ptr(), self.w1.data_ptr())
        self.compiler = _compiler(self.w.device)
        self.init_stream = torch.cuda.current_stream(self.w.device)
        self.ready = self.init_stream.record_event()
        self.plans = {}
        if impl == "cuda":
            self.plans[0] = self._build(_BASE)
        elif impl == "uniform1d":
            from .radial_codegen import scheduling
            _, self.select_best, self.benchmark_sizes = scheduling()
            self.configs = [dict(_BASE, FE_HIDDEN_EDGES=h, FE_PM=m, FE_PN=n, FE_PTM=tm, FE_PTN=tn)
                            for h,m,n,tm,tn in [(32,64,128,4,8), (16,64,128,8,4),
                                                (16,32,128,4,8), (32,64,128,8,8),
                                                (16,32,64,4,8), (32,64,64,4,8)]]
            self.signature = dict(code=_digest(_source(_BASE) + Path(__file__).read_text() +
                                  (_ROOT/"radial_codegen.py").read_text()),
                                  compiler=self.compiler, gpu=torch.cuda.get_device_name(),
                                  sm=torch.cuda.get_device_properties(self.w.device).multi_processor_count)
            if os.environ.get("XL_RADIAL_TUNE", "1") == "0":
                self.plans[0] = self._build(self.configs[0])
        else:
            raise ValueError("Unsupported fused implementation")

    def _build(self, config):
        source = _source(config)
        if self.impl == "uniform1d":
            from .radial_codegen import lower
            source = lower(source, config)
        return _compile(source, self.compiler, _cache()), config

    def _select(self, r, t):
        if 0 in self.plans:
            return self.plans[0]
        n = len(r)
        bucket = next(b for b in (8192, 32768, 98304, 262144, 2**29) if n <= b)
        if bucket not in self.plans:
            def measure(plan, case):
                # Time the entire radial path, including grouping and both
                # projections. Do not retain the temporary outputs between runs.
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                for _ in range(2):
                    self._launch(plan, *case)
                times = []
                for _ in range(7):
                    start.record()
                    self._launch(plan, *case)
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end))
                return statistics.median(times)

            def bench(candidates):
                return self.benchmark_sizes(candidates, sizes=[n], actual_size=n,
                                            prepare_case=lambda size: (r,t), measure_case=measure)
            self.plans[bucket] = self.select_best(
                backend="cuda", phase="mp0_radial", signature=dict(self.signature, bucket=bucket),
                configs=self.configs, builder=self._build, benchmark=bench, cache_dir=_cache()/"tuning")
        return self.plans[bucket]

    def _launch(self, plan, r, t):
        lib, config = plan
        n = r.numel()
        m = config["FE_PM"]
        work = t.new_empty((2*n + (n+m-1)//m + 4*89,))
        h = self.packed.new_empty((2, 2, n, 64))
        a = h.new_empty((2, n, 512))
        b = h.new_empty((2, n, 1280))
        status = lib.fe_run(torch.cuda.current_stream().cuda_stream, n, r.data_ptr(), t.data_ptr(),
                            *self.params, work.data_ptr(), h.data_ptr(), a.data_ptr(), b.data_ptr())
        if status:
            raise RuntimeError(f"MP-0 fused CUDA launch failed with status {status}")
        return a, b

    @torch.no_grad()
    def __call__(self, distance, sender_type):
        if (distance.ndim != 1 or distance.device != self.w.device or distance.dtype != torch.float64
                or sender_type.device != self.w.device or sender_type.dtype != torch.int32
                or sender_type.shape != distance.shape or not sender_type.is_contiguous()
                or not distance.is_contiguous() or torch.cuda.current_device() != self.w.device.index
                or distance.numel() >= 2**29):
            raise ValueError("Expected contiguous FP64 radii and int32 XL types on the model CUDA device")
        if distance.numel() == 0:
            return tuple(self.packed.new_empty((2, 0, d)) for d in (512, 1280))
        stream = torch.cuda.current_stream()
        if stream != self.init_stream:
            stream.wait_event(self.ready)
        if self.reuse and distance.numel() >= 8192:
            # No quantization. R0 also depends on the sender type. Require
            # enough repeated pairs to pay for building and expanding tables.
            n = len(distance)
            radii, ids = torch.unique(distance, return_inverse=True)
            if 4 * len(radii) <= n:
                keys, inv = torch.unique(ids*89 + sender_type, return_inverse=True)
                if 4 * len(keys) <= n:
                    r, t = radii[keys // 89], (keys % 89).int()
                    plan = self._select(r, t)
                    v0, v1 = self._launch(plan, r, t)
                    y0 = v0.new_empty((2, n, 512))
                    y1 = v1.new_empty((2, n, 1280))
                    status = plan[0].fe_expand(stream.cuda_stream, n, len(r), inv.data_ptr(),
                                               v0.data_ptr(), v1.data_ptr(), y0.data_ptr(), y1.data_ptr())
                    if status:
                        raise RuntimeError(f"Radial expansion failed with status {status}")
                    return y0, y1
        return self._launch(self._select(distance, sender_type), distance, sender_type)
