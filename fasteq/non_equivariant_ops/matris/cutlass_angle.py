"""Optional CUTLASS projection for the fused attention VJP."""
from functools import lru_cache
import os
from pathlib import Path
from statistics import median

import torch


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    include = os.environ.get('CUTLASS_INCLUDE_DIR')
    if not include or not (Path(include) / 'cutlass/cutlass.h').is_file():
        raise RuntimeError('Set CUTLASS_INCLUDE_DIR to the CUTLASS include directory')
    return load(name='matris_cutlass_angle', sources=[str(Path(__file__).with_suffix('.cu'))],
                extra_include_paths=[include], extra_cuda_cflags=['-O3', '-lineinfo'])


def measure(op, a, b, dn, scale, out):
    """Interleave synchronized CUDA event samples of the two projection paths."""
    def original():
        torch.mm(a, b, out=out)
        out.addcmul_(dn, scale)

    def fused():
        op.project(a, b, dn, scale, out)

    calls = [original, fused]
    samples = {fn: [] for fn in calls}
    for _ in range(10):
        for fn in calls:
            fn()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(30):
        for fn in calls:
            start.record()
            for _ in range(10):
                fn()
            end.record()
            end.synchronize()
            samples[fn].append(start.elapsed_time(end) / 10)
        calls.reverse()
    print(len(a), 'median_ms', {fn.__name__: median(s) for fn, s in samples.items()})


if __name__ == '__main__':
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    op = extension()
    for n in (1, 7, 127, 128, 129, 3144, 25152, 65536, 131072):
        a, b, dn, scale = [torch.randn(*shape, device='cuda') for shape in
                            [(n, 512), (512, 128), (n, 128), (128,)]]
        out = torch.empty_like(dn)
        op.project(a, b, dn, scale, out)
        ref = torch.addcmul(a @ b, dn, scale)
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
        print(n, 'max_abs', (out-ref).abs().max().item(), flush=True)
        if n >= 3144:
            measure(op, a, b, dn, scale, out)
