"""Optional GPU kernels for frozen MLP backward."""
from functools import lru_cache
import os
from pathlib import Path


@lru_cache(None)
def extension(first=False, derivative=False):
    from torch.utils.cpp_extension import load
    stem = 'cutlass_first_grad' if first else 'cutlass_grad'
    if first and derivative:
        raise ValueError('Derivative cache requires scatter_grad')
    flags = ['-DFASTEQ_DERIVATIVE'] if derivative else []
    return load(name='matris_' + stem + ('_deriv' if derivative else ''),
                sources=[str(Path(__file__).with_name(stem + '.cu'))],
                extra_include_paths=[os.environ['CUTLASS_INCLUDE_DIR']],
                extra_cuda_cflags=['-O3', '-lineinfo', *flags])
