"""Optional GPU kernels for frozen MLP backward."""
from functools import lru_cache
import os
from pathlib import Path


@lru_cache(None)
def extension(first=False):
    from torch.utils.cpp_extension import load
    stem = 'cutlass_first_grad' if first else 'cutlass_grad'
    return load(name='matris_' + stem, sources=[str(Path(__file__).with_name(stem + '.cu'))],
                extra_include_paths=[os.environ['CUTLASS_INCLUDE_DIR']],
                extra_cuda_cflags=['-O3', '-lineinfo'])
