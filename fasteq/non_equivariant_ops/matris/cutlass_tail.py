"""Build the optional FP32 refinement output projection."""
from functools import lru_cache
import os
from pathlib import Path


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load

    return load(
        name='matris_cutlass_tail',
        sources=[str(Path(__file__).with_name('cutlass_tail.cu'))],
        extra_include_paths=[os.environ['CUTLASS_INCLUDE_DIR']],
        extra_cuda_cflags=['-O3', '-lineinfo'],
    )
