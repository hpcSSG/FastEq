"""CUTLASS GEMM with an indexed MatRIS SiLU epilogue."""
from functools import lru_cache
import os
from pathlib import Path

import torch


@lru_cache(None)
def extension(derivative=False):
    from torch.utils.cpp_extension import load
    include = os.environ.get('CUTLASS_INCLUDE_DIR')
    if not include or not (Path(include) / 'cutlass/cutlass.h').is_file():
        raise RuntimeError('Set CUTLASS_INCLUDE_DIR to the CUTLASS include directory')
    flags = ['-DFASTEQ_DERIVATIVE'] if derivative else []
    return load(name='matris_cutlass_mlp' + ('_deriv' if derivative else ''),
                sources=[str(Path(__file__).with_suffix('.cu'))],
                extra_include_paths=[include], extra_cuda_cflags=['-O3', '-lineinfo', *flags])


if __name__ == '__main__':
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    op = extension()
    deriv = extension(derivative=True)
    for n in (0, 1, 7, 127, 128, 129, 3144, 25152, 65536):
        a, w, b, h, bias = [torch.randn(*shape, device='cuda') * 0.2 for shape in
                            [(n,128), (256,128), (517,512), (19,256), (256,)]]
        s, t, c = [torch.randint(k, (n,), device='cuda') for k in (517,517,19)]
        for refine in (False, True):
            z = a @ w.T
            if refine:
                z += h[c]
            z += b[t,:256]
            z += b[s,256:]
            z += bias
            expected = torch.nn.functional.silu(z).view(n,2,128).transpose(0,1)
            for save in (False, True):
                y = a.new_full((2,n,128),float('nan'))
                pre = torch.empty_like(z) if save else a.new_empty(0)
                op.run(a,w,b,h,bias,s,t,c if refine else c[:0],y,pre)
                if save:
                    torch.testing.assert_close(pre,z,rtol=1e-4,atol=1e-5)
                torch.testing.assert_close(y,expected,rtol=1e-4,atol=1e-5)
            deriv.run(a,w,b,h,bias,s,t,c if refine else c[:0],y,pre)
            reference = torch.ops.aten.silu_backward(torch.ones_like(z), z)
            torch.testing.assert_close(pre, reference, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-5)
        print(n, 'PASS', flush=True)
