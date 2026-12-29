"""Interleaved FP32 timing for the first projection, gathers and SiLU."""
from statistics import median

import torch

from cutlass_mlp import extension
from split_mlp import _combine


def measure(n, refine, save):
    op = extension()
    a, w, b, h, bias = [torch.randn(*shape, device='cuda') * 0.2 for shape in
                        [(n,128), (256,128), (42500,512), (1500,256), (256,)]]
    s, t, c = [torch.randint(k, (n,), device='cuda') for k in (42500,42500,1500)]
    if not refine:
        c = c[:0]
    pre = a.new_empty((n,256)) if save else a.new_empty(0)
    z = torch.empty((n,256), device='cuda')
    y = a.new_empty((2,n,128))
    out = torch.empty_like(y)

    def original():
        torch.mm(a,w.T,out=z)
        _combine[(n,)](z,b,h,bias,s,t,c,y,n,128,refine,save,num_warps=2)

    def fused():
        op.run(a,w,b,h,bias,s,t,c,out,pre)

    for _ in range(10):
        original()
        fused()
    torch.testing.assert_close(out,y,atol=1e-5,rtol=1e-4)
    if save:
        torch.testing.assert_close(pre,z,atol=1e-5,rtol=1e-4)
    timer = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = {original: [], fused: []}
    for i in range(30):
        for fn in ((original,fused) if i%2 else (fused,original)):
            timer[0].record()
            for _ in range(10):
                fn()
            timer[1].record()
            timer[1].synchronize()
            times[fn].append(timer[0].elapsed_time(timer[1])/10)
    print(n, int(refine), int(save), *(round(median(t),6) for t in times.values()), flush=True)


if __name__ == '__main__':
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('rows refine replay separate_ms fused_ms')
    for n in (3144, 25152, 65536, 131072):
        for refine in (False, True):
            for save in (False, True):
                measure(n,refine,save)
