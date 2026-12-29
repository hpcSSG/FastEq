"""Second GEMM + two LayerNorms + gate. Isolated refinement forward only."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from split_mlp import _tail
from cutlass_tail import extension


def measure(n):
    op = extension()

    def rand(*s):
        return torch.randn(*s, device='cuda')

    x = rand(2, n, 128)
    w = rand(2, 128, 128) / 128 ** 0.5
    bias = rand(2, 128) * 0.1
    cw, cb, gw, gb = [rand(128) * 0.1 for _ in range(4)]
    cw += 1
    gw += 1
    eps = 1.0e-5
    ref = x.new_empty(n, 128)
    out = torch.empty_like(ref)
    z = torch.empty_like(x)

    def original():
        torch.bmm(x, w.transpose(1, 2), out=z)
        _tail[(n,)](
            z, bias, cw, cb, gw, gb, None, ref, n, eps, 128, False, False, None, num_warps=1
        )

    def fused(m):
        op.run(m, x, w, bias, cw, cb, gw, gb, eps, out)

    calls = {'separate': original, 'fused32': lambda: fused(32), 'fused64': lambda: fused(64)}
    maximum = {}
    for name, call in calls.items():
        out.fill_(float('nan'))
        for _ in range(10):
            call()
        if name != 'separate':
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
            maximum[name] = (ref - out).abs().max().item()
    timer = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = {k: [] for k in calls}
    keys = list(calls)
    for i in range(30):
        order = keys[i % 3 :] + keys[: i % 3]
        if i % 2:
            order.reverse()
        for name in order:
            timer[0].record()
            for _ in range(10):
                calls[name]()
            timer[1].record()
            timer[1].synchronize()
            times[name].append(timer[0].elapsed_time(timer[1]) / 10)
    med = {k: median(v) for k, v in times.items()}
    print(n, med, maximum, flush=True)
    return dict(n=n, median_ms=med, max_abs=maximum, times_ms=times)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('tail.json'))
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = [measure(n) for n in (7, 127, 129, 3144, 25152, 65320, 65536, 131072)]
    args.output.write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                warmup=10,
                iters=10,
                repeat=30,
                tf32=False,
                cases=results,
            ),
            indent=2,
        )
        + '\n'
    )
