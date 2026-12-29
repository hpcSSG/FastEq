"""Standalone MatRIS CUDA E/F/S benchmark with separate CUDA event phase runs.

The primary measurement is synchronized wall time for one complete model call.
Only the additional phase runs install hooks. Forward includes batching and
geometry up to force_stress_head. Backward covers that head, including its
autograd call and stress processing. The medians need not add to wall time.
"""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

import torch
from matris.model import MatRIS

from benchmark import build_graphs, detached, snapshot, validate
from matris_stream import disable_streaming, enable_streaming


VARIANTS = ['fast', 'stream', 'fused', 'backward', 'both', 'optimized']


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='matris_4m_matpes_pbev2')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS + ['cached'], default=VARIANTS,
                        help='Configurations to time. Always includes the fast reference.')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 5])
    parser.add_argument('--tile', type=int, default=65536)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=24)
    parser.add_argument('--phase-repeat', type=int, default=5,
                        help='Extra calls per variant with CUDA event hooks, 0 disables.')
    parser.add_argument('--output', type=Path, default=Path('fusion.json'))
    parser.add_argument('--rtol', type=float, default=1e-4)
    parser.add_argument('--atol', type=float, nargs=3, default=[1e-5, 5e-4, 2e-3],
                        metavar=('EV_ATOM', 'EV_ANGSTROM', 'GPA'))
    args = parser.parse_args()
    if min(*args.sizes, args.tile, args.threads, args.warmup, args.repeat) < 1:
        parser.error('Sizes, tile, threads, warmup and repeat must be positive')
    if args.phase_repeat < 0:
        parser.error('Phase repeat must be nonnegative')
    if any(not math.isfinite(t) or t < 0 for t in [args.rtol, *args.atol]):
        parser.error('Invalid tolerance')
    for values in (args.sizes, args.variants):
        if len(set(values)) != len(values):
            parser.error('Specify unique sizes and variants')
    args.variants = ['fast'] + [v for v in args.variants if v != 'fast']
    return args


def select(model, variant, tile):
    disable_streaming(model)
    if variant == 'stream':
        enable_streaming(model, tile_size=tile)
    elif variant != 'fast':
        from matris_fusion import enable_fusion
        enable_fusion(model, tile_size=tile, variant=variant)


def schedule(variants, repeat):
    for r in range(repeat):
        offset = r % len(variants)
        order = variants[offset:] + variants[:offset]
        if (r // len(variants)) % 2:
            order.reverse()
        yield from order


def measure_phases(model, call, rows, args):
    start, pre, post = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    # Initialize the events ahead of the first measured call.
    for event in (start, pre, post):
        event.record()
    marks = []

    def before_head(module, inputs):
        pre.record()
        marks.append('pre')

    def after_head(module, inputs, output):
        post.record()
        marks.append('post')

    head = model.force_stress_head
    with head.register_forward_pre_hook(before_head), head.register_forward_hook(after_head):
        for v in schedule(args.variants, args.phase_repeat):
            select(model, v, args.tile)
            torch.cuda.synchronize()
            marks.clear()
            start.record()
            result = call()
            torch.cuda.synchronize()
            if marks != ['pre', 'post']:
                raise RuntimeError(f'Expected one force_stress_head call for {v}, saw {marks}')
            rows[v].setdefault('forward_times_ms', []).append(start.elapsed_time(pre))
            rows[v].setdefault('backward_times_ms', []).append(pre.elapsed_time(post))
            del result
    for row in rows.values():
        for phase in ('forward', 'backward'):
            row[f'{phase}_median_ms'] = median(row[f'{phase}_times_ms'])


def measure(model, args, scale):
    graphs = build_graphs(model, scale, 'cuda')
    n = sum(len(g.atomic_number) for g in graphs)
    rows = {v: dict(times_ms=[], max_abs={}, passed=True) for v in args.variants}
    case = dict(scale=scale, atoms=n, edges=sum(len(g.atom_graph) for g in graphs),
                angles=sum(len(g.line_graph) for g in graphs), variants=rows)
    print(f'{n} atoms, {case["edges"]} edges, {case["angles"]} angles', flush=True)

    def call():
        return model(graphs, task='efs', mode='fast', tf32=False, activation_checkpoint=False)

    # Warm fast first so the stream toggles preserve its compiled dispatcher.
    try:
        for v in args.variants:
            select(model, v, args.tile)
            for _ in range(args.warmup):
                call()
            torch.cuda.synchronize()
            print('  warm', v, flush=True)
        disable_streaming(model)
        ref = detached(call(), model.is_intensive)
        case['gpu_clients_start'] = snapshot()
        for v in schedule(args.variants, args.repeat):
            row = rows[v]
            select(model, v, args.tile)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter_ns()
            result = call()
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            peak = torch.cuda.max_memory_allocated()
            row['times_ms'].append(elapsed)
            row['peak_allocated_bytes'] = max(row.get('peak_allocated_bytes', 0), peak)
            row['peak_extra_bytes'] = max(row.get('peak_extra_bytes', 0), peak - base)
            validate(detached(result, model.is_intensive), ref, row, args)
            del result
        if args.phase_repeat:
            measure_phases(model, call, rows, args)
    finally:
        disable_streaming(model)
    case['gpu_clients_end'] = snapshot()
    for v, row in rows.items():
        times = row['times_ms']
        ms = median(times)
        row.update(median_ms=ms, p90_ms=sorted(times)[math.ceil(0.90 * len(times)) - 1],
                   atoms_per_s=n * 1000 / ms, speedup=median(rows['fast']['times_ms']) / ms)
        phases = (f'forward {row["forward_median_ms"]:.3f}, '
                  f'backward {row["backward_median_ms"]:.3f} ms, ' if args.phase_repeat else '')
        print(f'  {v}: {ms:.3f} ms, {phases}{row["peak_allocated_bytes"] / 2**30:.3f} GiB, '
              f'pass={row["passed"]}, max abs {row["max_abs"]}', flush=True)
    return case


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('bench_fusion.py requires CUDA')
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MatRIS.load(args.checkpoint, device='cuda').eval().requires_grad_(False)
    weight = Path(args.checkpoint)
    props = torch.cuda.get_device_properties(0)
    meta = dict(torch=torch.__version__, python=platform.python_version(),
                checkpoint_sha256=sha256(weight.read_bytes()).hexdigest() if weight.is_file() else None,
                cuda=torch.version.cuda, threads=torch.get_num_threads(), pid=os.getpid(),
                tf32=False, activation_checkpoint=False, dtype=str(next(model.parameters()).dtype),
                visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu=props.name,
                gpu_uuid=str(getattr(props, 'uuid', '')), total_bytes=props.total_memory,
                params=sum(p.numel() for p in model.parameters()))
    settings = {k: v for k, v in vars(args).items() if k != 'output'}
    settings.update(device='cuda', mode='fast')
    report = dict(settings=settings, environment=meta, cases=[], complete=False, passed=False)
    print(meta, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for scale in args.sizes:
        report['cases'].append(measure(model, args, scale))
        report['complete'] = len(report['cases']) == len(args.sizes)
        report['passed'] = report['complete'] and all(
            row['passed'] for case in report['cases'] for row in case['variants'].values())
        pending = args.output.with_name(args.output.name + '.partial')
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        pending.replace(args.output)
    return report['passed']


if __name__ == '__main__':
    args = arguments()
    with redirect_stdout(sys.stderr):
        passed = run(args)
    sys.exit(0 if passed else 1)
