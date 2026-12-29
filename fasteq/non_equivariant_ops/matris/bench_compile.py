"""Compare MatRIS EFS inference with and without compilation of the fused core.

Each variant keeps one frozen model and dispatcher across all shapes. First-call
time includes lazy setup on that shape and may reuse disk or process caches.
Only the interleaved, synchronized calls after warmup contribute to latency
and peak allocation. Extra CUDA event calls time the force/stress head.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import torch
from torch._dynamo.utils import counters

from bench_fusion import MatRIS, build_graphs, detached, disable_streaming, schedule, snapshot, validate
from matris_fusion import enable_fusion


VARIANTS = ['fast', 'optimized', 'optimized_compile', 'cached', 'cached_compile']


# All three switches are tested on top of compact_fold.
CACHE_MODES = {
    'prepack': (True, False, False),
    'derivative': (False, True, False),
    'norm': (False, False, True),
    'prepack_derivative': (True, True, False),
    'prepack_norm': (True, False, True),
    'derivative_norm': (False, True, True),
    'prepack_derivative_norm': (True, True, True),
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='matris_4m_matpes_pbev2')
    parser.add_argument('--variants', nargs='+',
                        choices=VARIANTS + [k + '_compile' for k in CACHE_MODES] + ['gate', 'gate_compile', 'cutlass', 'cutlass_compile',
                                            'epilogue', 'epilogue_compile',
                                            'epilogue_replay', 'epilogue_replay_compile',
                                            'tail', 'tail_compile', 'speed', 'speed_compile',
                                            'scatter_grad', 'scatter_grad_compile',
                                            'compact_compile', 'unique_compile', 'combined_compile',
                                            'fold_compile', 'compact_fold_compile', 'combined_fold_compile',
                                            'gate_grad', 'gate_grad_compile', 'first_grad', 'first_grad_compile'],
                        default=VARIANTS)
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 5])
    parser.add_argument('--tile', type=int, default=65536)
    parser.add_argument('--gate-tiles', type=int, nargs='+', default=[],
                        help='Also benchmark compiled gate with each listed tile size')
    parser.add_argument('--speed-tiles', type=int, nargs='+', default=[],
                        help='Also benchmark compiled speed with each listed tile size')
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--phase-repeat', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('compile.json'))
    args = parser.parse_args()
    if min(*args.sizes, args.tile, args.warmup, args.repeat) < 1 or args.phase_repeat < 0:
        parser.error('Positive sizes, tile, warmup and repeat, nonnegative phase-repeat required')
    if any(len(set(seq)) != len(seq) for seq in (args.sizes, args.variants, args.gate_tiles,
                                                 args.speed_tiles)):
        parser.error('Duplicate sizes, variants or tile sizes')
    if any(t <= 0 for t in args.gate_tiles + args.speed_tiles):
        parser.error('Positive tile sizes required')
    args.variants = ['fast'] + [v for v in args.variants if v != 'fast']
    args.variants.extend(f'gate_{t}_compile' for t in args.gate_tiles)
    args.variants.extend(f'speed_{t}_compile' for t in args.speed_tiles)
    args.rtol, args.atol = 1e-4, [1e-5, 5e-4, 2e-3]
    return args


def counts():
    return dict(unique_graphs=counters['stats']['unique_graphs'],
                graph_break=sum(counters['graph_break'].values()))


def delta(before):
    return {key: value - before[key] for key, value in counts().items()}


def check_isolation():
    clients = snapshot()
    if not clients or [int(s.split(',')[0]) for s in clients] != [os.getpid()]:
        raise RuntimeError('Could not confirm a single benchmark process on the chosen GPU')
    return True


def prepare(args, stack):
    models, setup = {}, {}
    for name in args.variants:
        model = MatRIS.load(args.checkpoint, device='cuda').eval().requires_grad_(False)
        if models:
            ref, state = models['fast'].state_dict(), model.state_dict()
            if ref.keys() != state.keys() or any(not torch.equal(v, state[k]) for k, v in ref.items()):
                raise ValueError(f'{name} has different weights')
        torch.cuda.synchronize()
        t0 = perf_counter_ns()
        if name != 'fast':
            stack.callback(disable_streaming, model)
            if name.endswith('_compile'):
                from compile_fusion import enable_compiled_fusion
                variant = name.removesuffix('_compile')
                tile = args.tile
                prefix, _, count = variant.rpartition('_')
                if prefix in ('gate', 'speed') and count.isdecimal():
                    tile = int(count)
                    variant = prefix
                pack, deriv, norm = CACHE_MODES.get(variant, (False, False, False))
                if variant in CACHE_MODES:
                    variant = 'compact_fold'
                base = variant.removesuffix('_fold')
                compact = base in ('compact', 'combined')
                unique = base in ('unique', 'combined')
                fold = variant.endswith('fold')
                enable_compiled_fusion(model, tile_size=tile,
                                       variant='scatter_grad' if compact or unique or fold else variant,
                                       compact=compact, unique=unique, fold=fold, prepack=pack,
                                       derivative_cache=deriv, norm_cache=norm)
            else:
                enable_fusion(model, tile_size=args.tile, variant=name)
        torch.cuda.synchronize()
        setup[name] = (perf_counter_ns() - t0) / 1e6
        print(f'{name} dispatcher setup {setup[name]:.2f} ms', flush=True)
        models[name] = model
    return models, setup


def phases(models, call, rows, args):
    start, pre, post = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    for event in (start, pre, post):
        event.record()
    marks = []

    def before(*_):
        pre.record()
        marks.append('pre')

    def after(*_):
        post.record()
        marks.append('post')

    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(model.force_stress_head.register_forward_pre_hook(before))
            stack.enter_context(model.force_stress_head.register_forward_hook(after))
        for name in schedule(args.variants, args.phase_repeat):
            marks.clear()
            torch.cuda.synchronize()
            start.record()
            result = call(name)
            torch.cuda.synchronize()
            if marks != ['pre', 'post']:
                raise RuntimeError(f'Missing force/stress timing boundary for {name}')
            rows[name].setdefault('forward_times_ms', []).append(start.elapsed_time(pre))
            rows[name].setdefault('backward_times_ms', []).append(pre.elapsed_time(post))
            del result
    for row in rows.values():
        for phase in ('forward', 'backward'):
            row[f'{phase}_median_ms'] = median(row[f'{phase}_times_ms'])


def measure(models, args, scale):
    graphs = build_graphs(models['fast'], scale, 'cuda')
    rows = {v: dict(times_ms=[], max_abs={}, passed=True) for v in models}
    case = dict(scale=scale, atoms=sum(len(g.atomic_number) for g in graphs),
                edges=sum(len(g.atom_graph) for g in graphs),
                angles=sum(len(g.line_graph) for g in graphs), variants=rows)
    print(f'{case["atoms"]} atoms, {case["angles"]} angles', flush=True)

    def call(name):
        return models[name](graphs, task='efs', mode='fast', tf32=False, activation_checkpoint=False)

    for name, row in rows.items():
        print(f'  first call {name}', flush=True)
        before = counts()
        torch.cuda.synchronize()
        t0 = perf_counter_ns()
        first = call(name)
        torch.cuda.synchronize()
        row['first_call_ms'] = (perf_counter_ns() - t0) / 1e6
        row['first_dynamo'] = delta(before)
        if name == 'fast':
            ref = detached(first, models[name].is_intensive)
        row['first_check'] = dict(passed=True, max_abs={})
        validate(detached(first, models[name].is_intensive), ref, row['first_check'], args)
        row['passed'] = row['first_check']['passed']
        del first
        print(f'  {name} {row["first_call_ms"]:.2f} ms {row["first_dynamo"]}', flush=True)
        before = counts()
        for _ in range(args.warmup):
            call(name)
        torch.cuda.synchronize()
        row['warmup_dynamo'] = delta(before)

    case['sole_gpu_client_start'] = check_isolation()
    for name in schedule(args.variants, args.repeat):
        row = rows[name]
        before = counts()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter_ns()
        result = call(name)
        torch.cuda.synchronize()
        row['times_ms'].append((perf_counter_ns() - t0) / 1e6)
        peak = torch.cuda.max_memory_allocated()
        row['peak_allocated_bytes'] = max(row.get('peak_allocated_bytes', 0), peak)
        row['peak_extra_bytes'] = max(row.get('peak_extra_bytes', 0), peak - base)
        steady = row.setdefault('timed_dynamo', {})
        for k, v in delta(before).items():
            steady[k] = steady.get(k, 0) + v
        validate(detached(result, models[name].is_intensive), ref, row, args)
        del result
    if args.phase_repeat:
        before = counts()
        phases(models, call, rows, args)
        case['phase_dynamo'] = delta(before)
    case['sole_gpu_client_end'] = check_isolation()
    for name, row in rows.items():
        ms = median(row['times_ms'])
        row.update(median_ms=ms, p90_ms=sorted(row['times_ms'])[math.ceil(0.9 * args.repeat) - 1],
                   atoms_per_s=case['atoms'] * 1000 / ms, speedup=median(rows['fast']['times_ms']) / ms)
        eager = name.removesuffix('_compile')
        if eager != name and eager in rows:
            row['speedup_vs_eager'] = median(rows[eager]['times_ms']) / ms
        parts = (f'fwd {row["forward_median_ms"]:.3f}, head {row["backward_median_ms"]:.3f} ms, '
                 if args.phase_repeat else '')
        print(f'  {name} {ms:.3f} ms, {parts}peak {row["peak_allocated_bytes"]/2**30:.3f} GiB, '
              f'increment {row["peak_extra_bytes"]/2**30:.3f} GiB, {row["timed_dynamo"]}, '
              f'pass={row["passed"]}, errors={row["max_abs"]}', flush=True)
    return case


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        models, setup = prepare(args, stack)
        p = Path(args.checkpoint)
        props = torch.cuda.get_device_properties(0)
        meta = dict(torch=torch.__version__, python=platform.python_version(),
                    checkpoint_sha256=sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
                    cuda=torch.version.cuda, threads=torch.get_num_threads(), gpu=props.name,
                    tf32=False, activation_checkpoint=False, total_bytes=props.total_memory,
                    dtype=str(next(models['fast'].parameters()).dtype),
                    params=sum(t.numel() for t in models['fast'].parameters()),
                    resident_models=len(models), weights_equal=True)
        settings = {k: v for k, v in vars(args).items() if k != 'output'}
        settings.update(checkpoint=p.name, device='cuda', mode='fast')
        report = dict(settings=settings, environment=meta, setup_ms=setup,
                      cases=[], complete=False, passed=False)
        print(meta, flush=True)
        for scale in args.sizes:
            report['cases'].append(measure(models, args, scale))
            report['complete'] = len(report['cases']) == len(args.sizes)
            report['passed'] = report['complete'] and all(
                row['passed'] for case in report['cases'] for row in case['variants'].values())
            pending = args.output.with_name(args.output.name + '.partial')
            pending.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            pending.replace(args.output)
    return report['passed']


if __name__ == '__main__':
    raise SystemExit(0 if run(arguments()) else 1)
