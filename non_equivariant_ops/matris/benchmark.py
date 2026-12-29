"""Single-process benchmark of frozen MatRIS 4M E/F/S on fixed crystal graphs.

Report synchronized wall time per model call. Prebuilding the neighbor lists,
compilation, warmup, changing schedulers, validation and copying results back
to the CPU are outside the timer. MatRIS batching and geometry are inside it.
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
import subprocess
import sys
from time import perf_counter_ns

import torch
from ase.build import bulk
from matris.model import MatRIS
from pymatgen.io.ase import AseAtomsAdaptor

from matris_stream import enable_streaming, disable_streaming


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='matris_4m_matpes_pbev2')
    parser.add_argument('--device', choices=['cuda', 'cpu'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--mode', choices=['fast', 'torch'])
    parser.add_argument('--include-torch', action='store_true', help='Add eager control to fast runs')
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4],
                        help='Repeat both cubic cells by this much on each axis')
    parser.add_argument('--tiles', type=int, nargs='+', default=[2048, 8192, 32768])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--output', type=Path, default=Path('measurements.json'))
    parser.add_argument('--rtol', type=float, default=1e-4)
    parser.add_argument('--atol', type=float, nargs=3, default=[1e-5, 5e-4, 2e-3],
                        metavar=('EV_ATOM', 'EV_ANGSTROM', 'GPA'))
    args = parser.parse_args()
    args.mode = args.mode or ('fast' if args.device == 'cuda' else 'torch')
    if args.mode == 'fast' and args.device != 'cuda':
        parser.error('fast requires CUDA')
    if min(*args.sizes, *args.tiles, args.threads, args.warmup, args.repeat) < 1:
        parser.error('Sizes, tiles, threads, warmup and repeat must all be positive')
    if any(not math.isfinite(t) or t < 0 for t in [args.rtol, *args.atol]):
        parser.error('Invalid tolerance')
    if len(set(args.tiles)) != len(args.tiles) or len(set(args.sizes)) != len(args.sizes):
        parser.error('Specify unique tiles and sizes')
    return args


def build_graphs(model, scale, device):
    graphs = []
    for seed, (element, crystal, a) in enumerate([('Si', 'diamond', 5.43), ('Cu', 'fcc', 3.61)]):
        atoms = bulk(element, crystal, a=a, cubic=True).repeat((scale,) * 3)
        atoms.rattle(0.015, seed=seed)
        graph = model.graph_converter(AseAtomsAdaptor.get_structure(atoms), mode='torch')
        graphs.append(graph.to(device))
    return graphs


def snapshot():
    """Record other processes visible to the driver on the selected GPU."""
    try:
        gpu = str(torch.cuda.get_device_properties(0).uuid)
        uuid = gpu if gpu.startswith('GPU-') else 'GPU-' + gpu
        cmd = ['nvidia-smi', '-i', uuid, '--query-compute-apps=pid,used_memory',
               '--format=csv,noheader,nounits']
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True,
                                       timeout=8).strip().splitlines()
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None


def detached(result, intensive):
    e = result['e'].detach().reshape(-1)
    if not intensive:
        e = e / result['atoms_per_graph'].reshape(-1)
    return (e.cpu(), torch.cat(result['f']).detach().cpu(),
            torch.stack(result['s']).detach().cpu())


def validate(observed, reference, row, args):
    for key, x, y, atol in zip(['energy_eV_atom', 'force_eV_A', 'stress_GPa'],
                                observed, reference, args.atol):
        if x.shape != y.shape or not torch.isfinite(x).all():
            raise ValueError(f'Invalid output for {key}')
        error = (x.double() - y.double()).abs().max().item()
        row['max_abs'][key] = max(row['max_abs'].get(key, 0.), error)
        if not torch.allclose(x, y, rtol=args.rtol, atol=atol):
            row['passed'] = False


def select(model, variant, args):
    if variant.startswith('tile_'):
        enable_streaming(model, tile_size=int(variant[5:]))
    else:
        disable_streaming(model)
    return 'torch' if variant == 'torch' else args.mode


def measure(model, args, scale):
    gpu = args.device == 'cuda'
    graphs = build_graphs(model, scale, args.device)
    n = sum(len(g.atomic_number) for g in graphs)
    case = dict(scale=scale, atoms=n, edges=sum(len(g.atom_graph) for g in graphs),
                angles=sum(len(g.line_graph) for g in graphs))
    variants = [args.mode] + [f'tile_{t}' for t in args.tiles]
    if args.include_torch and args.mode == 'fast':
        variants.append('torch')
    rows = {v: dict(times_ms=[], max_abs={}, passed=True) for v in variants}
    case['variants'] = rows
    print(f'{n} atoms, {case["edges"]} edges, {case["angles"]} angles', flush=True)

    def call(mode):
        return model(graphs, task='efs', mode=mode, tf32=False, activation_checkpoint=False)

    for v in variants:
        mode = select(model, v, args)
        for _ in range(args.warmup):
            call(mode)
        if gpu:
            torch.cuda.synchronize()
        print('  warm', v, flush=True)

    # Use the same untimed FP32 reference for every validation, including
    # repeated calls to the reference itself (CUDA reductions can vary).
    ref = detached(call(select(model, args.mode, args)), model.is_intensive)
    if gpu:
        case['gpu_clients_start'] = snapshot()
    for r in range(args.repeat):
        offset = r % len(variants)
        order = variants[offset:] + variants[:offset]
        if (r // len(variants)) % 2:
            order.reverse()
        for v in order:
            row = rows[v]
            mode = select(model, v, args)
            if gpu:
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter_ns()
            result = call(mode)
            if gpu:
                torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            row['times_ms'].append(elapsed)
            if gpu:
                peak = torch.cuda.max_memory_allocated()
                row['peak_allocated_bytes'] = max(row.get('peak_allocated_bytes', 0), peak)
                row['peak_extra_bytes'] = max(row.get('peak_extra_bytes', 0), peak - base)
            validate(detached(result, model.is_intensive), ref, row, args)
            del result
    disable_streaming(model)
    if gpu:
        case['gpu_clients_end'] = snapshot()
    for v, row in rows.items():
        times = row['times_ms']
        ms = median(times)
        row.update(median_ms=ms, p90_ms=sorted(times)[math.ceil(0.90 * len(times)) - 1],
                   atoms_per_s=n * 1000 / ms,
                   speedup=median(rows[args.mode]['times_ms']) / ms)
        print(f'  {v}: {ms:.3f} ms, {row["atoms_per_s"]:.0f} atoms/s, '
              f'{row.get("peak_allocated_bytes", 0) / 2**30:.3f} GiB, '
              f'pass={row["passed"]}, max abs {row["max_abs"]}', flush=True)
    return case


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    model = MatRIS.load(args.checkpoint, device=args.device).eval().requires_grad_(False)
    weight = Path(args.checkpoint)
    meta = dict(torch=torch.__version__, python=platform.python_version(),
                checkpoint_sha256=sha256(weight.read_bytes()).hexdigest() if weight.is_file() else None,
                cuda=torch.version.cuda, threads=torch.get_num_threads(), pid=os.getpid(),
                tf32=False, dtype=str(next(model.parameters()).dtype),
                visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'),
                params=sum(p.numel() for p in model.parameters()))
    if args.device == 'cuda':
        meta.update(gpu=torch.cuda.get_device_name(0),
                    total_bytes=torch.cuda.get_device_properties(0).total_memory)
    report = dict(settings={k: v for k, v in vars(args).items() if k != 'output'},
                  environment=meta, cases=[], complete=False, passed=False)
    print(meta, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for scale in args.sizes:
        report['cases'].append(measure(model, args, scale))
        report['complete'] = len(report['cases']) == len(args.sizes)
        report['passed'] = report['complete'] and all(
            row['passed'] for case in report['cases'] for row in case['variants'].values())
        pending = args.output.with_suffix('.partial')
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        pending.replace(args.output)
    return report['passed']


if __name__ == '__main__':
    args = arguments()
    with redirect_stdout(sys.stderr):
        passed = run(args)
    sys.exit(0 if passed else 1)
