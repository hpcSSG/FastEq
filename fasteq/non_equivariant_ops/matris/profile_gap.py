"""Compare compiled MatRIS EFS with CUPTI kernel accounting, separate from timing."""
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import tempfile
from unittest.mock import patch

import torch
from torch.profiler import profile, ProfilerActivity, record_function

from bench_compile import arguments, prepare, measure, check_isolation, build_graphs


def tagged(name, fn):
    def wrapper(*a, **kw):
        with record_function('region/' + name):
            return fn(*a, **kw)

    return wrapper


def summarize(trace):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'trace.json'
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
    spans = [e for e in events if e.get('name', '').startswith('region/') and 'dur' in e]
    launches = {
        e['args']['correlation']: e
        for e in events
        if e.get('cat') in ('cuda_runtime', 'cuda_driver') and 'correlation' in e.get('args', {})
    }
    rows = defaultdict(lambda: [0, 0.0])
    names = defaultdict(lambda: [0, 0.0])
    kernels = sorted((e for e in events if e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    previous = None
    for e in kernels:
        host = launches.get(e['args']['correlation'])
        if not host:
            raise ValueError('Missing CUDA launch')
        tags = {r['name'][7:] for r in spans if r['ts'] <= host['ts'] < r['ts'] + r['dur']}
        phase = 'head' if 'head' in tags else 'forward'
        region = 'other'
        name = e['name']
        if '::mlp<' in name:
            region = 'refine' if '::mlp<true' in name else 'attention'
            group = 'first_gemm'
        elif previous and previous[1] == 'first_gemm' and 'gemm' in name.lower():
            region = previous[0]
            group = 'second_gemm'
        elif '_tail' in name:
            if previous and previous[1] == 'second_gemm':
                region = previous[0]
            group = 'tail'
        elif 'gemm' in name.lower():
            group = 'other_gemm'
        else:
            group = 'other'
        previous = region, group
        for x in (rows[(phase, region, group)], names[(phase, name)]):
            x[0] += 1
            x[1] += e['dur'] / 1000
    if not rows:
        raise ValueError('CUPTI did not return any kernels')
    return {
        'groups': [
            dict(phase=p, region=r, op=o, count=c, ms=m) for (p, r, o), (c, m) in rows.items()
        ],
        'names': [dict(phase=p, kernel=n, count=c, ms=m) for (p, n), (c, m) in names.items()],
    }


def run():
    args = arguments()
    assert len(args.sizes) == 1
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with ExitStack() as stack:
        models, setup = prepare(args, stack)
        case = measure(models, args, args.sizes[0])
        assert all(v['passed'] for v in case['variants'].values())
        report = dict(
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            tile=args.tile,
            case=case,
            traces={},
        )
        args.output.write_text(json.dumps(report, indent=2))
        graphs = build_graphs(models['fast'], args.sizes[0], 'cuda')
        for name, model in models.items():
            head = model.force_stress_head
            stack.enter_context(patch.object(head, 'forward', tagged('head', head.forward)))

            def call():
                model(graphs, task='efs', mode='fast', tf32=False, activation_checkpoint=False)
                torch.cuda.synchronize()

            call()
            samples = []
            for _ in range(3):
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                    call()
                samples.append(summarize(trace))
            report['traces'][name] = samples
            print(
                name,
                [
                    (
                        p,
                        median(
                            sum(row['ms'] for row in s['groups'] if row['phase'] == p)
                            for s in samples
                        ),
                    )
                    for p in ('forward', 'head')
                ],
                flush=True,
            )
            args.output.write_text(json.dumps(report, indent=2))
        report['sole_gpu_client_end'] = check_isolation()
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    run()
