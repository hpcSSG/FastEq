"""Count CUDA kernel executions in one warmed MatRIS EFS call per variant.

Use CUPTI traces only for counts. Timing is separately measured by bench_fusion.py.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import torch
from torch.profiler import profile, ProfilerActivity

from bench_fusion import MatRIS, build_graphs, select, disable_streaming, snapshot


def kernel_counts(call):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        result = call()
        torch.cuda.synchronize()
    del result
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'trace.json'
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())['traceEvents']
    kernels = Counter(e['name'] for e in events if e.get('cat') == 'kernel')
    if not kernels:
        raise RuntimeError('No GPU kernels in CUPTI trace')
    return dict(total=sum(kernels.values()), by_name=dict(kernels.most_common()))


def run(args):
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MatRIS.load(args.checkpoint, device='cuda').eval().requires_grad_(False)
    graphs = build_graphs(model, args.scale, 'cuda')
    report = dict(tile=args.tile, gpu=torch.cuda.get_device_name(),
                  uuid=str(torch.cuda.get_device_properties(0).uuid),
                  atoms=sum(len(g.atomic_number) for g in graphs),
                  angles=sum(len(g.line_graph) for g in graphs), variants={})

    def call():
        return model(graphs, task='efs', mode='fast', tf32=False, activation_checkpoint=False)

    try:
        for name in args.variants:
            select(model, name, args.tile)
            for _ in range(3):
                call()
            counts = kernel_counts(call)
            print(name, counts['total'], flush=True)
            report['variants'][name] = counts
    finally:
        disable_streaming(model)
    report['clients'] = snapshot()
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='MatRIS_4M_MatPES_PBEv2.pth.tar')
    parser.add_argument('--scale', type=int, default=5)
    parser.add_argument('--tile', type=int, default=65536)
    parser.add_argument('--variants', nargs='+', default=[
        'fast', 'stream', 'fused', 'backward', 'both', 'optimized', 'cached'])
    parser.add_argument('--output', type=Path, default=Path('kernel_counts.json'))
    run(parser.parse_args())
