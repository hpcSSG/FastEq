"""Isolate one real MatRIS line-attention block for Nsight Compute range replay."""
import argparse
from unittest.mock import patch

import torch
from bench_fusion import MatRIS, build_graphs, disable_streaming
from matris_fusion import _CudaAttention, enable_fusion


class Captured(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('optimized', 'gate', 'cutlass', 'epilogue',
                                              'epilogue_replay'), required=True)
    parser.add_argument('--checkpoint', default='MatRIS_4M_MatPES_PBEv2.pth.tar')
    parser.add_argument('--scale', type=int, default=5)
    parser.add_argument('--tile', type=int, default=65536)
    parser.add_argument('--forward-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MatRIS.load(args.checkpoint, device='cuda').eval().requires_grad_(False)
    graphs = build_graphs(model, args.scale, 'cuda')
    inputs = []

    def capture(*values):
        inputs.extend(values)
        raise Captured

    enable_fusion(model, args.tile, args.variant)
    try:
        with patch.object(_CudaAttention, 'apply', capture):
            model(graphs, task='efs', mode='fast', tf32=False, activation_checkpoint=False)
    except Captured:
        pass
    finally:
        disable_streaming(model)
    if len(inputs) != 9:
        raise RuntimeError('Failed to capture the first attention layer')
    b, a = (t.detach().requires_grad_() for t in inputs[5:7])
    inputs[5:7] = b, a
    # Fixed incoming adjoints exercise both source/target pools and the residual.
    grads = tuple(torch.randn_like(t) for t in (b, b, a))

    def run():
        outputs = _CudaAttention.apply(*inputs)
        if args.forward_only:
            return outputs
        return torch.autograd.grad(outputs, (b, a), grads)

    for _ in range(4):
        run()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.profiler.profile():
        results = run()
        torch.cuda.synchronize()
    print(args.variant, 'angles', len(a), 'peak_extra_bytes',
          torch.cuda.max_memory_allocated() - base, flush=True)
    assert all(t.isfinite().all() for t in results)


if __name__ == '__main__':
    main()
