"""CUDA FP32 checks for streamed MatRIS 4M inference and its input derivatives."""

import argparse
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if __name__ == '__main__':
        raise
    raise unittest.SkipTest(f'Optional dependency unavailable: {exc.name}') from exc


def compare(name, observed, expected, atol):
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=atol,
                               msg=lambda detail: f'{name}: {detail}')
    print(f'  {name} max_abs={(observed - expected).abs().max().item():.6g}', flush=True)


def check_split(block, refine, grad_mode=None):
    from split_mlp import SplitMLP

    layer = block.refine_block_line_graph if refine else block.attn_block_line_graph
    module = layer.edge_nonlinear_update
    print('SplitMLP', 'refinement' if refine else 'attention', flush=True)

    def features(n):
        return torch.randn(n, 128, device='cuda', requires_grad=True)

    # Repeated, strided indices, with unused rows in the bond and atom tables.
    angles, bonds = features(79), features(23)
    atoms = features(7) if refine else None
    src, dst = torch.randint(21, (len(angles), 2), device='cuda').unbind(1)
    centers = torch.randint(6, (len(angles),), device='cuda') if refine else None
    parts = [angles, atoms[centers]] if refine else [angles]
    x = torch.cat([*parts, bonds[dst], bonds[src]], dim=1)
    expected = module(x, fast=False, training=False, tf32=False)
    dy = torch.randn_like(expected)
    inputs = (angles, bonds, atoms) if refine else (angles, bonds)
    grads = torch.autograd.grad(expected, inputs, dy)

    with torch.no_grad():
        forward = SplitMLP(module, bonds, atoms)
        reverse = SplitMLP(module, bonds, atoms, grad_mode=grad_mode)
        if bonds.is_cuda and not (forward.cuda and reverse.cuda):
            raise RuntimeError('SplitMLP is using the fallback instead of its Triton kernels')
        values, replays, da = [], [], []
        for i in range(0, len(angles), 31):
            rows = slice(i, i + 31)
            args = angles[rows], src[rows], dst[rows], centers[rows] if refine else None
            values.append(forward.forward(*args))
            y, cache = reverse.replay(*args)
            replays.append(y)
            da.append(reverse.vjp(cache, dy[rows]))
        db, dh = reverse.finish()
        compare('forward', torch.cat(values), expected, 2e-5)
        compare('replay', torch.cat(replays), expected, 2e-5)
        for name, got, ref in zip(('dangles', 'dbonds', 'datoms'), (torch.cat(da), db, dh), grads):
            assert ref.abs().max() > 0, f'No reference gradient for {name}'
            compare(name, got, ref, 5e-5)


def sparse_graph(model):
    from ase import Atoms
    from pymatgen.io.ase import AseAtomsAdaptor

    # Opposite images share an undirected ID. Longer bonds have no angles.
    atoms = Atoms('Si3', positions=[[0., 0., 0.], [1.15, 2.35, .3], [.5, 4.7, .65]],
                  cell=[3.7, 17., 17.], pbc=True)
    graph = model.graph_converter(AseAtomsAdaptor.get_structure(atoms), mode='torch')
    order = torch.randperm(len(graph.line_graph), generator=torch.Generator().manual_seed(17))
    graph.line_graph = graph.line_graph[order]
    assert 0 < graph.line_graph[:, 1].unique().numel() < len(graph.undirected2directed)
    assert (graph.line_graph[:, 1] == graph.line_graph[:, 3]).any()
    return graph


def evaluate(model, graphs, tile, variant):
    from benchmark import detached
    import matris_fusion
    import matris_stream

    original = model.forward_core, model._compiled_forward
    if variant == 'stream':
        matris_stream.enable_streaming(model, tile_size=tile)
        owner, name = matris_stream, '_normalize_in_place'
    else:
        if variant.endswith('_compile'):
            from compile_fusion import enable_compiled_fusion
            enable_compiled_fusion(model, tile_size=tile, variant=variant.removesuffix('_compile'))
        else:
            matris_fusion.enable_fusion(model, tile_size=tile, variant=variant)
        owner, name = ((matris_stream, '_normalize_in_place') if variant == 'backward'
                       else (matris_fusion, '_probabilities'))
    try:
        with patch.object(owner, name, wraps=getattr(owner, name)) as normalize:
            def before_derivatives(*_):
                assert normalize.call_count == 2 * len(model.interaction_block)
                normalize.side_effect = AssertionError('Backward regenerated attention probabilities')

            handle = model.force_stress_head.register_forward_pre_hook(before_derivatives)
            try:
                result = model([g.to('cuda') for g in graphs], task='efs', mode='fast',
                               tf32=False, activation_checkpoint=False)
                assert normalize.side_effect is not None, 'Force/stress head was bypassed'
                return detached(result, model.is_intensive)
            finally:
                handle.remove()
    finally:
        matris_stream.disable_streaming(model)
        assert (model.forward_core, model._compiled_forward) == original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='matris_4m_matpes_pbev2')
    parser.add_argument('--variants', nargs='+',
                        choices=('fused', 'backward', 'both', 'optimized', 'cached',
                                 'optimized_compile', 'cached_compile', 'gate', 'gate_compile',
                                 'cutlass', 'cutlass_compile', 'epilogue', 'epilogue_compile',
                                 'epilogue_replay', 'epilogue_replay_compile', 'tail', 'tail_compile',
                                 'speed', 'speed_compile', 'scatter_grad', 'scatter_grad_compile',
                                 'gate_grad', 'gate_grad_compile', 'first_grad', 'first_grad_compile'),
                        default=['both', 'optimized', 'cached'])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    from benchmark import build_graphs
    from matris.model import MatRIS

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    model = MatRIS.load(args.checkpoint, device='cuda').eval().requires_grad_(False)
    if any(name not in ('both', 'fused', 'backward') for name in args.variants):
        for refine in (False, True):
            check_split(model.interaction_block[0], refine)
    from matris_fusion import _GRAD
    for mode in _GRAD:
        if mode in args.variants or mode + '_compile' in args.variants:
            print('Checking refinement VJP', mode, flush=True)
            check_split(model.interaction_block[0], True, grad_mode=mode)
    for graphs, tile in ((build_graphs(model, 1, 'cpu'), 257), ([sparse_graph(model)], 7)):
        n = sum(len(g.line_graph) for g in graphs)
        print(f'angles={n} tile={tile} tail={n % tile}', flush=True)
        assert n > tile and n % tile
        reference = evaluate(model, graphs, tile, 'stream')
        assert all(torch.isfinite(v).all() and v.abs().max() > 0 for v in reference)
        for variant in args.variants:
            print(variant, flush=True)
            actual = evaluate(model, graphs, tile, variant)
            for key, x, y, tol in zip(('eV/atom', 'eV/A', 'GPa'), actual, reference,
                                      (1e-5, 5e-4, 2e-3)):
                compare(key, x, y, tol)
    print('PASS', flush=True)


if __name__ == '__main__':
    main()
