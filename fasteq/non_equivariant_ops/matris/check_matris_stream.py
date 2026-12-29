"""Compare tiled MatRIS inference and its geometry derivatives to upstream on CPU."""

import unittest
from unittest.mock import patch

try:
    import torch
    from matris.graph import RadiusGraph
    from matris.graph.converter import build_graph_tensors
    from matris.model.model import MatRIS
    from matris.model.processgraph import process_graphs
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"Optional MatRIS dependency unavailable: {exc.name}") from exc

import matris_stream


def _graph(periodic):
    # Opposite periodic images of an atom give distinct directions with the same
    # undirected bond ID. Other bonds contribute angles at both end atoms.
    cell = torch.diag(torch.tensor([3.7 if periodic else 16., 16., 16.]))
    xyz = torch.tensor([[0., 0., 0.], [0.45, 1.8, 0.1]])
    i, j, shift = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(-1, 2)).T
    images = torch.zeros(len(i), 3)
    images[:, 0] = shift
    lengths = torch.linalg.vector_norm(xyz[i] - xyz[j] - images @ cell, dim=1)
    keep = (lengths > 0) & (lengths < 6)
    atom, d2u, u2d, line = build_graph_tensors(
        2, i[keep], j[keep], images[keep], lengths[keep], line_cutoff=4.)
    # Interleave source and target groups across tile boundaries.
    rows = torch.randperm(len(line), generator=torch.Generator().manual_seed(17))
    graph = RadiusGraph(
        graph_id=None, mp_id=None, composition=None, atomic_number=torch.tensor([6, 8]),
        atom_frac_coord=xyz / cell.diag(), lattice=cell, neighbor_image=images[keep],
        atom_graph=atom, atom_graph_cutoff=6., line_graph=line[rows], line_graph_cutoff=4.,
        directed2undirected=d2u, undirected2directed=u2d)
    batch = process_graphs([graph], compute_stress=False)
    for key in ("edge_lengths", "unit_edge_vectors"):
        batch[key] = batch[key].detach().requires_grad_()
    return batch


def _derivatives(outputs, batch):
    geometry = batch["edge_lengths"], batch["unit_edge_vectors"]
    # The empty line graph may leave directions disconnected.
    return torch.autograd.grad(outputs[2].sum(), geometry, allow_unused=True,
                               materialize_grads=True)


class MatRISStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def _compare(self, tile, periodic=True):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(44)
            model = MatRIS(num_layers=2, node_feat_dim=8, edge_feat_dim=8,
                           three_body_feat_dim=8, mlp_hidden_dims=(8,),
                           three_body_expansion="fourier", norm_type="layer")
            model.eval().requires_grad_(False)
            for name, weight in model.named_parameters():
                if name.endswith("_res_weight"):
                    weight.uniform_(0.5, 1.5)
        batch = _graph(periodic)
        line = batch["line_graph_dict"]
        self.assertEqual(len(line["line_graph"]), 24 if periodic else 0)
        if periodic:
            self.assertTrue((line["source_index"] == line["target_index"]).any())
        reference = model.forward_core(batch, training=False)
        ref_grads = _derivatives(reference, batch)
        if periodic:
            self.assertGreater(ref_grads[1].abs().max().item(), 0.)

        matris_stream.enable_streaming(model, tile_size=tile)
        with patch.object(matris_stream, "_normalize_in_place",
                          wraps=matris_stream._normalize_in_place) as normalize:
            actual = model.forward_core(batch, training=False)
            if periodic:
                normalize.assert_called()
            normalize.side_effect = AssertionError("Backward recomputed attention probabilities")
            grads = _derivatives(actual, batch)
        for name, value, expected in zip(
                ("nodes", "bonds", "energy", "dE/dr", "dE/du"),
                actual + grads, reference + ref_grads):
            with self.subTest(output=name):
                torch.testing.assert_close(value, expected, rtol=5e-5, atol=3e-6)

    def test_shuffled_periodic_angles_and_cached_probabilities(self):
        for tile in (1, 5, 64):
            with self.subTest(tile=tile):
                self._compare(tile)

    def test_no_angles(self):
        self._compare(3, periodic=False)

    def test_inference_only_and_restore(self):
        model = MatRIS(num_layers=1, three_body_expansion="fourier")
        with self.assertRaisesRegex(ValueError, "frozen"):
            matris_stream.enable_streaming(model)
        model.eval().requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "positive"):
            matris_stream.enable_streaming(model, tile_size=0)
        original = model.forward_core
        matris_stream.enable_streaming(model, tile_size=2)
        matris_stream.enable_streaming(model, tile_size=3)
        with self.assertRaisesRegex(ValueError, "activation_checkpoint"):
            model([], activation_checkpoint=True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            model([], is_training=True)
        matris_stream.disable_streaming(model)
        self.assertEqual(original, model.forward_core)
        self.assertIsNone(model._compiled_forward)

    def test_probability_storage_and_tile_bounds(self):
        model = MatRIS(num_layers=1, node_feat_dim=8, edge_feat_dim=8,
                       three_body_feat_dim=8, three_body_expansion="fourier")
        model.eval().requires_grad_(False)
        batch = _graph(True)
        graph = batch["line_graph_dict"]
        source, target = graph["source_index"], graph["target_index"]
        n = len(batch["undirected2directed"])
        layer = model.interaction_block[0].attn_block_line_graph
        bonds = torch.randn(n, 8, requires_grad=True)
        angles = torch.randn(len(source), 8, requires_grad=True)
        opts = dict(fast=False, training=False, tf32=False)
        rows = []

        def record(module, inputs):
            rows.append(len(inputs[0]))

        handle = layer.edge_nonlinear_update.register_forward_pre_hook(record)
        self.addCleanup(handle.remove)
        so, to, updated = matris_stream._Attention.apply(
            layer, 5, opts, bonds, angles, source, target)
        saved = so.grad_fn.saved_tensors
        full = [v for v in saved if v.shape == angles.shape and v.data_ptr() != angles.data_ptr()]
        self.assertEqual(len(full), 2)
        for index, alpha in zip((source, target), full):
            for key in index.unique():
                torch.testing.assert_close(alpha[index == key].sum(0), torch.ones(8))
        (so.sum() + to.sum() + updated.sum()).backward()
        self.assertEqual(rows, [5, 5, 5, 5, 4] * 2)
