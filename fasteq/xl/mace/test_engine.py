"""CPU tests for the native XL graph boundary and wire format."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

if __package__:
    from . import engine
else:
    import engine


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.ev = Mock()
        self.ev.atomic_numbers = [1, 6]
        self.ev._node_energies.return_value = [1.5, 4.5, -2.5]
        self.ev._reduce_atom_forces.return_value = np.arange(9)
        self.ev._reduce_segmented_stress.return_value = np.arange(18)
        self.ev.factorized_jit_forward_launch_count = 0
        self.ev.factorized_jit_reverse_launch_count = 0
        self.calc = Mock(evaluator=self.ev, fasteq_network=None)
        self.prepare = Mock(return_value=5)
        self.compute = Mock(side_effect=self.step)
        registry = Mock()
        registry.require_surface.side_effect = [(self.prepare, Mock()), (self.compute,)]
        with patch.dict("sys.modules", symmetrix=SimpleNamespace(family_registry=registry)):
            self.graph = engine.SegmentedMACE(self.calc)
        self.x = np.zeros((3, 3))
        self.cells = np.stack([np.eye(3), 2 * np.eye(3)])
        self.sizes = np.array([2, 1], dtype=np.int32)
        self.z = np.array([1, 6, 6], dtype=np.int32)
        self.record = np.array([2, 0, 1, 2, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)

    def step(self, generation, positions):
        self.assertEqual(generation, 5)
        self.ev.factorized_jit_forward_launch_count += 1
        self.ev.factorized_jit_reverse_launch_count += 1

    def test_segmented_predictions_and_reuse(self):
        e, f, s = self.graph.evaluate(self.x, self.cells, (self.sizes, self.z, self.record))
        np.testing.assert_array_equal(e, [6, -2.5])
        np.testing.assert_array_equal(f, np.arange(9).reshape(3, 3))
        np.testing.assert_array_equal(s, s.transpose(0, 2, 1))
        self.assertEqual(s[0, 0, 1], 2.0)
        np.testing.assert_array_equal(self.prepare.call_args.args[3], [1, 0, 2])
        np.testing.assert_array_equal(self.ev._prepare_factorized_batch.call_args.args[1], [0, 2, 3])
        shifts = self.ev._prepare_factorized_segment_geometry.call_args.args[2]
        np.testing.assert_array_equal(shifts, [0, 0, 0, 0, 0, 0, 1, 0, 0])
        self.graph.evaluate(self.x, self.cells * 1.001)
        self.ev._update_factorized_segment_cells.assert_called_once()
        self.assertEqual((self.graph.calls, self.graph.builds), (2, 1))

    def test_ordered_bind_preserves_periodic_images_across_permutations(self):
        # Receiver 0 has one self-image and two images of sender 1.
        edges = np.array([
            [0, 0, 0, 0, 1],
            [0, 1, -1, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 1, 0, 0],
            [2, 2, 0, -1, 0],
        ], dtype=np.int32)
        self.graph.ordered = True
        for order in ([2, 1, 0, 3, 4], [4, 2, 0, 3, 1]):
            rows = edges[order]
            raw = np.concatenate((rows[:, 0], rows[:, 1], rows[:, 2:].ravel()))
            self.graph.bind(self.x, self.cells, self.sizes, self.z, raw)
            np.testing.assert_array_equal(self.graph.i, edges[:, 0])
            np.testing.assert_array_equal(self.graph.j, edges[:, 1])
            shifts = self.ev._prepare_factorized_segment_geometry.call_args.args[2]
            np.testing.assert_array_equal(shifts, edges[:, 2:].ravel())
            np.testing.assert_array_equal(self.graph.edge_ptr, [0, 4, 5])

    def test_network_dispatch_uses_bound_edge_count(self):
        dispatch = self.calc.fasteq_network = Mock()
        dispatch.compute.side_effect = lambda fn, gen, xyz, edges: fn(gen, xyz)
        self.graph.evaluate(self.x, self.cells, (self.sizes, self.z, self.record))
        self.graph.evaluate(self.x + 0.001, self.cells)
        self.assertEqual(dispatch.compute.call_count, 2)
        for call in dispatch.compute.call_args_list:
            fn, generation, positions, edges = call.args
            self.assertIs(fn, self.compute)
            self.assertEqual((generation, edges), (5, 3))
            self.assertEqual(positions.shape, (9,))
        self.assertEqual((self.graph.calls, self.graph.builds), (2, 1))

    def test_network_rejects_unsupported_modes_before_loading(self):
        for mode, backend, cuda in (("unknown", "horner", "1"),
                                    ("network", "native", "1"),
                                    ("network", "horner", "0")):
            with patch.dict("os.environ", XL_RADIAL=mode, XL_MP_CUDA=cuda):
                with self.assertRaises(ValueError):
                    engine.load_model("unused", backend, "unused")

    def test_invalid_graphs_do_not_reach_native_code(self):
        with self.assertRaises(ValueError):
            self.graph.evaluate(self.x, self.cells)
        with self.assertRaisesRegex(ValueError, "species"):
            self.graph.bind(self.x, self.cells, self.sizes, np.array([2, 6, 6]), self.record)
        self.record[3] = 1
        with self.assertRaisesRegex(ValueError, "Cross-crystal"):
            self.graph.bind(self.x, self.cells, self.sizes, self.z, self.record)
        self.prepare.assert_not_called()
        self.compute.assert_not_called()

    def test_binary_protocol(self):
        link = Mock()
        geometry = np.concatenate((self.x.ravel(), self.cells.ravel())).astype(np.float32)
        link.recv_bytes.side_effect = [
            np.array([1, 3, 2], np.int32).tobytes(), geometry.tobytes(), self.sizes.tobytes(),
            self.z.tobytes(), self.record.tobytes(),
            np.array([0, 3, 2], np.int32).tobytes(), geometry.tobytes(), b""
        ]
        with patch.object(engine, "load_model", return_value=(self.calc, {"protocol": 1})), \
             patch.object(engine, "SegmentedMACE", return_value=self.graph):
            engine.serve(link, "model", "horner", "cache")
        hello, first, second = link.send_bytes.call_args_list
        self.assertEqual(json.loads(hello.args[0]), {"protocol": 1})
        self.assertEqual(len(first.args[0]), 29)
        np.testing.assert_array_equal(first.args[0], second.args[0])
