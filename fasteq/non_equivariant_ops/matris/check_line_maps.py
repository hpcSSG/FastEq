"""CPU regression checks for the optional MatRIS graph reductions."""
import unittest

import torch

from compile_fusion import _prepare_line


def layout(index):
    counts = torch.bincount(index, minlength=9)
    return torch.cat((counts.new_zeros(1), counts.cumsum(0))).int(), index.argsort(stable=True).int()


class LineMaps(unittest.TestCase):
    def test_sparse_asymmetric(self):
        # Includes a repeated pair, a self-pair, missing reverse, and holes.
        s, t = torch.tensor([4, 1, 4, 7, 4]), torch.tensor([1, 4, 1, 7, 6])
        a, b = torch.tensor([2, 3, 2, 4, 2]), torch.tensor([3, 2, 3, 4, 5])
        line = dict(source_index=s, target_index=t, source_DE_index=a, target_DE_index=b,
                    softmax_layout=(layout(s), layout(t)))
        v = torch.randn(6, 3, dtype=torch.double, requires_grad=True)
        batch = dict(line_graph_dict=line, unit_edge_vectors=v)
        out = _prepare_line(batch, True, True)['line_graph_dict']
        self.assertNotIn('active', line)
        self.assertEqual(out['active'].tolist(), [1, 4, 6, 7])
        for role, (ptr, order) in zip(('source_index', 'target_index'), out['softmax_layout']):
            ids = out[role]
            self.assertEqual(ids.dtype, torch.long)
            torch.testing.assert_close(out['active'][ids], line[role])
            torch.testing.assert_close(ptr.diff().long(), torch.bincount(ids, minlength=4))
            torch.testing.assert_close(order.long(), ids.argsort(stable=True))
        pairs = out['unique_pairs']
        self.assertEqual(len(pairs['source_DE_index']), 3)
        ref = (v[a] * v[b]).sum(1)
        dots = (v[pairs['source_DE_index']] * v[pairs['target_DE_index']]).sum(1)
        actual = dots[out['angle_inverse']]
        torch.testing.assert_close(actual, ref)
        grad = torch.arange(5, dtype=v.dtype)
        torch.testing.assert_close(torch.autograd.grad(actual, v, grad),
                                   torch.autograd.grad(ref, v, grad))

    def test_pack_refresh(self):
        from types import SimpleNamespace
        from split_mlp import FrozenPack
        from torch import nn

        def branch():
            return SimpleNamespace(layers=[nn.Linear(384, 128), None, None, nn.Linear(128, 128)])

        edge = SimpleNamespace(mlp_core=branch(), mlp_gate=branch())
        layer = SimpleNamespace(edge_nonlinear_update=edge,
                                source_weight_linear=nn.Linear(128, 128),
                                target_weight_linear=nn.Linear(128, 128))
        pack = FrozenPack(layer, False)
        initial = pack.get()
        self.assertIs(initial, pack.get())
        with torch.no_grad():
            edge.mlp_core.layers[0].weight.add_(1)
        changed = pack.get()
        self.assertIsNot(initial, changed)
        torch.testing.assert_close(changed[0][0][:128], edge.mlp_core.layers[0].weight[:, :128])
        layer.target_weight_linear = nn.Linear(128, 128)
        torch.testing.assert_close(pack.get()[1][-128:], layer.target_weight_linear.weight)

    def test_empty(self):
        line = dict(source_index=torch.empty(0, dtype=torch.long))
        self.assertEqual(_prepare_line(dict(line_graph_dict=line), True, True)['line_graph_dict'], line)


if __name__ == '__main__':
    unittest.main()
