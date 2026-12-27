"""CPU tests for MP-0 radial CUDA generation. No GPU or nvcc required."""
from importlib.util import find_spec
from itertools import product
from pathlib import Path
import unittest

if __package__:
    from . import radial_codegen as codegen
else:
    import radial_codegen as codegen


requires_torch = unittest.skipUnless(find_spec("torch"), "FastEq LARS requires PyTorch")


class RadialCodegenTests(unittest.TestCase):
    @requires_torch
    def test_microtile_matches_lars_and_covers_each_pair_once(self):
        scheduler, _, _ = codegen.scheduling()
        for m, n in ((8, 2), (16, 2), (8, 4), (4, 8), (8, 8)):
            with self.subTest(m=m, n=n):
                pairs = list(product(range(m), range(n)))
                paths = [(i, 0, j, p, 1.0) for p, (i, j) in enumerate(pairs)]
                plan = scheduler(paths, enable_secondary_affinity=True).schedule()
                actual = codegen.microtile(m, n)
                self.assertCountEqual(actual, pairs)
                self.assertEqual(list(actual), [pairs[p] for p in plan.path_order])

    def test_invalid_template_markers(self):
        for name in ("LARS_H", "LARS"):
            start, end = f"// {name}_BEGIN\n", f"// {name}_END\n"
            for src in (start, end, end + start, start + start + end, start + end + end):
                with self.subTest(name=name, src=src):
                    with self.assertRaisesRegex(ValueError, "Invalid CUDA microtile template"):
                        codegen._emit(src, name, 2, 2, "x", "w")

    @requires_torch
    def test_lower_hidden_and_projection(self):
        root = Path(__file__).resolve().parent
        source = "\n".join((root / f).read_text(encoding="utf8")
                           for f in ("hidden.cuh", "project.cuh"))
        for edges, tm, tn in ((16, 8, 4), (32, 4, 8)):
            with self.subTest(edges=edges, tm=tm, tn=tn):
                config = dict(FE_HIDDEN_EDGES=edges, FE_HIDDEN_THREADS=128,
                              FE_PTM=tm, FE_PTN=tn)
                result = codegen.lower(source, config)
                self.assertNotIn("// LARS", result)
                hidden, projection = result.split('extern "C" __global__ void fe_project(')
                for call in ("layer<10,false>", "layer<64,false>", "layer<64,true>"):
                    self.assertIn(call, hidden)
                for text, m, n, lhs, rhs in (
                    (hidden, edges // 2, 2, "x", "w"),
                    (projection, tm, tn, "left", "right"),
                ):
                    expected = [
                        f"acc[{i}][{j}] = __fmaf_rn({lhs}[{i}], {rhs}[{j}], acc[{i}][{j}]);"
                        for i, j in codegen.microtile(m, n)
                    ]
                    actual = [s.strip() for s in text.splitlines() if "__fmaf_rn(" in s]
                    self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
