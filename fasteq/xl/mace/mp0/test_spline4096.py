"""Run with MP0_MODEL pointing at the pinned JSON export to exercise the spline."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import spline4096 as sp


class TestRadial(unittest.TestCase):
    def test_reject_unvalidated_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unvalidated"):
                sp.tables(path)

    @unittest.skipUnless(os.getenv("MP0_MODEL"), "Set MP0_MODEL for the numerical checks")
    def test_values_and_derivatives(self):
        import json
        path = Path(os.environ["MP0_MODEL"])
        model = json.loads(path.read_bytes())
        tables = sp.tables(path)
        h = 6 / sp.INTERVALS
        r = np.r_[0.001, h, 1.125, 3.75, 5.999, np.random.default_rng(8).uniform(.5, 6, 100)]
        index = np.floor(r / h).astype(int)
        t = (r - index*h).astype(np.float32)[:, None]
        exact = sp.values(model, r)
        eps = 1.e-6
        hi = sp.values(model, r + eps)
        lo = sp.values(model, r - eps)
        for j, width in enumerate((512, 1280)):
            self.assertEqual(tables[j].shape, (4096, 4, width))
            a, b, c, d = tables[j][index].transpose(1, 0, 2)
            y = ((d*t + c)*t + b)*t + a
            dy = (3*d*t + 2*c)*t + b
            for value, ref in [(y, exact[j]), (dy, (hi[j]-lo[j])/(2*eps))]:
                error = np.linalg.norm(value-ref) / np.linalg.norm(ref)
                print(f"R{j} relative L2 {error:.4g}")
                self.assertLess(error, 1.e-5)


if __name__ == "__main__":
    unittest.main()
