"""CPU regression checks. Set FASTEQ_MP0_NATIVE_SOURCE for full code generation."""

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _load(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


renderer = _load("fasteq_direct")
frontend = _load("prepare_frontend")
NATIVE = os.environ.get("FASTEQ_MP0_NATIVE_SOURCE")


class TestDirect(unittest.TestCase):
    def test_schedule(self):
        for order in (renderer.FORWARD, renderer.REVERSE):
            self.assertEqual(sorted(order), list(range(86)))

    def test_only_pinned_native_module_is_admitted(self):
        with self.assertRaisesRegex(ValueError, "validated Horner"):
            renderer.tile_source("unverified input")
        with self.assertRaisesRegex(ValueError, "direct module"):
            renderer.render("unrecognized")
        with self.assertRaisesRegex(ValueError, "unsupported R1 mode"):
            renderer.render("unrecognized", "unknown")

    def test_native_attempt_unchanged(self):
        attempt = object()
        self.assertIs(renderer.customize(object(), attempt, None), attempt)
        with self.assertRaisesRegex(ValueError, "sm90"):
            renderer.customize(SimpleNamespace(fasteq_r1_mode="horner"), attempt,
                               SimpleNamespace(backend="cpu"))

    def test_overlay_leaves_original_intact(self):
        source = "class Symmetrix:\n    def run(self):\n        " + frontend.HOOK + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installed = root / "symmetrix"
            installed.mkdir()
            original = installed / "calculator.py"
            original.write_text(source)
            isolated = frontend.prepare(installed, root / "overlay")
            text = (isolated / "calculator.py").read_text()
            self.assertIn("class FastEqSymmetrix(Symmetrix)", text)
            self.assertIn("attempt = customize(self, attempt, device_plan)", text)
            self.assertEqual(original.read_text(), source)
            with self.assertRaises(FileExistsError):
                frontend.prepare(installed, root / "overlay")
            with self.assertRaises(ValueError):
                frontend.patch_calculator(text)
            with self.assertRaises(ValueError):
                frontend.patch_calculator(source.replace(frontend.HOOK, "pass"))

    @unittest.skipUnless(NATIVE, "Set FASTEQ_MP0_NATIVE_SOURCE to the original direct module.cu")
    def test_measured_source_and_cache_identity(self):
        @dataclass
        class Attempt:
            source: str
            arguments: dict
            compiler: str = "nvrtc"

        calc = SimpleNamespace(fasteq_r1_mode="horner", alchemical=None,
                               evaluator=SimpleNamespace(first_interaction_residual=True))
        attempt = Attempt(Path(NATIVE).read_text(), {"build": {"target": "sm90"}})
        plan = SimpleNamespace(backend="cuda", normalized_target=90)
        with patch.dict(os.environ, XL_R1_TILE="0", XL_RADIAL="spline"):
            new = renderer.customize(calc, attempt, plan)
        self.assertEqual(renderer.digest(new.source.encode()), renderer.HORNER_SHA)
        self.assertEqual(new.arguments["build"]["fasteq_r1"]["source_sha"], renderer.HORNER_SHA)
        self.assertNotIn("fasteq_r1", attempt.arguments["build"])
        with patch.dict(os.environ, XL_R1_TILE="0", XL_RADIAL="spline4096"):
            dense = renderer.customize(calc, attempt, plan)
        self.assertIn("fasteq_spline4096_v1", dense.source)
        self.assertTrue(dense.arguments["build"]["fasteq_r1"]["spline4096"])
        self.assertNotEqual(dense.arguments, new.arguments)
        with patch.dict(os.environ, XL_R1_TILE="32", XL_RADIAL="spline4096"):
            with self.assertRaisesRegex(ValueError, "untiled"):
                renderer.customize(calc, attempt, plan)
        with patch.dict(os.environ, XL_R1_TILE="32", XL_RADIAL="spline"):
            tiled = renderer.customize(calc, attempt, plan)
        self.assertIn("constexpr int Tile = 32;", tiled.source)
        self.assertEqual(renderer.digest(tiled.source.encode()), renderer.TILED_SHA)
        self.assertEqual(tiled.arguments["build"]["fasteq_r1"]["source_sha"], renderer.TILED_SHA)
        self.assertNotEqual(tiled.arguments, new.arguments)
        with patch.dict(os.environ, XL_R1_TILE="33"):
            with self.assertRaisesRegex(ValueError, "XL_R1_TILE"):
                renderer.customize(calc, attempt, plan)


if __name__ == "__main__":
    unittest.main()
