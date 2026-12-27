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


@dataclass
class Attempt:
    source: str
    arguments: dict
    compiler: str = "nvrtc"


class TestDirect(unittest.TestCase):
    def test_schedule(self):
        for order in (renderer.FORWARD, renderer.REVERSE):
            self.assertEqual(sorted(order), list(range(86)))

    def test_only_pinned_native_module_is_admitted(self):
        with self.assertRaisesRegex(ValueError, "validated R1 kernel"):
            renderer.network_source("unverified input")
        with self.assertRaisesRegex(ValueError, "validated Horner"):
            renderer.tile_source("unverified input")
        with self.assertRaisesRegex(ValueError, "direct module"):
            renderer.render("unrecognized")
        with self.assertRaisesRegex(ValueError, "unsupported R1 mode"):
            renderer.render("unrecognized", "unknown")

    def test_reverse_precision_requires_validated_source(self):
        self.assertEqual(renderer._reverse_precision("plain", False, False), "plain")
        for ordered, mixed in [(True, False), (False, True), (True, True)]:
            with self.assertRaisesRegex(ValueError, "tile=32"):
                renderer._reverse_precision("other schedule", ordered, mixed)

    @unittest.skipUnless(NATIVE, "Set FASTEQ_MP0_NATIVE_SOURCE to the original direct module.cu")
    def test_reverse_precision_variants(self):
        calc, attempt, plan = self._direct_inputs()
        with patch.dict(os.environ, clear=True, XL_RADIAL="network", XL_R1_TILE="32"):
            base = renderer.customize(calc, attempt, plan)
            native_sha = "cc8eaede37fb35f0c53efb883e742f25918d847b47d84c951ae0f9216ac8cf45"
            self.assertEqual(renderer.digest(base.source.encode()), native_sha)
            first = "void symmetrix_factorized_reverse_fused_v2("
            original_forward = base.source.split(first, 1)[0]
            hashes = set()
            for ordered in ("0", "1"):
                for mixed in ("0", "1"):
                    os.environ.update(XL_DETERMINISTIC=ordered, XL_ACCUM64=mixed)
                    result = renderer.customize(calc, attempt, plan)
                    if ordered == mixed == "0":
                        self.assertEqual(result, base)
                    digest = result.arguments["build"]["fasteq_r1"]["source_sha"]
                    self.assertEqual(digest, renderer.digest(result.source.encode()))
                    hashes.add(digest)
                    prefix, reverse = result.source.split(first, 1)
                    self.assertTrue(prefix.endswith(original_forward))
                    reverse = reverse.split('\nextern "C"', 1)[0]
                    self.assertNotIn("atomic", reverse)
                    self.assertEqual("double accum0=" in reverse, mixed == "1")
                    self.assertEqual("double force[3][4][Tile]" in reverse, mixed == "1")
                    self.assertEqual(reverse.count("__fmul_rn("), 340 if mixed == "1" else 0)
            self.assertEqual(len(hashes), 4)
            os.environ["XL_ACCUM64"] = "invalid"
            with self.assertRaisesRegex(ValueError, "XL_ACCUM64"):
                renderer.customize(calc, attempt, plan)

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

    def _direct_inputs(self):
        calc = SimpleNamespace(fasteq_r1_mode="horner", alchemical=None,
                               evaluator=SimpleNamespace(first_interaction_residual=True))
        attempt = Attempt(Path(NATIVE).read_text(), {"build": {"target": "sm90"}})
        plan = SimpleNamespace(backend="cuda", normalized_target=90)
        return calc, attempt, plan

    @unittest.skipUnless(NATIVE, "Set FASTEQ_MP0_NATIVE_SOURCE to the original direct module.cu")
    def test_measured_source_and_cache_identity(self):
        calc, attempt, plan = self._direct_inputs()
        with patch.dict(os.environ, clear=True):
            new = renderer.customize(calc, attempt, plan)
        self.assertEqual(renderer.digest(new.source.encode()),
                         "9456cbdb45c326a692c250bf7f304dfeec9e72e205a03c99315ccfa9f693b9a4")
        self.assertEqual(new.arguments["build"]["fasteq_r1"]["source_sha"], renderer.HORNER_SHA)
        self.assertNotIn("fasteq_r1", attempt.arguments["build"])
        with patch.dict(os.environ, clear=True, XL_R1_TILE="32"):
            tiled = renderer.customize(calc, attempt, plan)
        self.assertIn("constexpr int Tile = 32;", tiled.source)
        self.assertEqual(renderer.digest(tiled.source.encode()),
                         "69e1d6b2dc8d1558b0a40bb45962678782c0e9bf5e644c125d36b7af68a6cb4f")
        self.assertEqual(tiled.arguments["build"]["fasteq_r1"]["source_sha"], renderer.TILED_SHA)
        self.assertNotEqual(tiled.arguments, new.arguments)
        with patch.dict(os.environ, XL_R1_TILE="33"):
            with self.assertRaisesRegex(ValueError, "XL_R1_TILE"):
                renderer.customize(calc, attempt, plan)

    @unittest.skipUnless(NATIVE, "Set FASTEQ_MP0_NATIVE_SOURCE to the original direct module.cu")
    def test_network_packet_and_cache_identity(self):
        calc, attempt, plan = self._direct_inputs()
        digests = set()
        for tile, edge in (("0", "edge"), ("32", "edges[j_edge]")):
            with self.subTest(tile=tile), patch.dict(os.environ, clear=True, XL_R1_TILE=tile):
                default = renderer.customize(calc, attempt, plan)
                os.environ["XL_RADIAL"] = "network"
                network = renderer.customize(calc, attempt, plan)
                src = network.source
                identity = network.arguments["build"]["fasteq_r1"]
                self.assertEqual(calc.fasteq_r1_info, identity)
                self.assertTrue(identity["network"])
                self.assertEqual(identity["source_sha"], renderer.digest(src.encode()))
                self.assertNotIn("network", default.arguments["build"]["fasteq_r1"])
                self.assertNotIn("fasteq_network_v1", default.source)
                digests.update((identity["source_sha"], renderer.digest(default.source.encode())))

                # Network packets contain two planes [value, derivative] in global edge order.
                self.assertEqual(src.count('extern "C" __global__ void fasteq_network_v1()'), 1)
                self.assertIn("if (!radial.intervals) return EvaluationPoint{0,0,0,0};", src)
                self.assertIn("args->radial.intervals ? fe_cubic(", src)
                self.assertIn("[std::size_t(edge)*1280+p*128+channel]", src)
                self.assertIn("value = values[edge*1280 + function];", src)
                self.assertIn("derivative = values[(count+edge)*1280 + function];", src)
                self.assertNotIn("fe_cubic(edge_args.radial,", src)
                calls = [line.strip() for line in src.splitlines()
                         if "fe_network_reverse(edge_args.radial," in line]
                self.assertCountEqual(calls, [
                    f"fe_network_reverse(edge_args.radial,edge_type,point,{edge},edge_args.num_edges,"
                    f"{p}*128+channel,radial_value[{p}],radial_derivative[{p}]);" for p in range(10)
                ])
                os.environ["XL_RADIAL"] = "spline"
                self.assertEqual(renderer.customize(calc, attempt, plan), default)
        self.assertEqual(len(digests), 4)
        self.assertEqual(attempt.arguments, {"build": {"target": "sm90"}})


if __name__ == "__main__":
    unittest.main()
