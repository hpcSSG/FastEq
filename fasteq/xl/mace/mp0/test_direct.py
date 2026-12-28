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
    def test_operator_layout(self):
        operators = Path(__file__).resolve().parents[3] / "turbo" / "mace"
        self.assertEqual(frontend.OPERATOR_DIR, operators)
        self.assertEqual(Path(renderer.warp_source.__code__.co_filename), operators / "fasteq_direct.py")
        for name in ("conv_tile.cuh", "r0_warp.cuh", "r1_warp.cuh",
                     "mp-zero.patch", "mp-r0.patch", "mp-pack.patch", "mp-warp.patch"):
            self.assertTrue((operators / name).is_file(), name)
            self.assertFalse(Path(__file__).with_name(name).exists(), name)

    def test_schedule(self):
        for order in (renderer.FORWARD, renderer.REVERSE):
            self.assertEqual(sorted(order), list(range(86)))

    def test_only_pinned_native_module_is_admitted(self):
        with self.assertRaisesRegex(ValueError, "pruned Tile32"):
            renderer.warp_source("unverified input")
        with self.assertRaisesRegex(ValueError, "requires a pruned R1"):
            renderer.render("unverified input", warp=True)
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

    def test_zero_projection_policy(self):
        old = SimpleNamespace()
        partial = SimpleNamespace(_fasteq_zero_projection_eligible=True)
        dense = SimpleNamespace(_fasteq_zero_projection_eligible=False,
                                _fasteq_activate_scalar_r1=lambda: None)
        scalar = SimpleNamespace(_fasteq_zero_projection_eligible=True,
                                 _fasteq_activate_scalar_r1=lambda: None)
        with patch.dict(os.environ, clear=True):
            for evaluator in (old, partial, dense):
                self.assertFalse(renderer.zero_projection(evaluator))
            self.assertTrue(renderer.zero_projection(scalar))
            os.environ["XL_R1_PRUNE"] = "0"
            self.assertFalse(renderer.zero_projection(scalar))
            os.environ["XL_R1_PRUNE"] = "1"
            self.assertTrue(renderer.zero_projection(scalar))
            for evaluator in (old, partial, dense):
                with self.assertRaisesRegex(ValueError, "exact zero"):
                    renderer.zero_projection(evaluator)
            os.environ["XL_R1_PRUNE"] = "yes"
            with self.assertRaisesRegex(ValueError, "XL_R1_PRUNE"):
                renderer.zero_projection(scalar)

    def test_warp_reverse_policy(self):
        with patch.dict(os.environ, clear=True):
            self.assertFalse(renderer.warp_reverse(False))
            self.assertTrue(renderer.warp_reverse(True))
            os.environ["XL_R1_WARP"] = "0"
            self.assertFalse(renderer.warp_reverse(True))
            os.environ["XL_R1_WARP"] = "1"
            self.assertTrue(renderer.warp_reverse(True))
            with self.assertRaisesRegex(ValueError, "requires a pruned R1"):
                renderer.warp_reverse(False)
            os.environ["XL_DETERMINISTIC"] = "1"
            with self.assertRaisesRegex(ValueError, "XL_DETERMINISTIC=0"):
                renderer.warp_reverse(True)
            os.environ["XL_R1_WARP"] = "auto"
            self.assertFalse(renderer.warp_reverse(True))
            os.environ["XL_R1_WARP"] = "on"
            with self.assertRaisesRegex(ValueError, "XL_R1_WARP"):
                renderer.warp_reverse(True)

    def test_overlay_leaves_original_intact(self):
        source = "class Symmetrix:\n    def run(self):\n        " + frontend.HOOK + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            installed = root / "symmetrix"
            installed.mkdir()
            original = installed / "calculator.py"
            original.write_text(source)
            for name in frontend.OVERLAY_FILES:
                (installed / name).write_text("stale")
            isolated = frontend.prepare(installed, root / "overlay")
            text = (isolated / "calculator.py").read_text()
            self.assertIn("class FastEqSymmetrix(Symmetrix)", text)
            self.assertIn("attempt = customize(self, attempt, device_plan)", text)
            self.assertEqual(original.read_text(), source)
            for name in frontend.OVERLAY_FILES:
                self.assertEqual((isolated / name).read_bytes(),
                                 (frontend.OPERATOR_DIR / name).read_bytes())
                self.assertEqual((installed / name).read_text(), "stale")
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
        with patch.dict(os.environ, clear=True):
            renderer.configure_tile32()
            self.assertEqual(os.environ["XL_R1_TILE"], "32")
            self.assertEqual(os.environ["XL_A1_FUSED"], "1")
            tiled = renderer.customize(calc, attempt, plan)
        self.assertNotIn("fasteq_r1", attempt.arguments["build"])
        self.assertIn("constexpr int Tile = 32;", tiled.source)
        self.assertEqual(renderer.digest(tiled.source.encode()), renderer.TILED_SHA)
        self.assertFalse(tiled.arguments["build"]["fasteq_r1"]["warp_reverse"])
        self.assertNotIn("r1_warp_reverse", tiled.source)
        self.assertEqual(tiled.arguments["build"]["fasteq_r1"]["source_sha"], renderer.TILED_SHA)

        cubic = tiled.source.split("void fe_cubic(", 1)[1].split("}", 1)[0]
        self.assertNotIn("radial_index(", cubic)
        for k in range(4):
            self.assertIn(f"coeff[(point.interval*4+{k})*1280+function]", cubic)

        reverse = tiled.source.split("void symmetrix_factorized_reverse_fused_v2(", 1)[1]
        reverse = reverse.split('\nextern "C"', 1)[0]
        # Reset once per tile. Padded edges must never index a negative receiver.
        tile = reverse.index("for (int origin = first_scheduled;")
        reset = reverse.index("int previous_receiver = -1;", tile)
        loop = reverse.index("for (int j_edge=0;", reset)
        active = reverse.index("if (edge_active)", loop)
        miss = reverse.index("if (receiver != previous_receiver)", active)
        load = reverse.index("receiver_adj[j] = adj[", miss)
        update = reverse.index("previous_receiver = receiver;", load)
        self.assertLess(update, reverse.index("fe_cubic(edge_args.radial", loop))
        self.assertEqual(reverse.count("source_args.output_adjoint"), 1)

        # A scalar-only producer may leave all other outputs unwritten.
        # The matching consumer must be enabled only for the verified module.
        activated = []
        calc.evaluator._fasteq_zero_projection_eligible = True
        calc.evaluator._fasteq_activate_scalar_r1 = lambda: activated.append(True)
        calc.evaluator.jit_cuda_plugin_ready = True
        calc.evaluator.factorized_execution_profile = "direct_fixed_weight"
        with patch.dict(os.environ, {"XL_R1_WARP": "0"}, clear=True):
            scalar = renderer.customize(calc, attempt, plan)
        self.assertEqual(renderer.digest(scalar.source.encode()), renderer.PRUNED_TILED_SHA)
        self.assertFalse(scalar.arguments["build"]["fasteq_r1"]["warp_reverse"])
        self.assertNotIn("r1_warp_reverse", scalar.source)
        self.assertEqual(scalar.arguments["build"]["fasteq_r1"]["paths"], 2)
        self.assertIn("float receiver_adj[2]", scalar.source)
        self.assertIn("accum3+=source_grad_3", scalar.source)
        self.assertIn("source_adjoint[base+384]+=accum3", scalar.source)
        owner = scalar.source.split("void r1_forward_owner(", 1)[1].split("\n}", 1)[0]
        self.assertIn("output[1 * (128)", owner)
        self.assertNotIn("output[2 * (128)", owner)
        self.assertNotIn("value_2 ", owner)
        self.assertNotIn("cached_interval", owner)
        with tempfile.TemporaryDirectory() as tmp:
            calc.jit_artifact_path = str(Path(tmp) / "module.so")
            module = Path(tmp) / "module.cu"
            module.write_bytes(tiled.source.encode())
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                renderer.check_loaded(calc)
            self.assertFalse(activated)
            module.write_bytes(scalar.source.encode())
            renderer.check_loaded(calc)
            self.assertEqual(activated, [True])
            with patch.dict(os.environ, clear=True):
                warp = renderer.customize(calc, attempt, plan)
            self.assertEqual(renderer.digest(warp.source.encode()), renderer.PRUNED_WARP_SHA)
            self.assertTrue(warp.arguments["build"]["fasteq_r1"]["warp_reverse"])
            self.assertEqual(warp.arguments["build"]["fasteq_r1"]["paths"], 2)
            self.assertEqual(warp.source.count("void symmetrix_factorized_reverse_fused_v2("), 1)
            self.assertIn("using R1Tile = WarpTile<1>", warp.source)
            self.assertIn("R1Tile::reverse(", warp.source)
            self.assertIn("R1Tile::cubic(", warp.source)
            self.assertIn("edge_unroll = Layer == 1 ? 2 : 1;", warp.source)
            self.assertIn("#pragma unroll edge_unroll", warp.source)
            # The cache belongs to one (receiver, channel). Reevaluate the
            # polynomial for every active edge, including interval hits.
            owner = warp.source.split("void r1_forward_owner(", 1)[1].split("\n}", 1)[0]
            loop = owner.index("for (std::int32_t edge = edge_begin;")
            self.assertLess(owner.index("int cached_interval = -1;"), loop)
            miss = owner.index("if (cached_interval != point.interval)", loop)
            self.assertLess(owner.index("edge_is_active(", loop), miss)
            end_miss = owner.index("\n        }", miss)
            self.assertIn("coeff[(point.interval*4+k)*1280+p*128+channel]", owner[miss:end_miss])
            self.assertIn("__fmaf_rn(point.x,", owner[end_miss:])
            self.assertNotIn("fe_cubic(", owner)
            fused = warp.source.split("void symmetrix_factorized_reverse_fused_v2(", 1)[1]
            self.assertIn("__shared__ fasteq_mp0::R1Workspace workspace;", fused)
            self.assertNotIn("__shared__ Scalar force[", fused.split('\nextern "C"', 1)[0])
            self.assertLess(fused.index("r1_aligned("), fused.index("r1_warp_reverse("))
            self.assertLess(fused.index("r1_warp_reverse("), fused.index("float receiver_adj[2]"))
            # The scalar cache entry is not a valid hit for a warp request.
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                renderer.check_loaded(calc)
            self.assertEqual(activated, [True])
            module.write_bytes(warp.source.encode())
            renderer.check_loaded(calc)
            self.assertEqual(activated, [True, True])
            with patch.object(Path, "read_text", return_value="// unexpected header\n"):
                with self.assertRaisesRegex(ValueError, "modified CUDA headers"):
                    renderer.warp_source(scalar.source)

    def test_reject_other_profiles(self):
        for key, value in [("XL_R1_TILE", "0"), ("XL_RADIAL", "network"),
                           ("XL_RADIAL", "spline4096"), ("XL_A1_FUSED", "0"),
                           ("XL_MP_CUDA_SKIP", "a1"), ("XL_ACCUM64", "1")]:
            with self.subTest(key=key), patch.dict(os.environ, {key: value}, clear=True):
                with self.assertRaises(ValueError):
                    renderer.configure_tile32()


if __name__ == "__main__":
    unittest.main()
