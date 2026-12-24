from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

if __package__:
    from .model_cache import _bind_loaders, _prepare, cached_xl_model
else:
    from model_cache import _bind_loaders, _prepare, cached_xl_model


def _cold_load(path):
    def read_model(p):
        time.sleep(0.1)
        return json.loads(p.read_text())

    item, stats, _ = _prepare(
        path, path.parent / "cache", [1], read_model, lambda p: {}, lambda data: "c" * 64
    )
    return stats["cache_state"], item["model"]


@unittest.skipUnless(importlib.util.find_spec("msgpack"), "requires msgpack")
class TestXLCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "mp.json"
        self.directory = self.root / "cache"
        self.payload = {"model_type": "MACE", "weights": [0.123456789123456, 44, -0.0]}
        self.model.write_text(json.dumps(self.payload))
        self.calls = []
        calls = self.calls

        class Calculator:
            @staticmethod
            def _read_json_model(p):
                calls.append("read")
                return json.loads(Path(p).read_text())

            @staticmethod
            def _json_metadata(p):
                calls.append("metadata")
                return {"model_type": "MACE"}

        def canonical(data):
            calls.append("fingerprint")
            return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

        self.calc = Calculator
        self.fp = types.SimpleNamespace(_canonical_fingerprint=canonical)

    def context(self, version=1):
        return _bind_loaders(self.model.resolve(), self.directory, [version], self.calc, self.fp)

    def load(self, version=1):
        with self.context(version) as stats:
            a = self.calc._read_json_model(self.model)
            b = self.calc._read_json_model(self.model)
            self.assertIs(a, b)
            self.assertEqual(self.calc._json_metadata(self.model), {"model_type": "MACE"})
            self.assertEqual(
                self.fp._canonical_fingerprint({"model_file": b}), stats["fingerprint"]
            )
            self.assertEqual(stats["model_hits"], 2)
            self.assertEqual(stats["fingerprint_hits"], 1)
            self.assertEqual(stats["metadata_hits"], 1)
        return a, stats

    def test_public_context_uses_loaded_runtime(self):
        module = types.ModuleType("symmetrix")
        module.load_backend = lambda: None
        module.calculator = types.SimpleNamespace(__file__=__file__, Symmetrix=self.calc)
        module.foundation_pipeline_artifact = self.fp
        self.fp.__file__ = __file__
        module.symmetrix = types.SimpleNamespace(_model_metadata=_cold_load)
        with patch.dict(sys.modules, symmetrix=module):
            for state in ("built", "hit"):
                with cached_xl_model(self.model, self.directory) as stats:
                    self.assertEqual(self.calc._read_json_model(self.model), self.payload)
                    self.assertEqual(stats["cache_state"], state)
                    self.assertEqual(stats["model_hits"], 1)
        self.assertEqual(self.calls, ["read", "metadata", "fingerprint"])

    def test_single_publisher_across_processes(self):
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(3, timeout=30)
        with ProcessPoolExecutor(
            max_workers=3, mp_context=ctx, initializer=barrier.wait
        ) as workers:
            results = list(workers.map(_cold_load, [self.model] * 3))
        self.assertCountEqual([state for state, _ in results], ["built", "hit", "hit"])
        for _, payload in results:
            self.assertEqual(payload, self.payload)
        self.assertEqual(len(list(self.directory.glob("*.mpk"))), 1)

    def test_cached_calls_lossless_and_invalidated(self):
        a, cold = self.load()
        b, warm = self.load()
        self.assertEqual(a, self.payload)
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertEqual((cold["cache_state"], warm["cache_state"]), ("built", "hit"))
        self.assertEqual(self.calls, ["read", "metadata", "fingerprint"])
        self.assertNotEqual(self.load(2)[1]["cache_key"], cold["cache_key"])
        self.model.write_text(self.model.read_text().replace("44", "88"))
        other, changed = self.load()
        self.assertNotEqual(changed["cache_key"], cold["cache_key"])
        self.assertEqual(other["weights"][1], 88)

    def test_corruption_can_be_rebuilt(self):
        _, stats = self.load()
        path = self.directory / (stats["cache_key"] + ".mpk")
        path.write_bytes(b"truncated")
        data, stats = self.load()
        self.assertEqual(data, self.payload)
        self.assertEqual(stats["cache_state"], "rebuilt")
        self.assertEqual(self.load()[1]["cache_state"], "hit")

    def test_restore_hooks_on_failure_and_forward_other_models(self):
        previous = (
            self.calc._read_json_model,
            self.calc._json_metadata,
            self.fp._canonical_fingerprint,
        )
        other = self.root / "other.json"
        other.write_text('{"test":true}')
        with self.assertRaisesRegex(RuntimeError, "calculator error"):
            with self.context() as stats:
                self.assertEqual(self.calc._read_json_model(other), {"test": True})
                value = {"model_file": self.payload}
                self.fp._canonical_fingerprint(value)
                self.assertEqual(stats["fingerprint_hits"], 0)
                self.assertEqual(stats["model_hits"], 0)
                raise RuntimeError("calculator error")
        self.assertEqual(
            previous,
            (self.calc._read_json_model, self.calc._json_metadata, self.fp._canonical_fingerprint),
        )

    def test_input_mutation_during_load(self):
        with self.assertRaisesRegex(RuntimeError, "changed"):
            with self.context():
                self.model.write_text("{}")

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_no_public_cache(self):
        self.directory.mkdir()
        self.directory.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.load()


if __name__ == "__main__":
    unittest.main()
