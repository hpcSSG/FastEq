"""Check a pair of stock XL 0.3.0 renderer sources without compiling a CUDA extension."""
import argparse
from hashlib import sha256
from pathlib import Path

from . import grouped_sources
from .fastpath import _PROFILES, specialize_grouped


def check(model, src):
    keys = ("forward", "reverse")
    plan = "both" if model == "off" else "reverse_only"
    legacy = grouped_sources(src, model)
    assert legacy == grouped_sources(src, model, plan, use_fastpath=True)
    tuned = grouped_sources(src, model, use_fastpath=True)
    for key, hashes in zip(keys, _PROFILES[model]):
        assert tuple(sha256(v[key].encode()).hexdigest() for v in (legacy, tuned)) == hashes
        changed = {**legacy, key: legacy[key] + "\n"}
        assert specialize_grouped(changed, model) == changed
    assert specialize_grouped(legacy, "unknown") == legacy
    assert specialize_grouped(tuned, model) == tuned
    print(model, "baseline, tuned kernels and fallback verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("off", "omat"))
    parser.add_argument("forward", type=Path)
    parser.add_argument("reverse", type=Path)
    args = parser.parse_args()
    check(
        args.model,
        tuple(
            p.read_text().split("// SYMMETRIX_STAGE_METADATA_BEGIN")[0]
            for p in (args.forward, args.reverse)
        ),
    )
