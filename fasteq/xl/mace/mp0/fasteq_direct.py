"""Compatibility entry point for the MP-0 direct renderer.

The XL source scripts also run in isolated environments without PyTorch.
Load the same standalone renderer that prepare_frontend.py installs.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_path = Path(__file__).resolve().parents[3] / "turbo" / "mace" / "fasteq_direct.py"
_spec = spec_from_file_location("_fasteq_turbo_mace_direct", _path)
_renderer = module_from_spec(_spec)
_spec.loader.exec_module(_renderer)


def __getattr__(name):
    return getattr(_renderer, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_renderer)))
