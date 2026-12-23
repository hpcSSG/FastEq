"""CPU tests for the optional MACE-XL adapter. No Symmetrix or CUDA build required."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fasteq.xl.mace.equilinear import A1_DX, MaceEquiLinear, adapter, measured_route


class Atoms:
    numbers = SimpleNamespace(tolist=lambda: [8, 1, 1])

    def __len__(self):
        return 3


@pytest.fixture
def bridge(monkeypatch):
    dll = Mock()
    for name in ("xl_begin", "xl_stop", "xl_bind", "xl_prepare"):
        getattr(dll, name).return_value = 0
    monkeypatch.setattr(adapter, "lib", dll)
    monkeypatch.setattr(adapter, "load_backends", Mock())
    return dll


def test_bridge_is_optional(monkeypatch, tmp_path):
    monkeypatch.setattr(adapter, "lib", None)
    monkeypatch.setenv("FASTEQ_XL_BRIDGE", str(tmp_path / "absent.so"))
    assert measured_route("off", 10080) == A1_DX
    assert measured_route("omat", 60000) == (7, 2, 2, 6)
    with pytest.raises(ValueError):
        measured_route("off", 10000)
    with pytest.raises(FileNotFoundError, match="build_bridge.sh"):
        adapter.load_bridge()


def test_plan_lifetime_matches_the_bound_session(bridge):
    linear = MaceEquiLinear(Mock(), Atoms())
    for _ in range(2):
        with linear:
            linear.evaluate(A1_DX)
            linear.evaluate(A1_DX)
        with pytest.raises(RuntimeError, match="active context"):
            linear.evaluate(A1_DX)
    assert bridge.xl_prepare.call_count == 2
    bridge.xl_prepare.assert_called_with(2, 2)
    assert bridge.xl_clear.call_count == 2


def test_validation_and_cleanup(bridge):
    session = Mock()
    with pytest.raises(ValueError, match="failed evaluation"):
        with MaceEquiLinear(session, Atoms()) as linear:
            with pytest.raises(ValueError, match="Invalid EquiLinear route"):
                linear.prepare((0, 7, 2, 0))
            bridge.xl_prepare.assert_not_called()
            session.evaluate.side_effect = ValueError("failed evaluation")
            linear.evaluate(A1_DX)
    assert bridge.xl_stop.call_count == 2  # binding and the failed step
    bridge.xl_clear.assert_called_once_with()
    with MaceEquiLinear(Mock(), Atoms()):
        bridge.xl_bind.assert_called_with(3, 2)
