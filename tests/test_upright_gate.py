"""The toppled verdict gates acceptance only with LG_UPRIGHT_GATE=on."""
import importlib.util
from pathlib import Path

from libero_generator.runtime import upright as U


def _gen():
    p = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
    spec = importlib.util.spec_from_file_location("generate_for_test", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_gate_default_off(monkeypatch):
    monkeypatch.delenv("LG_UPRIGHT_GATE", raising=False); assert not U.gate_enabled()
    monkeypatch.setenv("LG_UPRIGHT_GATE", "on"); assert U.gate_enabled()


def test_generate_upright_ok_follows_gate(monkeypatch):
    G = _gen()
    toppled = dict(success=True, oracle_collided=False, upright=dict(ok=False, reason="toppled"))
    monkeypatch.delenv("LG_UPRIGHT_GATE", raising=False)
    assert G._upright_ok(toppled) and G._good(toppled, strict=False) and "toppled" not in G.qc_flags(toppled)
    monkeypatch.setenv("LG_UPRIGHT_GATE", "on")
    assert not G._upright_ok(toppled) and not G._good(toppled, strict=False) and "toppled" in G.qc_flags(toppled)
