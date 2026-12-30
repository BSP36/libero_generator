"""The strict fail-retry (non-target displacement > 0.5 mm / clearance < -1 mm also retried), LIBERO-90 only."""
import importlib.util
from pathlib import Path

from libero_generator.runtime import suite_options

FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _gen():
    spec = importlib.util.spec_from_file_location("generate_mod", Path(__file__).resolve().parents[1] / "scripts/generate.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_strict_retry_scoped_and_rule():
    assert suite_options.run_option("libero_90", "retry_strict", False) is True
    for s in FOUR:
        assert suite_options.run_option(s, "retry_strict", False) is False
    g = _gen()
    ok = dict(success=True, oracle_collided=False, accepted=True, max_disp_mm=0.0, min_clearance_mm=2.0)
    assert not g._failed(ok) and not g._failed(ok, True)
    for bad in (dict(ok, max_disp_mm=0.6), dict(ok, min_clearance_mm=-1.2)):
        assert not g._failed(bad)                 # the default (four suites): failure / oracle collision only
        assert g._failed(bad, True)
    assert not g._failed(dict(ok, max_disp_mm=0.5, min_clearance_mm=-1.0), True)
    assert g._strict_rec(ok, False) == {}
