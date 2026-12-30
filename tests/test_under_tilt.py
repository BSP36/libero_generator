"""pick_and_place under_tilt (LIBERO-90): the overhang gate and the per-box clearance credit."""
import numpy as np

from libero_generator.common import posed
from libero_generator.primitives.pick_and_place.under_tilt import _clr, overhang


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    return type("B", (), {"lo": lo, "hi": hi, "geoms": [0], "corners": corners})()


def test_overhang_footprint_height_and_margin():
    bowl = _box([0.0, 0.0, 0.90], [0.1, 0.1, 0.95])
    handle = _box([0.0, -0.08, 1.08], [0.1, -0.02, 1.10])         # 2 cm beside the bowl's footprint, 13 cm above its top
    sc = type("Sc", (), {"bodies": {"bowl_main": bowl, "cab_main#15": handle}})()
    assert overhang(sc, "bowl_main", 0.25) is None                  # not over the footprint itself
    assert overhang(sc, "bowl_main", 0.25, 0.05) == "cab_main#15"   # within 5 cm of it
    assert overhang(sc, "bowl_main", 0.10, 0.05) is None            # too high above the top


def test_clr_credit():
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * 0.01
    sc = type("Sc", (), {"bodies": {"a": type("B", (), {"geoms": [0], "corners": s})(),
                                    "b": type("B", (), {"geoms": [0], "corners": s + [0.1, 0.0, 0.0]})()}})()
    obs = posed.obstacles(sc)
    P = np.array([[0.05, 0.0, 0.0], [0.0, 0.03, 0.0]])
    d0, j0 = posed.clearance(P, obs)
    d1, j1 = _clr(P, obs, np.zeros(2))
    assert abs(d0 - d1) < 1e-12 and j0 == j1 and abs(d0 - 0.02) < 1e-9
    d2, j2 = _clr(P, obs, np.array([0.002, 0.0]))                   # box a credited 2 mm: 22 mm, still nearer than b (40 mm)
    assert abs(d2 - 0.022) < 1e-9 and j2 == 0
