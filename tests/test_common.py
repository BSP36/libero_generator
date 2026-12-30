"""Host-side checks of the numpy planning primitives (no simulator needed)."""
import numpy as np

from libero_generator.common.geometry import footprint, hpath, rect_hits_box
from libero_generator.common.rotation import rot2
from libero_generator.common.timing import Law, mj, mj_duration


def test_min_jerk_ends():
    assert mj(0.0) == 0.0 and mj(1.0) == 1.0 and abs(mj(0.5) - 0.5) < 1e-12


def test_mj_duration_respects_limits():
    D, v, a = 0.24, 0.01, 0.0016
    T = mj_duration(D, v, a)
    assert 1.875 * D / T <= v + 1e-12 and 5.7735 * D / T ** 2 <= a + 1e-12


def test_scurve_reaches_cruise_and_limits():
    law = Law(0.51, 0.013, 0.0013)
    assert law.kind == "scurve"
    t = np.arange(-2, law.T + 3)
    s = law(t) * 0.51; v = np.diff(s)
    assert abs(s[0]) < 1e-12 and abs(s[-1] - 0.51) < 1e-9
    assert np.all(np.diff(law(t)) >= -1e-12)
    assert v.max() <= 0.013 + 1e-9 and np.abs(np.diff(v)).max() <= 0.0013 * 1.01


def test_short_move_falls_back_to_min_jerk():
    assert Law(0.03, 0.013, 0.0013).kind == "minjerk"


def test_rect_box_separation():
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.1, 0.1])
    assert rect_hits_box(np.array([0.05, 0.05]), np.array([1.0, 0.0]), 0.01, 0.01, lo, hi)
    assert not rect_hits_box(np.array([0.2, 0.05]), np.array([1.0, 0.0]), 0.05, 0.01, lo, hi)
    u = rot2(np.array([1.0, 0.0]), np.pi / 4)                       # a rotated rectangle reaching the corner
    assert rect_hits_box(np.array([0.13, 0.13]), u, 0.05, 0.005, lo, hi)


def test_footprint_of_rotated_box():
    ang = np.radians(30); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    corners = np.array([[x, y, 0.0] for x in (-0.04, 0.04) for y in (-0.02, 0.02)])
    corners[:, :2] = corners[:, :2] @ R.T + [0.3, -0.1]
    c, axes, widths = footprint(corners)
    assert np.allclose(c, [0.3, -0.1], atol=1e-9) and np.allclose(widths, [0.08, 0.04], atol=1e-9)


def test_hpath_bulge_ends_and_peak():
    p = hpath([0, 0], [1, 0], np.array([0.0, 0.5, 1.0]), bulge=0.02)
    assert np.allclose(p[0], [0, 0]) and np.allclose(p[2], [1, 0]) and abs(abs(p[1, 1]) - 0.02) < 1e-12


def test_sharpen_end_keeps_path_and_end():
    import numpy as np
    from libero_generator.common.timing import mj, sharpen_end, sharpen_start
    T = 30; t = np.arange(T + 1)
    P = np.c_[0.1 * mj(t / T), 0 * t, -0.2 * mj(t / T)]; R = np.repeat(np.eye(3)[None], len(P), 0)
    for g in (1.0, 2.0):
        P2, R2, saved = sharpen_end(P, R, gain=g)
        assert saved > 0 and len(P2) == len(P) - saved
        assert np.allclose(P2[-1], P[-1]) and np.allclose(P2[0], P[0])
        assert np.allclose(P2[:, 0] / 0.1, P2[:, 2] / -0.2)            # still on the same straight path
        v = np.linalg.norm(np.diff(P2, axis=0), axis=1)
        assert np.all(np.diff(v[-3:]) < 0)                               # falls to rest
    P3, R3, s3 = sharpen_start(P, R)
    assert s3 > 0 and np.allclose(P3[0], P[0]) and np.allclose(P3[-1], P[-1])


def test_sharp_off_by_default():
    from libero_generator.primitives.pick_and_drop.params import CtrlParams as DropCtrl
    from libero_generator.primitives.pick_and_place.params import CtrlParams as PlaceCtrl
    for cls in (DropCtrl, PlaceCtrl):
        assert cls().sharp_arrive == 0.0 and cls().sharp_lift == 0.0


def test_skew_retime_keeps_path_and_cap():
    import numpy as np
    from libero_generator.common.timing import Law, retimed_index, skew_retime
    law = Law(0.3, 0.012, 0.0008); T = law.T; u = law(np.arange(T + 1))
    P = np.c_[0.3 * u, 0.1 * u, 0 * u]; R = np.repeat(np.eye(3)[None], T + 1, 0)
    v0 = np.linalg.norm(np.diff(P, axis=0), axis=1)
    P0, R0, tau0 = skew_retime(P, R, 0.0)
    assert P0 is P and np.array_equal(tau0, np.arange(T + 1))           # off: unchanged
    peaks = {}
    for c in (0.15, -0.15):
        P2, R2, tau = skew_retime(P, R, c)
        assert np.allclose(P2[0], P[0]) and np.allclose(P2[-1], P[-1])
        assert np.allclose(P2[:, 0] / 0.3, P2[:, 1] / 0.1)              # same straight path
        assert np.all(np.diff(tau) > 0) and tau[-1] == T and abs(len(P2) - len(P)) <= 3
        v = np.linalg.norm(np.diff(P2, axis=0), axis=1)
        assert v.max() <= v0.max() * (1 + 1e-6)                          # never faster than the reference's fastest step
        peaks[c] = float(np.sum(np.arange(len(v)) * v) / np.sum(v)) / len(v)   # speed-weighted centre (fraction of the move)
        assert retimed_index(tau, 0) == 0 and retimed_index(tau, T) == len(P2) - 1
    assert peaks[0.15] > 0.5 > peaks[-0.15]                              # c > 0 leans late, c < 0 early


def test_skew_off_by_default():
    from libero_generator.primitives.pick_and_drop.params import CtrlParams as DropCtrl
    from libero_generator.primitives.pick_and_place.params import CtrlParams as PlaceCtrl
    for cls in (DropCtrl, PlaceCtrl):
        assert cls().skew_approach == 0.0 and cls().skew_carry == 0.0
