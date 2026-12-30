"""Step-count options (LIBERO-90 only): path_timing's refined time-law grid and profile_plan's apex blend; off by default."""
import numpy as np

from libero_generator.common.carry import path_timing, rise_curve
from libero_generator.common.params import PlanParams
from libero_generator.primitives.pick_and_place.place import profile_plan


def _arch():
    sd = np.linspace(0.0, 0.18, 181)
    z = np.minimum(rise_curve(sd, 0.5, 0.0, 0.11, 0.127, 3.0), rise_curve(0.18 - sd, 0.506, 0.0, 0.104, 0.117, 3.0))
    return np.c_[sd, np.zeros_like(sd), z]


def test_path_timing_resample_keeps_ends_and_removes_plateau():
    P = _arch()
    a = path_timing(P, 0.012, 0.0012, 0.0012)
    b = path_timing(P, 0.012, 0.0012, 0.0012, resample=0.0005)
    assert np.allclose(a[0], b[0]) and np.allclose(a[-1], b[-1])
    va, vb = np.linalg.norm(np.diff(a, axis=0), axis=1), np.linalg.norm(np.diff(b, axis=0), axis=1)
    assert vb.max() <= 0.012 + 1e-9
    # the unrefined law holds a constant speed over the first (31 mm) segment; the refined one keeps accelerating
    assert np.sum(np.abs(np.diff(va[:8])) < 1e-5) > np.sum(np.abs(np.diff(vb[:8])) < 1e-5)


def test_profile_plan_defaults_unchanged():
    s = np.linspace(0.0, 0.18, 401); xy = np.c_[s, np.zeros_like(s)]
    req = np.where(s > 0.01, 0.55, -np.inf)
    prm = PlanParams()
    a, _ = profile_plan(xy, 0.18, req, 0.5, 0.57, 0.506, prm)
    b, _ = profile_plan(xy, 0.18, req, 0.5, 0.57, 0.506, prm, apex=0.0, resample=0.0)
    assert a[1] == b[1] and np.array_equal(a[2], b[2])
    c, _ = profile_plan(xy, 0.18, req, 0.5, 0.57, 0.506, prm, apex=0.01, resample=0.0005)
    assert c[3] >= -1e-6                                    # the requirement still holds
