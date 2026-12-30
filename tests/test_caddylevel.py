"""Yaw fit of a held footprint in a compartment interior (skills/caddylevel.fit_yaw)."""
from types import SimpleNamespace

import numpy as np

from libero_generator.skills.caddylevel import fit_yaw


def _mug(cx=0.0, cy=0.0, r=0.0475, handle=0.08):
    """Corners of a mug footprint: a 24-gon rim of radius r and a handle reaching `handle` from the centre along +x."""
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]
    hnd = np.array([[cx + handle, cy - 0.007], [cx + handle, cy + 0.007], [cx + r, cy - 0.007], [cx + r, cy + 0.007]])
    xy = np.vstack([rim, hnd])
    return np.c_[xy, np.full(len(xy), 1.0)]


C = SimpleNamespace(cl_yaw_step=5.0, cl_yaw_tol=0.002, cl_wall=0.004)
INTERIOR = (np.array([-0.4627, -0.0658, 0.9008]), np.array([-0.3371, 0.0632, 1.0543]))


def test_mug_turns_handle_toward_a_corner():
    cor = _mug(); site = np.array([-0.05, 0.0])                # site on the rim opposite the handle
    f = fit_yaw(cor, site, INTERIOR, C)
    assert f is not None
    assert 25.0 <= abs(np.degrees(f["yaw"])) <= 65.0          # along a side only 1.6 mm per side: the diagonal wins
    assert f["clear"] >= 0.008
    # the fitted footprint lies inside the interior with the reported clearance
    d = f["yaw"]; R = np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
    q = (cor[:, :2] - site) @ R.T + f["goal"]
    lo, hi = INTERIOR
    assert np.all(q >= lo[:2] + f["clear"] - 1e-9) and np.all(q <= hi[:2] - f["clear"] + 1e-9)


def test_too_big_does_not_fit():
    assert fit_yaw(_mug(r=0.06, handle=0.095), np.array([-0.06, 0.0]), INTERIOR, C) is None


def test_small_object_keeps_its_yaw():
    f = fit_yaw(_mug(r=0.02, handle=0.02), np.array([-0.02, 0.0]), INTERIOR, C)   # round: every yaw ties
    assert f is not None and abs(f["yaw"]) < 1e-9             # ties within cl_yaw_tol: the smallest turn
