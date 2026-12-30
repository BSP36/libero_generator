"""Landing spot on a fixture's site nearest the object's start (place_on._near_goal, G-05's cabinet top)."""
from types import SimpleNamespace as NS

import numpy as np

from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.skills.place_on import _near_goal


def _env(site, mat, size):
    data = NS(get_site_xpos=lambda n: np.asarray(site, float), get_site_xmat=lambda n: np.asarray(mat, float))
    return NS(sim=NS(data=data), object_sites_dict={"top": NS(size=np.asarray(size, float))})


def _setup():
    # G-05-like: site turned 180 deg about z, half sizes 125 x 94 mm; cabinet top y -424..-147; bowl 107 mm wide
    e = _env((0.03, -0.26, 1.13), np.diag([-1.0, -1.0, 1.0]), (0.125, 0.094, 0.0015))
    body = lambda lo, hi: NS(lo=np.asarray(lo, float), hi=np.asarray(hi, float))
    snap = NS(bodies={"bowl": body((-0.12, -0.05, 0.9), (-0.0130, 0.0570, 0.95)), "cab": body((-0.126, -0.424, 0.91), (0.183, -0.147, 1.128))})
    return NS(tkey="bowl"), e, snap


def test_start_clamped_toward_front():
    ctx, e, snap = _setup(); c = CtrlParams()
    q = _near_goal(ctx, e, "top", snap, "cab", (-0.05, 0.0), c)
    r = 0.0535
    assert np.isclose(q[1], -0.147 - r - c.near_edge)                    # footprint near_edge inside the cabinet front
    assert np.isclose(q[0], -0.05)                                       # x already admissible: kept
    assert abs(q[1] - (-0.26)) <= 0.094 - c.near_inset + 1e-9            # origin near_inset inside the site box (On)


def test_inside_start_unchanged_and_empty_box_centre():
    ctx, e, snap = _setup(); c = CtrlParams()
    assert np.allclose(_near_goal(ctx, e, "top", snap, "cab", (0.0, -0.25), c), (0.0, -0.25))
    big = NS(lo=np.array([-0.2, -0.2, 0.9]), hi=np.array([0.2, 0.2, 0.95]))           # footprint wider than the top: centre
    snap.bodies["bowl"] = big
    assert np.allclose(_near_goal(ctx, e, "top", snap, "cab", (-0.07, 0.0), c), (0.03, -0.26))
