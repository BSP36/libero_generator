"""Wine-rack flags: default off, reach-limited close gate, open-close lift hold."""
from types import SimpleNamespace as NS

import numpy as np

from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.primitives.open_close.params import CtrlParams as OCParams
from libero_generator.skills.wine import reach_aligned


def _skill(tol, kind="box"):
    P = np.array([[0.0, 0.0, 1.35], [0.03, -0.25, 1.30], [0.03, -0.25, 1.262]])
    return NS(ctx=NS(ctrl=NS(wn_reach_xy=tol), grasp_kind=kind), plan=NS(p=P, T=2), trigger_wn=None)


def test_defaults_off():
    assert CtrlParams().wn_reach_xy == 0.0
    assert OCParams().wn_hold_open == 0.0


def test_reach_aligned():
    g = NS(xy=np.array([0.03, -0.25]), z=1.262)
    s = _skill(0.015)
    assert reach_aligned(s, 2, np.array([0.039, -0.246, 1.272]), g)          # 9.8 mm drift during the vertical descent
    assert s.trigger_wn["k"] == 2
    assert not reach_aligned(_skill(0.015), 2, np.array([0.05, -0.25, 1.272]), g)   # 20 mm: beyond the tolerance
    assert not reach_aligned(_skill(0.015), 0, np.array([0.039, -0.246, 1.30]), g)  # reference not yet over the grasp point
    assert not reach_aligned(_skill(0.015, "rim"), 2, np.array([0.039, -0.246, 1.272]), g)
    assert not reach_aligned(_skill(0.015), 2, np.array([0.039, -0.246, 1.25]), g)   # below the grasp height
