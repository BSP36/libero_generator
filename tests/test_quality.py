"""Quality flags: default off, handle close gate, release-tail gap option."""
from types import SimpleNamespace as NS

import numpy as np

from libero_generator.primitives.insert.params import CtrlParams as InsertParams
from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.skills.quality import handle_aligned


def _skill(gate):
    P = np.array([[0.0, 0.0, 1.10], [0.10, 0.20, 1.00], [0.10, 0.20, 0.97]])
    return NS(ctx=NS(ctrl=NS(q_handle_gate=gate, q_handle_margin=0.008)), plan=NS(p=P, T=2), trigger_q=None)


def _grasp(kind="handle"):
    return NS(xy=np.array([0.10, 0.20]), z=0.97, finger_axis=np.array([1.0, 0.0, 0.0]), width=0.0255, contact_width=0.0255,
              bounds=dict(kind=kind))


def test_defaults_off():
    assert CtrlParams().q_handle_gate == 0.0
    assert InsertParams().q_handle_gate == 0.0


def test_handle_aligned():
    g = _grasp(); gap = 0.078                                  # free opening (78 - 25.5) / 2 - 8 = 18.25 mm across
    s = _skill(0.015)
    assert handle_aligned(s, 2, np.array([0.090, 0.194, 0.98]), gap, g)        # 10 mm across, 6 mm along
    assert s.trigger_q["k"] == 2
    assert not handle_aligned(_skill(0.015), 2, np.array([0.080, 0.20, 0.98]), gap, g)   # 20 mm across: beyond the opening
    assert not handle_aligned(_skill(0.015), 2, np.array([0.10, 0.18, 0.98]), gap, g)    # 20 mm along the handle
    assert not handle_aligned(_skill(0.015), 0, np.array([0.090, 0.194, 0.98]), gap, g)  # reference still moving sideways
    assert not handle_aligned(_skill(0.015), 2, np.array([0.090, 0.194, 0.98]), gap, _grasp("handle_tilted"))
    assert not handle_aligned(_skill(0.015), 2, np.array([0.090, 0.194, 0.98]), 0.030, g)    # nearly closed: 6 mm floor
