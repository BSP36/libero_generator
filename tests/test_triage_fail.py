"""skills/triage_fail.py: the two landing-spot helpers that need no planner (table_top_under, off_occupants). Synthetic boxes;
no environment."""
from types import SimpleNamespace

import numpy as np

from libero_generator.common.scene import Body
from libero_generator.skills import triage_fail as TF


def _body(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return Body(name, lo, hi, np.stack([lo, hi]))


def _snap():
    return SimpleNamespace(bodies=dict(
        table=_body("table", [-0.5, -0.6, 0.80], [0.5, 0.6, 0.90]),            # large (>= 0.5 m): a support
        counter=_body("counter", [0.0, -0.6, 0.80], [0.5, 0.0, 0.95]),         # large and higher, over part of the table
        stove=_body("stove", [-0.30, 0.10, 0.90], [-0.10, 0.30, 0.93]),        # small: an occupant, not a support
        plate=_body("plate", [-0.05, 0.35, 0.90], [0.05, 0.45, 0.92])))


def test_table_top_under_takes_the_highest_large_body_under_the_point():
    s = _snap()
    assert TF.table_top_under(s, "plate", np.array([-0.2, 0.2])) == 0.90       # the stove above it is small: not a table top
    assert TF.table_top_under(s, "plate", np.array([0.2, -0.3])) == 0.95       # table and counter: the higher one
    assert TF.table_top_under(s, "plate", np.array([0.5, 0.6])) == 0.90        # the edge counts
    assert TF.table_top_under(s, "plate", np.array([0.7, 0.0])) is None        # beside every large body
    assert TF.table_top_under(s, "counter", np.array([0.2, -0.3])) == 0.90     # the held body is never its own support
    assert TF.table_top_under(s, "table", np.array([-0.2, 0.2])) is None


def test_off_occupants_keeps_the_spots_whose_footprint_clears_every_occupant():
    s = _snap(); occ = [s.bodies["stove"]]; now = np.array([0.0, 0.40, 0.91])  # the plate's origin = its box centre
    cands = [np.array([-0.20, 0.20]),      # on the stove
             np.array([-0.02, 0.20]),      # 3 cm of clearance in x (footprint half-width 5 cm): closer than the margin
             np.array([0.00, 0.20]),       # 5 cm: passes
             np.array([-0.20, 0.40]),      # 5 cm in y: passes
             np.array([0.30, -0.30])]      # far away
    out = TF.off_occupants(cands, s, "plate", occ, None, now, 0.04)
    assert [tuple(q) for q in out] == [(0.00, 0.20), (-0.20, 0.40), (0.30, -0.30)]      # order kept
    assert getattr(out, "off", False) is True
    assert [tuple(q) for q in TF.off_occupants(cands, s, "plate", occ, None, now, 0.06)] == [(0.30, -0.30)]


def test_off_occupants_uses_the_offset_between_origin_and_box_centre():
    s = _snap(); occ = [s.bodies["stove"]]
    now = np.array([0.10, 0.40, 0.91])                                         # the origin lies 10 cm beside the box centre (+x)
    out = TF.off_occupants([np.array([0.10, 0.20])], s, "plate", occ, None, now, 0.04)   # box centre at x = 0.00: 5 cm clear
    assert [tuple(q) for q in out] == [(0.10, 0.20)] and out.off is True
    out = TF.off_occupants([np.array([0.00, 0.20])], s, "plate", occ, None, now, 0.04)   # box centre at x = -0.10: on the stove
    assert not hasattr(out, "off")


def test_off_occupants_returns_the_original_list_when_no_spot_passes():
    s = _snap(); occ = [s.bodies["stove"]]; now = np.array([0.0, 0.40, 0.91])
    cands = [np.array([-0.20, 0.20]), np.array([-0.15, 0.15])]
    out = TF.off_occupants(cands, s, "plate", occ, None, now, 0.04)
    assert out is cands and not hasattr(out, "off")
    assert TF.off_occupants(cands, s, "plate", [], None, now, 0.04).off is True          # no occupant: every spot passes
