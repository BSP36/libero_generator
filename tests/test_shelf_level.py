"""The level pinch candidates (primitives/pick_and_place/shelf_level.py) on a synthetic shelf compartment."""
import itertools

import numpy as np

from libero_generator.common import posed
from libero_generator.common.scene import Body, Scene
from libero_generator.primitives.pick_and_place import shelf_level as SL
from libero_generator.primitives.pick_and_place.params import CtrlParams


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    C = np.array([[x, y, z] for x, y, z in itertools.product(*zip(lo, hi))])
    return Body(name, lo, hi, C, geoms=[name], exact=True)


def _shelf(obj_lo, obj_hi):
    """a compartment open toward +y (back wall at y -0.36, sides at x +-0.16, floor 0.90, board 0.99), the object inside"""
    B = {"shelf#back": _box("shelf#back", [-0.17, -0.37, 0.90], [0.17, -0.36, 1.13]),
         "shelf#l": _box("shelf#l", [-0.17, -0.37, 0.90], [-0.16, -0.17, 1.13]),
         "shelf#r": _box("shelf#r", [0.16, -0.37, 0.90], [0.17, -0.17, 1.13]),
         "shelf#board": _box("shelf#board", [-0.17, -0.37, 0.989], [0.17, -0.17, 0.991]),
         "obj": _box("obj", obj_lo, obj_hi)}
    return Scene(bodies=B, support_z=0.90, gripper=[], site_pos=np.zeros(3), site_quat=np.array([0, 0, 0, 1.0]),
                 finger_axis=np.array([0, 1.0, 0]), pad_gap=0.075, pad_center_dz=0.0, tip_dz=0.0)


def test_flag_off_by_default():
    assert CtrlParams().shelf_level is False


def test_level_candidates_come_through_the_opening():
    sc = _shelf([-0.03, -0.31, 0.90], [0.03, -0.25, 0.976])           # a 6 cm can, 7.6 cm tall, in the lower compartment
    c = CtrlParams(shelf_level=True)
    obs = posed.obstacles(sc, skip={"obj"})
    out = SL.level_candidates(sc.bodies["obj"], obs, sc.support_z, 0.075, c)
    assert out
    for cost, kind, pad, f, a, rec in out:
        assert kind == "box_side" and rec["level"]
        assert a[1] < -0.8                                               # the hand moves into the shelf (-y): it comes from +y
        assert abs(f[2]) < 1e-9 and abs(f @ a) < 1e-9                    # finger axis horizontal, across the approach
        assert pad[2] - 0.90 >= c.shelf_level_floor - 1e-9
    best = min(out, key=lambda r: r[0])
    assert best[5]["off_deg"] <= 10 and best[5]["roll"] == 90.0          # straight in, level first


def test_too_wide_or_too_low_gives_none():
    c = CtrlParams(shelf_level=True)
    sc = _shelf([-0.041, -0.30, 0.90], [0.041, -0.26, 0.9174])         # butter long side to the opening (8.2 cm across, 1.7 cm high)
    assert SL.level_candidates(sc.bodies["obj"], posed.obstacles(sc, skip={"obj"}), 0.90, 0.075, c) == []
    sc = _shelf([-0.04, -0.32, 0.90], [0.04, -0.24, 0.96])             # 8 cm across any horizontal direction
    assert SL.level_candidates(sc.bodies["obj"], posed.obstacles(sc, skip={"obj"}), 0.90, 0.075, c) == []


def test_level_flags_off_by_default():
    c = CtrlParams()
    assert c.shelf_level_join is False and c.shelf_level_setdown is False and c.shelf_level_stall_n == 0
