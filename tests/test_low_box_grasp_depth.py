"""Default off: z-robust grasp depth of low boxes (PlanParams.low_box_depth) and low rims (low_rim_floor)."""
from dataclasses import replace

import numpy as np

from libero_generator.common.approach import depth_draw, grasp_pose, low_box_depth
from libero_generator.common.params import PlanParams
from libero_generator.common.scene import Q_OPEN, Body, GripperPart, Scene


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return Body(name, lo, hi, c, [0])


def _scene(h=0.0179):
    """A cream-cheese-like box (81 x 43 mm, h tall) alone on a support 3.6 mm under its bottom, the hand open above it."""
    parts = [GripperPart("hand", 0.031, 0.12, 0.1, False, 0.1, 0.03)] + \
            [GripperPart(f"finger{i}", -0.01305, 0.045, 0.06, True, 0.06, 0.012) for i in (1, 2)]
    bodies = {"cream_cheese_1_main": _box("cream_cheese_1_main", (0.0, 0.0, 0.4368), (0.0812, 0.0427, 0.4368 + h))}
    return Scene(bodies=bodies, support_z=0.4332, gripper=parts, site_pos=np.array([0.04, 0.02, 0.6]), site_quat=np.r_[0, 0, 0, 1.0],
                 finger_axis=np.array([0.0, 1.0, 0.0]), pad_gap=0.075, pad_center_dz=0.0036, tip_dz=-0.01305, finger_q=Q_OPEN)


def test_off_is_unchanged():
    sc = _scene(); p = PlanParams()
    assert p.low_box_depth == () and p.low_rim_floor == ()
    g0 = grasp_pose(sc, "cream_cheese_1", p)
    assert grasp_pose(sc, "cream_cheese_1", p, depth_u=0.7).bounds == g0.bounds            # the draw is ignored when off
    assert "low_box_depth_mm" not in g0.bounds


def test_low_box_tips_over_the_object_bottom():
    sc = _scene(); p = replace(PlanParams(), low_box_depth=(0.03, 0.0025, 0.0015, 0.0035))
    g = grasp_pose(sc, "cream_cheese_1", p)
    assert abs(g.z + sc.tip_dz + 0.0035 - (0.4368 + 0.0025)) < 1e-9 and g.bounds["low_box_depth_mm"] == 2.5
    lo = grasp_pose(sc, "cream_cheese_1", p, depth_u=-1.0); hi = grasp_pose(sc, "cream_cheese_1", p, depth_u=1.0)
    assert abs(lo.z + sc.tip_dz + 0.0035 - 0.4383) < 1e-9 and abs(hi.z + sc.tip_dz + 0.0035 - 0.4403) < 1e-9
    assert grasp_pose(_scene(0.05), "cream_cheese_1", p).bounds.get("low_box_depth_mm") is None   # taller than h_max: off


def test_applies_to_boxes_only_and_draw_stream():
    assert low_box_depth(replace(PlanParams(), low_box_depth=(0.03, 0, 0, 0)), 0.02, [0.06, 0.059]) is None   # round footprint
    assert depth_draw({"seed": None}) is None
    assert depth_draw({"seed": 3}) == float(np.random.default_rng([3, 0x6A5]).uniform(-1.0, 1.0))


def test_refined_hand_and_floor_guard():
    from dataclasses import replace as rp
    sc = _scene(); sc = rp(sc, gripper=[rp(q, name=q.name + ":tip") if q.finger else q for q in sc.gripper], tip_dz=-0.0096)
    g = grasp_pose(sc, "cream_cheese_1", replace(PlanParams(), low_box_depth=(0.03, 0.0, 0.0, 0.0)))
    assert abs(g.z + sc.tip_dz - (0.4368 + 0.001)) < 1e-9 and g.bounds["low_box_depth_mm"] == 1.0   # mesh tip, guard 1 mm
