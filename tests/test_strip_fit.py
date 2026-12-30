"""LIBERO-90-only top-grasp strip fit (N-52); off for the four suites."""
from dataclasses import replace

import numpy as np

from libero_generator.common.approach import grasp_pose
from libero_generator.common.params import PlanParams
from libero_generator.common.scene import Q_OPEN, Body, GripperPart, Scene
from libero_generator.primitives.pick_and_drop.params import CtrlParams as PD
from libero_generator.runtime import suite_options

FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return Body(name, lo, hi, c, [0])


def _n52_scene():
    """An N-52 scene at the start: the butter (76 x 40 x 17 mm), the milk carton 58 mm away along
    the butter's short axis, the hand in levelled bands, the fingers open (75 mm)."""
    hand = [GripperPart("hand:level0", 0.031, 0.0477, 0.1, False, 0.1004, 0.0192), GripperPart("hand:level1", 0.0511, 0.0699, 0.1, False, 0.1003, 0.0207),
            GripperPart("hand:level2", 0.0724, 0.091, 0.1, False, 0.0977, 0.0316), GripperPart("hand:level3", 0.0913, 0.1096, 0.1, False, 0.104, 0.0316),
            GripperPart("hand:level4", 0.1142, 0.1229, 0.1, False, 0.0995, 0.0038)]
    fing = [GripperPart(f"finger{i}:tip", -0.0095, -0.0055, 0.05, True, 0.0523, 0.0092) for i in (1, 2)] + \
           [GripperPart(f"finger{i}:base", 0.0089, 0.045, 0.06, True, 0.0644, 0.013) for i in (1, 2)] + \
           [GripperPart(f"finger{i}_pad", -0.0048, 0.012, 0.04, True, 0.0455, 0.0086) for i in (1, 2)]
    bodies = {"butter_1_main": _box("butter_1_main", (0.0353, 0.0076, 0.4368), (0.1115, 0.0471, 0.4542)),
              "milk_1_main": _box("milk_1_main", (0.0451, -0.1035, 0.4368), (0.0976, -0.0504, 0.5679))}
    return Scene(bodies=bodies, support_z=0.4368, gripper=hand + fing, site_pos=np.array([-0.058, 0.0, 0.68]), site_quat=np.r_[0, 0, 0, 1.0],
                 finger_axis=np.array([-0.0005, 1.0, 0.0]), pad_gap=0.075, pad_center_dz=0.0036, tip_dz=-0.0095, finger_q=Q_OPEN)


def test_strip_fit_finds_the_skewed_end_grasp_only_when_enabled():
    sc = _n52_scene(); base = replace(PlanParams(), margin_xy=0.003, margin_z=0.0036)
    g0 = grasp_pose(sc, "butter_1", base)
    assert not g0.bounds["grasp_clear"] and g0.bounds["grasp_binding"].startswith("milk")
    assert grasp_pose(sc, "butter_1", replace(base, fit_strip=0.0)).bounds == g0.bounds        # 0 = the plain check, bit for bit
    g = grasp_pose(sc, "butter_1", replace(base, max_skew=35.0, fit_strip=0.016))
    assert g.bounds["grasp_clear"] and 25.0 <= g.bounds["skew_deg"] <= 35.0 and g.bounds["offset_mm"] >= 15.0
    assert g.width + base.width_margin <= 0.075                                                   # strip width, pads meet the butter


def test_strip_fit_libero90_only():
    assert not PD().top_strip_fit and PlanParams().fit_strip == 0.0
    c = PD(); suite_options.apply("libero_90", PlanParams(), c); assert c.top_strip_fit
    for s in FOUR:
        c = PD(); suite_options.apply(s, PlanParams(), c); assert not c.top_strip_fit
