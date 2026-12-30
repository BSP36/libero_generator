"""LIBERO-90 rim grasp of a body with a handle (N-86): oblique finger axes and the turn weight are opt-in; the defaults
reproduce the radial-only search, and bodies without a handle are unaffected."""
import numpy as np

from libero_generator.common.grasp_rim import rim_grasp_pose
from libero_generator.common.params import PlanParams
from libero_generator.common.scene import Body, GripperPart, Scene
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options
from libero_generator.skills.lift_arc_drop import LiftArcDropParams


def _box(c, h, yaw=0.0):
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return np.asarray(c, float) + (s * np.asarray(h, float)) @ R.T


def _body(name, boxes):
    cor = np.vstack(boxes)
    return Body(name, cor.min(0), cor.max(0), cor, list(range(len(boxes))))


def _mug_scene(handle=True, book=True):
    """A 45 mm rim (18 wall slabs, top 0.09 m) with a handle at +y, a tall book at -y, the fingers along y (as LIBERO-90 N-86)."""
    r = 0.045
    walls = [_box([r * np.cos(a), r * np.sin(a), 0.045], [0.002, 0.008, 0.045], a) for a in np.radians(np.arange(0, 360, 20))]
    if handle:
        walls.append(_box([0.0, 0.065, 0.045], [0.004, 0.012, 0.02]))
    bodies = {"mug": _body("mug", walls)}
    if book:
        bodies["book"] = _body("book", [_box([0.0, -0.135, 0.065], [0.06, 0.03, 0.065])])
    grip = [GripperPart("hand", 0.030, 0.076, 0.1, False, eu=0.100, ew=0.024),
            GripperPart("finger1", -0.013, 0.049, 0.07, True, eu=0.067, ew=0.0135),
            GripperPart("finger2", -0.013, 0.049, 0.07, True, eu=0.067, ew=0.0135)]
    return Scene(bodies=bodies, support_z=0.0, gripper=grip, site_pos=np.array([0.0, 0.0, 0.3]), site_quat=np.r_[0, 0, 0, 1.0],
                 finger_axis=np.r_[0.0, 1.0, 0.0], pad_gap=0.041, pad_center_dz=0.0036, tip_dz=-0.013, finger_q=0.021)


OFFS = (0.0, -20.0, -15.0, -10.0, -5.0, 5.0, 10.0, 15.0, 20.0)


def test_defaults_are_the_radial_search():
    sc, prm = _mug_scene(), PlanParams()
    g0 = rim_grasp_pose(sc, "mug", prm)
    g1 = rim_grasp_pose(sc, "mug", prm, handle_offsets=(0.0,), w_offset=0.3, handle_w_rot=1.0)
    assert g0.bounds["rim_deg"] == g1.bounds["rim_deg"] and g0.yaw_delta == g1.yaw_delta
    assert "axis_offset_deg" not in g0.bounds and abs(np.degrees(g0.yaw_delta)) >= 30.0     # the handle and the book force a turn


def test_oblique_axis_turns_the_wrist_less():
    sc, prm = _mug_scene(), PlanParams()
    g0 = rim_grasp_pose(sc, "mug", prm)
    g = rim_grasp_pose(sc, "mug", prm, handle_offsets=OFFS, w_offset=0.3, handle_w_rot=2.0)
    assert g.bounds["feasible"] and g.bounds.get("axis_offset_deg", 0.0) != 0.0
    assert abs(np.degrees(g.yaw_delta)) <= abs(np.degrees(g0.yaw_delta)) - 5.0


def test_no_handle_no_change():
    sc, prm = _mug_scene(handle=False), PlanParams()
    g0 = rim_grasp_pose(sc, "mug", prm)
    g = rim_grasp_pose(sc, "mug", prm, handle_offsets=OFFS, w_offset=0.3, handle_w_rot=2.0)
    assert g.bounds["rim_deg"] == g0.bounds["rim_deg"] and g.yaw_delta == g0.yaw_delta and "axis_offset_deg" not in g.bounds


def test_options_scoped_to_libero_90():
    assert PP().rim_handle_offsets == (0.0,) and PP().rim_handle_w_rot == 1.0 and LiftArcDropParams().lower_a_max_shallow is None
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        c = PP(); suite_options.apply(suite, PlanParams(), c); assert c == PP()
        d = LiftArcDropParams(); suite_options.apply(suite, PlanParams(), d); assert d == LiftArcDropParams()
    c = PP(); suite_options.apply("libero_90", PlanParams(), c)
    assert c.rim_handle_offsets == (0.0, -30.0, -25.0) + OFFS[1:] + (25.0, 30.0) and c.rim_handle_w_rot == 2.0   # offsets up to +-30 deg
    from libero_generator.primitives.pick_and_drop.params import CtrlParams as PD
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        d = PD(); suite_options.apply(suite, PlanParams(), d); assert d == PD() and d.lower_a_max_shallow is None
    d = PD(); suite_options.apply("libero_90", PlanParams(), d)
    assert d.lower_a_max_shallow == 0.00065 and d.lower_a_max == PD().lower_a_max
