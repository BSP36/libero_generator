"""skills/lift_off.py: the movable-support detection, the clear height, the straight-lift rule and
the path gate, and that the chain hooks do nothing without a movable support."""
from types import SimpleNamespace

import numpy as np
import pytest

from libero_generator.common.rotation import rodrigues
from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.skills import lift_off as L


def _body(lo, hi):
    return SimpleNamespace(lo=np.asarray(lo, float), hi=np.asarray(hi, float))


def _scene(**bodies):
    return SimpleNamespace(bodies={k: _body(*v) for k, v in bodies.items()})


def test_defaults():
    c = CtrlParams()
    assert c.lift_off is True and c.lift_off_margin > 0 and c.lift_off_blend > 0 and c.lift_off_hold >= 1
    assert c.lift_clear is False                       # the LIBERO-90 option of the same family stays off


def test_support_of_nested_bowl_on_ramekin():
    # nested geometry: white bowl (bottom 0.925) nested in the ramekin (top 0.942, bottom 0.900)
    sc = _scene(bowl=([-0.26, 0.19, 0.925], [-0.15, 0.30, 0.9726]), ramekin=([-0.2509, 0.1581, 0.900], [-0.1618, 0.2474, 0.942]),
                plate=([0.0003, 0.1463, 0.9], [0.1378, 0.2839, 0.9189]))
    assert L.support_of(sc, "bowl", {"bowl", "ramekin", "plate"}) == "ramekin"


def test_support_of_flat_and_fixed():
    sc = _scene(bowl=([0.0, 0.0, 0.9190], [0.1, 0.1, 0.97]), box=([-0.02, -0.02, 0.90], [0.12, 0.12, 0.9188]),
                stove=([-0.1, -0.1, 0.885], [0.2, 0.2, 0.955]))
    assert L.support_of(sc, "bowl", {"bowl", "box"}) == "box"             # flat on a movable box (S-04)
    assert L.support_of(sc, "bowl", {"bowl"}) is None                     # the stove is a fixture: never a movable support


def test_nested_support_excludes_flat_box():
    # regression guard: S-04's bowl flat on the cookie box (nested 0) must leave the chain unchanged
    flat = _scene(bowl=([0.0, 0.0, 0.9190], [0.1, 0.1, 0.97]), box=([-0.02, -0.02, 0.90], [0.12, 0.12, 0.9188]))
    assert L.nested_support(flat, "bowl", {"bowl", "box"}, CtrlParams().lift_off_nested_min) is None
    nest = _scene(bowl=([-0.26, 0.19, 0.925], [-0.15, 0.30, 0.9726]), ramekin=([-0.2509, 0.1581, 0.900], [-0.1618, 0.2474, 0.942]))
    assert L.nested_support(nest, "bowl", {"bowl", "ramekin"}, CtrlParams().lift_off_nested_min) == "ramekin"   # deep: 17 mm in
    shallow = _scene(ram=([0.0, 0.0, 0.9380], [0.09, 0.09, 0.98]), bowl=([-0.03, -0.03, 0.90], [0.12, 0.12, 0.9418]))
    assert L.nested_support(shallow, "ram", {"ram", "bowl"}, CtrlParams().lift_off_nested_min) == "bowl"         # shallow: 3.8 mm in


def test_support_of_rejects_neighbours():
    sc = _scene(bowl=([0.0, 0.0, 0.90], [0.1, 0.1, 0.95]), side=([0.2, 0.0, 0.90], [0.3, 0.1, 0.95]),  # beside, same table
                below=([0.0, 0.0, 0.85], [0.1, 0.1, 0.87]))                                        # 30 mm under: not touching
    assert L.support_of(sc, "bowl", {"bowl", "side", "below"}) is None


def test_held_clear_height():
    assert L.held_clear_height(0.925, 0.942, 0.006) == pytest.approx(0.023)
    assert L.held_clear_height(0.950, 0.942, 0.006) == 0.0


def _path(n=40, rise=0.08, side=0.10, turn_deg=20.0, lateral_from=0):
    t = np.linspace(0.0, 1.0, n)
    P = np.zeros((n, 3)); P[:, 2] = 0.9 + rise * np.sin(0.5 * np.pi * t)
    s = np.clip((np.arange(n) - lateral_from) / max(n - 1 - lateral_from, 1), 0, 1)
    P[:, 0] = side * s
    R = np.stack([rodrigues(np.array([0.0, 0.0, np.radians(turn_deg) * x])) for x in s])
    return P, R


def test_violates_and_gate():
    P, R = _path()
    v = L.violates(P, R, 0.023, 0.001, 1.0)
    assert v["bad"] and v["xy_mm"] > 1.0
    P2, R2, w = L.gate_path(P, R, 0.023, 0.015)
    rise = np.maximum.accumulate(P2[:, 2] - P2[0, 2])
    low = rise < 0.023
    assert np.allclose(P2[low, :2], P[0, :2]) and all(np.allclose(R2[j], R[0]) for j in np.nonzero(low)[0])
    assert np.allclose(P2[:, 2], P[:, 2])                                  # heights unchanged
    assert np.allclose(P2[-1], P[-1]) and np.allclose(R2[-1], R[-1])       # the end is the plan's
    assert not L.violates(P2, R2, 0.023, 0.001, 1.0)["bad"]
    assert np.all(np.diff(w) >= -1e-12)


def test_straight_path_is_kept():
    P, R = _path(lateral_from=30)                                          # rises 8 cm before moving sideways
    assert not L.violates(P, R, 0.023, 0.001, 1.0)["bad"]


def test_axis_lift():
    """A nested object lifted along its own lean (place_on.nested_lift): the shift along the axis is the straight lift."""
    n = 30; P = np.zeros((n, 3)); P[:, 2] = np.linspace(0.9, 0.98, n); ax = np.array([0.1, 0.0])
    rise = P[:, 2] - 0.9
    P[:, 0] = ax[0] * np.minimum(rise, 0.02)
    R = np.repeat(np.eye(3)[None], n, 0)
    assert L.violates(P, R, 0.02, 0.001, 1.0, axis_xy=ax)["bad"] is False
    assert 1.5 < L.violates(P, R, 0.02, 0.001, 1.0)["xy_mm"] <= 2.0     # sideways from the start before the rise of 20 mm


def test_hooks_inactive_without_support():
    ctx = SimpleNamespace(ctrl=CtrlParams(), lift_off_support=None, lift_off_info=None, grasp_kind="rim")
    assert not L.active(ctx)
    pl = SimpleNamespace(p=np.zeros((3, 3)), R=np.repeat(np.eye(3)[None], 3, 0), checks={})
    L.apply(ctx, pl)
    assert pl.checks == {}
    assert L.skip_slide_out(ctx, None) is False
    L.grasp_clearance(ctx, None)
    off = SimpleNamespace(ctrl=CtrlParams(lift_off=False), lift_off_support="ramekin", lift_off_info={}, grasp_kind="rim_under")
    assert not L.active(off) and L.skip_slide_out(off, None) is False
    on = SimpleNamespace(ctrl=CtrlParams(), lift_off_support="ramekin", lift_off_info={}, grasp_kind="rim")
    assert L.active(on)
    on.nested_geom = dict(lean=0.2, tip=np.r_[1.0, 0.0], axis=np.r_[0.0, 1.0, 0.0])   # S-06 dedicated grasp: its own nested lift
    assert not L.active(on)


# ---------------------------------------------------------------------------------------------------- rim raise
def _ramekin_in_bowl(bowl_top):
    from libero_generator.common.scene import Body, GripperPart, Scene

    def box(c, h, yaw=0.0):
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        return np.asarray(c, float) + (s * np.asarray(h, float)) @ Rz.T

    def body(name, boxes):
        cor = np.vstack(boxes); return Body(name, cor.min(0), cor.max(0), cor, list(range(len(boxes))))
    r = 0.045
    walls = [box([r * np.cos(a), r * np.sin(a), 0.045], [0.002, 0.008, 0.045], a) for a in np.radians(np.arange(0, 360, 20))]
    bodies = {"ramekin": body("ramekin", walls)}
    if bowl_top is not None:
        bodies["bowl"] = body("bowl", [box([0.0, 0.0, 0.5 * bowl_top], [0.10, 0.10, 0.5 * bowl_top])])
    grip = [GripperPart("hand", 0.030, 0.076, 0.1, False, eu=0.100, ew=0.024),
            GripperPart("finger1", -0.013, 0.049, 0.07, True, eu=0.067, ew=0.0135),
            GripperPart("finger2", -0.013, 0.049, 0.07, True, eu=0.067, ew=0.0135)]
    return Scene(bodies=bodies, support_z=0.0, gripper=grip, site_pos=np.array([0.0, 0.0, 0.3]), site_quat=np.r_[0, 0, 0, 1.0],
                 finger_axis=np.r_[0.0, 1.0, 0.0], pad_gap=0.041, pad_center_dz=0.0036, tip_dz=-0.013, finger_q=0.021)


def test_rim_raise():
    from libero_generator.common.grasp_rim import rim_grasp_pose
    from libero_generator.common.params import PlanParams
    prm = PlanParams()
    sc = _ramekin_in_bowl(0.0464)                     # the bowl needs the grasp 3.0 mm higher at every angle
    g0 = rim_grasp_pose(sc, "ramekin", prm)
    assert not g0.bounds["feasible"] and "rim_raise_mm" not in g0.bounds
    g = rim_grasp_pose(sc, "ramekin", prm, raise_max=0.006, w_raise=2.0)
    assert g.bounds["feasible"] and g.bounds["rim_raise_mm"] == pytest.approx(3.0, abs=0.05)
    assert g.z == pytest.approx(g0.z + 0.003, abs=5e-5) and g.z_pre >= g.z
    assert not rim_grasp_pose(sc, "ramekin", prm, raise_max=0.002, w_raise=2.0).bounds["feasible"]


def test_rim_raise_no_change_when_admissible():
    from libero_generator.common.grasp_rim import rim_grasp_pose
    from libero_generator.common.params import PlanParams
    prm = PlanParams()
    sc = _ramekin_in_bowl(None)
    g0 = rim_grasp_pose(sc, "ramekin", prm); g1 = rim_grasp_pose(sc, "ramekin", prm, raise_max=0.006, w_raise=2.0)
    assert g0.bounds == g1.bounds and g0.z == g1.z and np.allclose(g0.xy, g1.xy)


def test_flat_support_part():
    """The ramekin on the stove's burner part (#2); the frame part (#20) and a movable plate part never qualify."""
    from libero_generator.skills.grasp_targets import PlaceGrasp
    sc = _scene(**{"ramekin": ([-0.04, -0.04, 0.924], [0.04, 0.04, 0.966]),
                   "stove_main#2": ([-0.07, -0.07, 0.90], [0.07, 0.07, 0.9244]),
                   "stove_main#20": ([0.08, -0.1, 0.90], [0.1, 0.1, 0.955]),
                   "plate_main#1": ([-0.08, -0.08, 0.90], [0.08, 0.08, 0.9242]),
                   "table_main#0": ([-0.5, -0.5, 0.85], [0.5, 0.5, 0.9244])})
    assert PlaceGrasp._flat_support_part(sc, "ramekin", 0.015, {"plate_main", "ramekin"}) == ("stove_main#2", pytest.approx(0.9244))
    assert PlaceGrasp._flat_support_part(sc, "ramekin", 0.04, {"plate_main", "ramekin"}) is None      # pad not covered


def test_flat_support_part_thin_plate():
    """In the simulator: base box #0 top 0.925 under the ramekin (bottom 0.9243), the 1 mm collision_burner plate #2 at
    0.9295-0.9305 over the whole footprint: #2 is the floor (the higher top), a thick part at that height is not."""
    from libero_generator.skills.grasp_targets import PlaceGrasp
    fp = ([-0.3638, -0.2433], [-0.1738, -0.0533])
    sc = _scene(**{"ramekin": ([-0.3117, -0.1882, 0.9243], [-0.2226, -0.0989, 0.9664]),
                   "stove_main#0": ([*fp[0], 0.885], [*fp[1], 0.925]),
                   "stove_main#2": ([*fp[0], 0.9295], [*fp[1], 0.9305])})
    assert PlaceGrasp._flat_support_part(sc, "ramekin", 0.015, {"ramekin"}) == ("stove_main#2", pytest.approx(0.9305))
    thick = _scene(**{"ramekin": ([-0.3117, -0.1882, 0.9243], [-0.2226, -0.0989, 0.9664]),
                      "stove_main#5": ([*fp[0], 0.9200], [*fp[1], 0.9305])})
    assert PlaceGrasp._flat_support_part(thick, "ramekin", 0.015, {"ramekin"}) is None
