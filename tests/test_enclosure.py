"""common.enclosure: interior box of an open container and the inward margin of gripper points."""
import numpy as np

from libero_generator.common import enclosure as EN
from libero_generator.common.scene import Body, GripperPart, Scene


def _box(lo, hi):
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _drawer(yaw=0.0):
    """A drawer: floor 0.20 x 0.15 at z 1.00-1.01, four walls 6 mm thick up to z 1.06, an overhanging board at z 1.065."""
    parts = [((-0.10, -0.075, 1.00), (0.10, 0.075, 1.01)),
             ((-0.106, -0.075, 1.00), (-0.10, 0.075, 1.06)), ((0.10, -0.075, 1.00), (0.106, 0.075, 1.06)),
             ((-0.10, -0.081, 1.00), (0.10, -0.075, 1.06)), ((-0.10, 0.075, 1.00), (0.10, 0.081, 1.06)),
             ((-0.12, -0.10, 1.065), (0.12, -0.06, 1.07))]
    c, s = np.cos(yaw), np.sin(yaw); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cor = np.vstack([_box(lo, hi) @ Rz.T for lo, hi in parts])
    bodies = {"cab": Body("cab", cor.min(0), cor.max(0), cor, list(range(len(parts))))}
    return Scene(bodies=bodies, support_z=0.0, gripper=[], site_pos=np.zeros(3), site_quat=np.array([0, 0, 0, 1.0]),
                 finger_axis=np.array([1.0, 0, 0]), pad_gap=0.04, pad_center_dz=0.0, tip_dz=-0.01, finger_q=0.038), Rz


def test_interior_box_axis_aligned():
    sc, _ = _drawer()
    enc = EN.interior_box(sc, (0.01, 0.0, 1.03))
    assert enc is not None
    np.testing.assert_allclose(enc.lo, [-0.11, -0.075, -0.02], atol=1e-9)
    np.testing.assert_allclose(enc.hi, [0.09, 0.075, 0.03], atol=1e-9)
    assert np.isinf(enc.ceiling)                                         # the board does not cover the point
    enc2 = EN.interior_box(sc, (0.0, -0.07, 1.03))
    assert abs(enc2.ceiling - 0.035) < 1e-9 and enc2.walls["ceiling"] == "cab"


def test_interior_box_rotated_and_margin():
    sc, Rz = _drawer(np.radians(30))
    p = Rz @ np.array([0.0, 0.0, 1.03])
    enc = EN.interior_box(sc, p)
    s = sorted(np.round(enc.size[:2], 6))
    np.testing.assert_allclose(s, [0.15, 0.2], atol=1e-6)               # frame from the floor geom: the 0.2 x 0.15 interior
    inside = Rz @ np.array([0.09, 0.07, 1.02]); outside = Rz @ np.array([0.103, 0.0, 1.02]); above = Rz @ np.array([0.2, 0, 1.08])
    assert abs(EN.inside_margin(inside[None], enc) - 0.005) < 1e-6
    assert EN.inside_margin(outside[None], enc) < 0
    assert EN.inside_margin(above[None], enc) == np.inf                 # above the rim: not tested
    assert EN.inside_margin(np.vstack([inside, above]), enc) > 0


def test_no_floor():
    sc, _ = _drawer()
    assert EN.interior_box(sc, (0.5, 0.5, 1.03)) is None


def test_gripper_inside_fingers():
    sc, _ = _drawer()
    enc = EN.interior_box(sc, (0.0, 0.0, 1.03))
    fing = GripperPart("finger_tip", -0.02, 0.0, 0.06, True, 0.03, 0.01)
    hand = Scene(bodies={}, support_z=0.0, gripper=[fing], site_pos=np.zeros(3), site_quat=np.array([0, 0, 0, 1.0]),
                 finger_axis=np.array([1.0, 0, 0]), pad_gap=0.04, pad_center_dz=0.0, tip_dz=-0.01, finger_q=0.038)
    R0 = np.eye(3)
    m, _ = EN.gripper_inside(hand, (0.0, 0.0, 1.07), R0, R0, enc, 0.08)  # fingers at x = +-(0.04 .. 0.05), z 1.05-1.07: 5 cm inside the walls,
    assert abs(m - 0.04) < 1e-6                                          # 4 cm above the floor (the part above the rim untested)
    m2, part = EN.gripper_inside(hand, (0.07, 0.0, 1.07), R0, R0, enc, 0.08)   # the +x finger reaches 0.12 > 0.10
    assert m2 < 0 and part.endswith("+")
    Rq = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])                  # finger axis along y: 0.05 vs the 0.075 wall
    m3, _ = EN.gripper_inside(hand, (0.0, 0.0, 1.07), Rq, R0, enc, 0.08)
    assert abs(m3 - 0.025) < 1e-6


def test_grasp_heights():
    from types import SimpleNamespace
    from libero_generator.primitives.pick_and_place.drawer_interior import grasp_heights
    sc, _ = _drawer()
    enc = EN.interior_box(sc, (0.0, 0.0, 1.015))                        # rim at z 1.06
    pad = GripperPart("finger1_pad", -0.005, 0.012, 0.05, True, 0.04, 0.01)
    hand = SimpleNamespace(gripper=[pad])
    c = SimpleNamespace(drawer_rim_clear=0.004, drawer_min_pinch=0.008)
    out = grasp_heights(1.02, enc, hand, top=1.05, palm=0.028, c=c)     # hand bottom 1.048 < rim: raise to 1.036
    assert out[0] == (1.02, 0.0) and len(out) == 2 and abs(out[1][0] - 1.036) < 1e-9
    assert grasp_heights(1.02, enc, hand, top=1.035, palm=0.028, c=c) == [(1.02, 0.0)]   # pads would overlap 4 mm only
    assert grasp_heights(1.04, enc, hand, top=1.05, palm=0.028, c=c) == [(1.04, 0.0)]    # already over the rim


def test_relay_levels():
    from libero_generator.sequences.drawer_relay import _level
    assert _level("wooden_cabinet_1_middle_region") == (1, "wooden_cabinet_1")
    assert _level("white_cabinet_1_top_region") == (0, "white_cabinet_1")
    assert _level("main_table_plate_1_safe_region") == (None, None)
    from libero_generator.sequences import SequenceParams
    assert SequenceParams().drawer_relay is False


def test_drawer_turn_defaults():
    from libero_generator.primitives.pick_and_place.drawer_turn import fr_fixture
    from libero_generator.primitives.pick_and_place.params import CtrlParams
    assert fr_fixture("wooden_cabinet_1_bottom_region") == "wooden_cabinet_1"
    c = CtrlParams()
    assert c.drawer_turn is False and c.drawer_setdown is False and c.drawer_interior is False
