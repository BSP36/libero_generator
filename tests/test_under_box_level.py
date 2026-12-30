"""under_box level pass / grid entry (LIBERO-90 N-06): option scoping and the off-centre hand band model."""
import numpy as np

from libero_generator.common import posed
from libero_generator.common.params import PlanParams
from libero_generator.common.profile import required_z
from libero_generator.common.approach import Grasp
from libero_generator.common.scene import Q_OPEN, Body, GripperPart, Scene
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options


def _scene(du):
    lo, hi = np.array([-0.15, -0.02, 0.0]), np.array([-0.09, 0.02, 0.2])          # a wall 90..150 mm on the -u side
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    hand = GripperPart("hand:level0", 0.03, 0.12, 0.1, False, 0.095 if du else 0.104, 0.03, du=du)
    return Scene(bodies={"wall": Body("wall", lo, hi, c, [0])}, support_z=0.0, gripper=[hand], site_pos=np.zeros(3), site_quat=np.r_[0, 0, 0, 1.0],
                 finger_axis=np.array([1.0, 0.0, 0.0]), pad_gap=0.075, pad_center_dz=0.0, tip_dz=-0.01, finger_q=Q_OPEN)


def test_off_centre_band_used_by_profile_and_posed():
    """A hand band reaching 104 mm on +u but 86 mm on -u (du = +9 mm, eu = 95 mm) clears a wall 90 mm away on -u; the symmetric
    104 mm band does not. du = 0 keeps the symmetric rectangle."""
    prm = PlanParams(margin_xy=0.002)
    g = Grasp(target="x", xy=np.zeros(2), z=0.05, z_pre=0.05, finger_axis=np.array([1.0, 0, 0]), width=0.0, height=0.0, top=0.0, yaw_delta=0.0)
    sym, asy = _scene(0.0), _scene(0.009)
    assert required_z(sym, g, np.zeros(2), np.array([1.0, 0.0]), prm)[1] == "wall"
    assert required_z(asy, g, np.zeros(2), np.array([1.0, 0.0]), prm)[1] == ""
    p_sym = posed.part_points(sym)[0][1]; p_asy = posed.part_points(asy)[0][1]
    assert np.isclose(p_sym[:, 0].min(), -0.104) and np.isclose(p_asy[:, 0].min(), -0.086) and np.isclose(p_asy[:, 0].max(), 0.104)


def test_under_box_level_libero90_only():
    assert not PP().under_box_level and not PP().under_box_level_first
    c = PP(); suite_options.apply("libero_90", PlanParams(), c); assert c.under_box_level and c.under_box_level_first
    for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        c = PP(); suite_options.apply(s, PlanParams(), c); assert not c.under_box_level and not c.under_box_level_first
