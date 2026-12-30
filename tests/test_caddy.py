"""skills/caddy.py: the compartment gate, the fixture-only margin copies, the aperture command and
that every new option defaults to off. Geometry: a caddy's front compartment (book 30 mm thick, divider behind it, low front
wall, tall side walls), numbers from the simulator snapshot."""
from types import SimpleNamespace

import numpy as np

from libero_generator.common.scene import Body, GripperPart, Scene
from libero_generator.primitives.pick_and_drop.params import CtrlParams as DropCtrl
from libero_generator.primitives.pick_and_place.params import CtrlParams as PlaceCtrl
from libero_generator.skills import caddy as C


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cr = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    return Body(name=name, lo=lo, hi=hi, corners=cr, geoms=[0])


def _gripper_scene(sc):
    """A real Scene (dataclasses.replace needs one) holding only the gripper parts."""
    return Scene(bodies={}, support_z=0.0, gripper=sc.gripper, site_pos=np.zeros(3), site_quat=np.r_[0, 0, 0, 1.0],
                 finger_axis=np.r_[0, 1.0, 0], pad_gap=0.04, pad_center_dz=0.0, tip_dz=-0.013)


def _scene():
    b = {
        "black_book_1_main": _box("book", [-0.3849, -0.2069, 0.9008], [-0.3545, -0.0961, 1.0352]),
        "desk_caddy_1_main#4": _box("divider", [-0.4024, -0.2069, 0.8988], [-0.3943, -0.0732, 0.9856]),
        "desk_caddy_1_main#7": _box("front", [-0.3371, -0.3498, 0.8920], [-0.3290, 0.0698, 0.9611]),
        "desk_caddy_1_main#1": _box("side+", [-0.4705, -0.0782, 0.8896], [-0.3293, -0.0658, 1.0544]),
        "desk_caddy_1_main#9": _box("side-", [-0.4698, -0.2142, 0.9239], [-0.3300, -0.2070, 1.0391]),
        "mug_1_main": _box("mug", [-0.1535, -0.0656, 0.8851], [-0.0478, 0.0740, 0.9883]),
    }
    return Scene(bodies=b, support_z=0.0, gripper=[], site_pos=np.zeros(3),
                 site_quat=np.r_[0, 0, 0, 1.0], finger_axis=np.r_[0, 1.0, 0], pad_gap=0.04, pad_center_dz=0.0, tip_dz=-0.013)


def test_defaults_off():
    for c in (PlaceCtrl(), DropCtrl()):
        assert c.caddy_grasp is False and c.caddy_no_fallback is False
        assert c.caddy_pad_overlap > 0 and c.caddy_fixture_margin_z > 0 and c.caddy_fixture_margin_xy > 0
        assert all(a > 0.03 for a in c.caddy_apertures)
    p, d = PlaceCtrl(), DropCtrl()
    for k in ("caddy_wall_dist", "caddy_pad_overlap", "caddy_fixture_margin_z", "caddy_fixture_margin_xy", "caddy_apertures",
              "caddy_width_margin", "caddy_ap_band", "caddy_skews", "caddy_offsets"):
        assert getattr(p, k) == getattr(d, k), k                     # the two tasks' blocks stay the same


def test_enclosure_book_in_front_compartment():
    sc = _scene()
    enc = C.enclosure(sc, "black_book_1_main", {"desk_caddy_1_main"}, 0.03)
    assert enc is not None
    assert any(min(v[0], v[1]) < 0.003 for v in enc.values())        # the side walls touch the book's ends


def test_enclosure_needs_fixture_walls():
    sc = _scene()
    assert C.enclosure(sc, "black_book_1_main", set(), 0.03) is None   # the caddy not a fixture: not enclosed
    assert C.enclosure(sc, "mug_1_main", {"desk_caddy_1_main"}, 0.03) is None   # the mug on the table


def test_fixture_copies_touch_only_fixtures():
    sc = _scene()
    low = C._fixture_scene(sc, {"desk_caddy_1_main"}, 0.008)
    assert np.isclose(low.bodies["desk_caddy_1_main#1"].hi[2], 1.0544 - 0.008)
    assert low.bodies["desk_caddy_1_main#1"].corners[:, 2].max() <= 1.0544 - 0.008 + 1e-12
    assert low.bodies["mug_1_main"].hi[2] == sc.bodies["mug_1_main"].hi[2]
    m = C._fixture_margins(sc, {"desk_caddy_1_main"}, 0.004, 0.010)
    assert np.isclose(m.bodies["desk_caddy_1_main#4"].margin_dxy, -0.006) and m.bodies["mug_1_main"].margin_dxy == 0.0
    assert C._fixture_scene(sc, {"desk_caddy_1_main"}, 0.0) is sc


def test_aperture_scene_shrinks_fingers_only():
    g = [GripperPart("f", -0.013, 0.049, 0.05, True, eu=0.0669), GripperPart("h", 0.03, 0.08, 0.11, False, eu=0.1004)]
    sc = SimpleNamespace(gripper=g)
    out = C._aperture_scene(_gripper_scene(sc), 0.0175)
    assert np.isclose(out.gripper[0].eu, 0.0494) and out.gripper[1].eu == 0.1004
    assert C._aperture_scene(sc, 0.0) is sc


def test_aperture_command():
    ctx = SimpleNamespace(ctrl=PlaceCtrl())
    assert C.aperture_command(ctx, 0.04) == -1.0                      # no aperture planned: the ordinary open command
    ctx.caddy_aperture = 0.040
    assert C.aperture_command(ctx, 0.0400) == 0.0                     # hold
    assert C.aperture_command(ctx, 0.0300) == -1.0                    # open up to it
    assert C.aperture_command(ctx, 0.0500) == 1.0                     # close down to it


def test_internal_and_lower_defaults_off():
    for c in (PlaceCtrl(), DropCtrl()):
        assert c.caddy_internal_grasp is False
        assert 0.0 < c.caddy_int_accel <= 1.0 and c.caddy_int_depth > 0 and c.caddy_int_axis in ("dest", "handle")
    assert DropCtrl().caddy_lower is False


def test_skillchain_mirrors_gripper_only_for_internal():
    from libero_generator.skills.base import SkillChain
    sk = SimpleNamespace(gripper=lambda k, p, gap: -1.0)
    ch = SimpleNamespace(skills=[sk], i=0)
    assert SkillChain.gripper(ch, 0, None, 0.04) == -1.0              # unchanged without the internal grasp
    ch.caddy_internal = True
    assert SkillChain.gripper(ch, 0, None, 0.04) == 1.0               # closed on the approach, open to grip, closed to release


def test_enclosure_world_axes_snug_mug():
    # a snug mug: it touches both side walls (gap 0 / -0.3 mm); its footprint axes are turned by the handle
    sc = _scene()
    sc.bodies["mug_1_main"] = _box("mug", [-0.4617, -0.0655, 0.9008], [-0.3562, 0.0632, 1.0098])
    sc.bodies["desk_caddy_1_main#2"] = _box("side right", [-0.4705, 0.0632, 0.8896], [-0.3293, 0.0756, 1.0544])
    enc = C.enclosure(sc, "mug_1_main", {"desk_caddy_1_main"}, 0.03)
    assert enc is not None and 3 in enc
