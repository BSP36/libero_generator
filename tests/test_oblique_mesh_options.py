"""LIBERO-90 options (N-86 white mug, N-25 bowl into the open bottom drawer): every option is off by default and
switched on only for libero_90 (runtime/suite_options.py); the mesh-based oblique finger check admits a 30 deg oblique pinch
that the box parts reject, and still rejects one whose finger reaches the far wall."""
import numpy as np

from libero_generator.common.grasp_rim import oblique_fingers_clear
from libero_generator.common.params import PlanParams
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options

from test_rim_handle import _mug_scene

FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def test_defaults_are_off():
    c = PP()
    assert c.rim_oblique_mesh is False and c.contain_drop3d is False
    assert c.contain_drop3d_margin == 0.010 and c.contain_drop3d_sag is None


def test_options_scoped_to_libero_90():
    for suite in FOUR:
        c = PP(); suite_options.apply(suite, PlanParams(), c); assert c == PP()
    c = PP(); suite_options.apply("libero_90", PlanParams(), c)
    opts = suite_options.SUITE_OPTIONS["libero_90"]
    assert opts["rim_oblique_mesh"] is True and opts["contain_drop3d"] is True
    assert c.rim_oblique_mesh and c.contain_drop3d and max(abs(o) for o in c.rim_handle_offsets) == 30.0


def _cloud(reach_out=0.052, reach_in=0.038, half_w=0.009):
    """Two thin fingers like the Panda meshes at the pads' / tips' heights, fully open (u, w, z rows)."""
    pts = []
    for sgn in (1.0, -1.0):
        for s in np.linspace(reach_in - 0.017, reach_out, 6):
            for w in (-half_w, 0.0, half_w):
                for z in (-0.010, 0.0, 0.012):
                    pts.append([sgn * s, w, z])
    return np.array(pts)


def test_mesh_cloud_admits_an_oblique_pinch_the_boxes_reject():
    sc = _mug_scene(handle=False, book=False)
    B = sc.bodies["mug"]; r = 0.045; th = np.radians(0.0)
    xy = np.array([r * np.cos(th), r * np.sin(th)]); z = 0.06
    u = np.array([np.cos(th + np.radians(30.0)), np.sin(th + np.radians(30.0))])
    assert not oblique_fingers_clear(sc, B, xy, u, th, z)
    assert oblique_fingers_clear(sc, B, xy, u, th, z, cloud=_cloud())
    u60 = np.array([np.cos(th + np.radians(70.0)), np.sin(th + np.radians(70.0))])
    assert not oblique_fingers_clear(sc, B, xy, u60, th, z, cloud=_cloud())
