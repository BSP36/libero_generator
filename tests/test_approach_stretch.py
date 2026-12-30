"""LIBERO-90: uniform approach retime (approach_stretch) and the per-task SPARC options."""
import numpy as np

from libero_generator.common.params import PlanParams
from libero_generator.common.timing import stretch_retime
from libero_generator.primitives.pick_and_drop.params import CtrlParams as PD
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options
from libero_generator.sequences import SequenceParams

N27 = "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet"
N48 = "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket"
N46 = "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it"
N24 = "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer"


def test_approach_stretch_default_off():
    assert PP().approach_stretch == 1.0 and PD().approach_stretch == 1.0
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"):
        c = PD(); suite_options.apply(suite, PlanParams(), c); assert c.approach_stretch == 1.0


def test_stretch_retime():
    P = np.linspace([0.0, 0.0, 0.0], [0.1, 0.05, -0.02], 31); R = np.repeat(np.eye(3)[None], 31, 0)
    P1, R1 = stretch_retime(P, R, 1.0)
    assert P1 is P and R1 is R                                         # off: unchanged
    P2, R2 = stretch_retime(P, R, 1.5)
    assert len(P2) - 1 == 45 and np.allclose(P2[0], P[0]) and np.allclose(P2[-1], P[-1]) and np.allclose(R2[-1], R[-1])
    v, v2 = np.linalg.norm(np.diff(P, axis=0), axis=1), np.linalg.norm(np.diff(P2, axis=0), axis=1)
    assert abs(v2.max() - v.max() / 1.5) < 1e-9                        # speeds / f, same path
    d = np.cross(P2 - P[0], P[-1] - P[0])
    assert np.abs(d).max() < 1e-12


def test_sparc_task_options():
    seq = SequenceParams(); prm = PlanParams()
    suite_options.apply("libero_90", prm, seq); suite_options.apply_task_options("libero_90", N27, prm, seq)
    assert seq.child["flow"] is True and seq.child["sharp_arrive"] == 1.0 and seq.child["sharp_lift"] == 1.0 and prm.a_max == 0.00075
    c, prm = PD(), PlanParams()
    suite_options.apply("libero_90", prm, c); suite_options.apply_task_options("libero_90", N48, prm, c)
    assert c.flow and c.approach_stretch == 1.3 and c.skew_approach == 0.3 and prm.a_max == 0.0011
    seq, prm = SequenceParams(), PlanParams()
    suite_options.apply_task_options("libero_90", N46, prm, seq)
    assert seq.child["place_lift_raises"] == (0.02, 0.04) and seq.child["pan_a_max"] == 0.0006 and prm.a_max == 0.0011
    seq, prm = SequenceParams(), PlanParams()
    suite_options.apply_task_options("libero_90", N24, prm, seq)
    assert seq.child["v_contact"] == 0.004 and seq.child["blend_contact"] == 1.0 and prm.a_max == 0.0011
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for t in (N27, N48, N46, N24):
            assert suite_options.task_options(suite, t) == {}
