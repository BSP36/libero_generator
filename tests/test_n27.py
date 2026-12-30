"""LIBERO-90 N-27: the drawer goal's side inset and the reach admission, default off."""
from libero_generator.common.params import PlanParams
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options
from libero_generator.sequences import SequenceParams

N27 = "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet"
DRAWER_TASKS = ("KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it",
                "KITCHEN_SCENE1_put_the_black_bowl_on_the_plate", "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack")


def test_contain_options_default_off():
    c = PP()
    assert c.contain_inset == 0.0 and c.contain_reach == 0.0
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"):
        c = PP(); suite_options.apply(suite, PlanParams(), c)
        assert c.contain_inset == 0.0 and c.contain_reach == 0.0


def test_n27_task_options():
    seq, prm = SequenceParams(), PlanParams()
    suite_options.apply("libero_90", prm, seq); suite_options.apply_task_options("libero_90", N27, prm, seq)
    assert seq.child["contain_inset"] == 0.06 and seq.child["contain_reach"] == 0.01
    assert seq.child["flow"] is True and prm.a_max == 0.00075                  # N-27's other options kept
    for t in DRAWER_TASKS:                                                    # no other task gets them
        assert "contain_inset" not in suite_options.task_options("libero_90", t)
        assert "contain_reach" not in suite_options.task_options("libero_90", t)
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.task_options(suite, N27) == {}
