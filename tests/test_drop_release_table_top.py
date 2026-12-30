"""LIBERO-90: the early drop release (drop_release_near, N-38 / N-85) and the table-top set-down of table regions are off
by default and on only for LIBERO-90."""
from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.runtime import suite_options as so

N38 = "KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate"
N85 = "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy"


def test_default_off():
    assert CtrlParams().drop_release_near == 0.0
    assert "drop_release_near" not in so.SUITE_OPTIONS["libero_90"]


def test_task_scoped():
    assert so.task_options("libero_90", N38)["drop_release_near"] == 0.005
    assert so.task_options("libero_90", N85)["drop_release_near"] == 0.005
    assert so.task_options("libero_90", N38)["region_table_top"] is False
    assert so.task_options("libero_90", "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate") == {}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert so.task_options(suite, N38) == {}


def test_table_top_libero90_only():
    c = CtrlParams()
    assert c.region_table_top is False and c.region_press is None and c.region_setdown_blend == 0.0
    from libero_generator.common.params import PlanParams
    assert PlanParams().setdown_blend == 0.0
    o = so.SUITE_OPTIONS["libero_90"]
    assert o["region_table_top"] is True and o["region_press"] == 0.002 and o["region_setdown_blend"] == 2.0
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert "region_table_top" not in so.SUITE_OPTIONS.get(suite, {})
