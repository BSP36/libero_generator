"""Task resolution from BDDL goals (no simulator needed)."""
import pytest

from libero_generator.tasks import resolve
from libero_generator.tasks.bddl import goal_literals

OBJECT_TASK = """(define (problem LIBERO_Floor_Manipulation)
  (:domain robosuite)
  (:language Pick the alphabet soup and place it in the basket)
  (:goal
    (And (In alphabet_soup_1 basket_1_contain_region))
  )
)"""


def test_goal_literals():
    assert goal_literals(OBJECT_TASK) == [("In", "alphabet_soup_1", "basket_1_contain_region")]


def test_in_container_resolves_to_pick_and_drop():
    spec = resolve(OBJECT_TASK)
    assert spec.primitive == "pick_and_drop" and spec.args == dict(target="alphabet_soup_1", dest="basket_1")


def test_unknown_goal_is_reported():
    with pytest.raises(NotImplementedError):
        resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", "(Fly wooden_cabinet_1_middle_region)"))


def test_turnon_resolves_to_turn_on_off():
    spec = resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", "(Turnon flat_stove_1)"))
    assert spec.primitive == "turn_on_off" and spec.args == dict(target="flat_stove_1", on=True)
    spec = resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", "(Turnoff flat_stove_1)"))
    assert spec.args["on"] is False


def test_open_close_resolves():
    spec = resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", "(Open wooden_cabinet_1_middle_region)"))
    assert spec.primitive == "open_close" and spec.args == dict(target="wooden_cabinet_1_middle_region", open=True)


def test_no_implicit_open_for_an_open_shelf():
    """The wooden_two_layer_shelf has no door or drawer: an In into its regions gets no implicit Open (LIBERO-90 KITCHEN_SCENE9 / STUDY_SCENE4);
    a drawer still does."""
    from libero_generator.sequences.order import plan_steps
    from libero_generator.tasks.resolve import SINGLE
    for region in ("wooden_two_layer_shelf_1_top_region", "wooden_two_layer_shelf_1_bottom_region"):
        steps = plan_steps([["In", "black_book_1", region]], SINGLE)
        assert [s["literal"][0] for s in steps] == ["In"]
    steps = plan_steps([["In", "akita_black_bowl_1", "wooden_cabinet_1_top_region"]], SINGLE)
    assert [s["literal"][0] for s in steps] == ["Open", "In"] and steps[0]["implicit"]


def test_in_shelf_compartment_resolves_to_insert():
    """In(obj, wooden_two_layer_shelf region): the insert primitive alone (no sequence, no Open)."""
    for region in ("wooden_two_layer_shelf_1_top_region", "wooden_two_layer_shelf_1_bottom_region"):
        spec = resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", f"(In chefmate_8_frypan_1 {region})"))
        assert spec.primitive == "insert" and spec.args == dict(target="chefmate_8_frypan_1", dest=region)
    spec = resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", "(In white_yellow_mug_1 microwave_1_heating_region)"))
    assert spec.primitive == "sequence" and [s["primitive"] for s in spec.args["steps"]] == ["open_close", "insert"]


def test_bowl_into_container_resolves_to_pick_and_place():
    spec = resolve(OBJECT_TASK.replace("(In alphabet_soup_1 basket_1_contain_region)", "(In akita_black_bowl_1 wooden_tray_1_contain_region)"))
    assert spec.primitive == "pick_and_place" and spec.args == dict(target="akita_black_bowl_1", dest="wooden_tray_1")



def test_flow_off_everywhere():
    from libero_generator.common.params import PlanParams
    from libero_generator.primitives.pick_and_drop.params import CtrlParams as DropCtrl
    from libero_generator.primitives.pick_and_place.params import CtrlParams as PlaceCtrl
    from libero_generator.runtime import suite_options
    for cls in (DropCtrl, PlaceCtrl):
        assert cls().flow is False
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            ctrl = cls(); suite_options.apply(suite, PlanParams(), ctrl)
            assert ctrl == cls()
        ctrl = cls(); suite_options.apply("libero_90", PlanParams(), ctrl)
        assert ctrl.flow is False                                      # off suite-wide for libero_90 too (runtime/suite_options.py)
