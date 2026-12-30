"""Per-task steps cap in the refinement keep rule (LIBERO-90 N-55 only)."""
import importlib.util
from pathlib import Path

from libero_generator.runtime import suite_options

FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
N55 = "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket"


def _gen():
    spec = importlib.util.spec_from_file_location("generate_mod", Path(__file__).resolve().parents[1] / "scripts/generate.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_refine_steps_cap_scoped():
    assert suite_options.refine_steps_max("libero_90", N55) == 1.1
    assert suite_options.refine_steps_max("libero_90", "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove") is None
    for s in FOUR:
        assert suite_options.refine_steps_max(s, N55) is None
    assert set(suite_options.TASK_REFINE_STEPS_MAX) == {"libero_90"}


def test_refine_over_steps_rule():
    g = _gen()
    best = dict(five=dict(n_steps=90), five_ratio=dict(n_steps=1.08))
    # longer and above the cap (reference scene: five_ratio): capped
    assert g._refine_over_steps(dict(five=dict(n_steps=92), five_ratio=dict(n_steps=1.12)), best, 1.1)
    # longer but inside the cap: kept
    assert not g._refine_over_steps(dict(five=dict(n_steps=91), five_ratio=dict(n_steps=1.09)), best, 1.1)
    # above the cap but not longer than the current best: kept (the cap never makes a run longer)
    assert not g._refine_over_steps(dict(five=dict(n_steps=90), five_ratio=dict(n_steps=1.15)), best, 1.1)
    # sampled scene (no five_ratio): against the task's frozen pacing reference (N-55: 83 steps -> cap 91.3)
    samp = lambda n: dict(five=dict(n_steps=n, avg_cartesian_jerk=4.0), suite="libero_90", task=N55)
    b = dict(five=dict(n_steps=88))
    assert g._refine_over_steps(samp(92), b, 1.1) and not g._refine_over_steps(samp(91), b, 1.1)
    # no reference at all: never capped
    assert not g._refine_over_steps(dict(five=dict(n_steps=99), suite="libero_90", task="no_such_task"), b, 1.1)


def test_strategy_route_entries():
    """N-70 / N-71 drop everywhere; route families of N-35 / N-39 / N-70 / N-71 (straight) and N-86 (bow); N-39 arc+corner."""
    from libero_generator.runtime import strategy
    st = suite_options.strategy("libero_90")
    for n in ("LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate",
              "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate"):
        assert suite_options.task_options("libero_90", n) == {"region_table_top": False}
        assert strategy.task_options("libero_90", n, st) == {"route_prefer": "straight"}
    assert strategy.task_options("libero_90", "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug", st) == \
        {"route_prefer": "straight"}
    moka = "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove"
    assert strategy.task_options("libero_90", moka, st) == {"route_prefer": "straight"}
    assert strategy.preferred("libero_90", moka, "carry_path+place_path") == "arc+corner"
    assert strategy.task_options("libero_90", "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy", st) == \
        {"route_prefer": "bow"}
    for s in FOUR:
        assert strategy.task_options(s, moka, suite_options.strategy(s)) == {}
