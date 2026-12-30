"""LIBERO-90 N-27 one strategy: strict candidate preference (default off), straight route, drop everywhere."""
from libero_generator.common.params import PlanParams
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import strategy, suite_options
from libero_generator.sequences import SequenceParams

N27 = "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet"
KEY = "carry_path+place_path"
FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _r(sparc):
    return dict(five=dict(n_steps=80), five_ratio=dict(n_steps=0.8, avg_cartesian_jerk=0.5, sparc=sparc))


def test_strict_prefer():
    a, b = ("arc+corner", None, _r(1.13)), ("profile+profile", None, _r(1.09))
    score = lambda x: {"arc+corner": 1.0, "profile+profile": 0.98}[x[0]]
    assert strategy.prefer([a, b], b, "arc+corner", score)[1] == "preferred breaks box: sparc"   # default: per-run box exception
    assert strategy.prefer([a, b], b, "arc+corner", score, box=False) == (a, "preferred kept")
    assert strategy.prefer([b], b, "arc+corner", score, box=False) == (b, "preferred invalid")  # validity still decides


def test_strict_only_n27():
    t = strategy.preference_table()["tasks"]
    strict = [k for k, v in t.items() if any(c.get("strict") for c in (v.get("candidates") or {}).values())]
    assert strict == [f"libero_90/{N27}"]
    assert strategy.strict("libero_90", N27, KEY) and strategy.preferred("libero_90", N27, KEY) == "arc+corner"
    for s in FOUR:
        assert not strategy.strict(s, N27, KEY)
    assert strategy.task_options("libero_90", N27, {"route_prefer": True}) == {"route_prefer": "straight"}


def test_n27_drop_everywhere():
    assert PP().contain_near_open == 0.0035                                   # default unchanged (L-04's slide rule)
    seq, prm = SequenceParams(), PlanParams()
    suite_options.apply("libero_90", prm, seq); suite_options.apply_task_options("libero_90", N27, prm, seq)
    assert seq.child["contain_near_open"] == 0.0
    for t, opts in suite_options.TASK_OPTIONS["libero_90"].items():
        assert t == N27 or "contain_near_open" not in opts
    for s in FOUR:
        assert suite_options.task_options(s, N27) == {}
