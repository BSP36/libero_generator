"""runtime/strategy.py: one candidate family per task (LIBERO-90 only)."""
from libero_generator.runtime import strategy, suite_options


def _r(steps=0.9, jerk=0.8, sparc=1.0, n=100):
    return dict(five=dict(n_steps=n), five_ratio=dict(n_steps=steps, avg_cartesian_jerk=jerk, sparc=sparc))


def test_scope():
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.strategy(suite) == {}
    assert suite_options.strategy("libero_90").get("cand_prefer") is True


def test_box(monkeypatch):
    monkeypatch.setattr(strategy, "MAX_STEPS", 300)                                      # whatever LG_MAX_STEPS the caller has set
    assert strategy.box_violations(_r()) == set()
    assert strategy.box_violations(_r(jerk=1.0)) == {"avg_cartesian_jerk"}
    assert strategy.box_violations(_r(sparc=1.11, steps=1.2)) == {"sparc", "n_steps"}
    assert strategy.box_violations(_r(n=301)) == {"steps>300"}


def test_prefer():
    a, b = ("arc+corner", None, _r()), ("profile+profile", None, _r())
    sc = {"arc+corner": 1.0, "profile+profile": 0.97}
    score = lambda x: sc[x[0]]
    assert strategy.prefer([a, b], b, None, score) == (b, None)                          # no preference: the score rule
    assert strategy.prefer([a, b], b, "arc+corner", score) == (a, "preferred kept")
    assert strategy.prefer([b], b, "arc+corner", score) == (b, "preferred invalid")
    assert strategy.prefer([a, b], a, "arc+corner", score) == (a, "preferred best")
    assert strategy.prefer([a, b], b, "arc+corner", score, tol=0.02)[1] == "preferred score > tol"
    a2 = ("arc+corner", None, _r(jerk=1.05))
    assert strategy.prefer([a2, b], b, "arc+corner", score) == (b, "preferred breaks box: avg_cartesian_jerk")
    b2 = ("profile+profile", None, _r(jerk=1.02))                                        # both outside on jerk: keep the preference
    assert strategy.prefer([a2, b2], b2, "arc+corner", score)[0] is a2


def test_table():
    t = strategy.preference_table()
    assert t["tasks"] and all(k.startswith("libero_90/") for k in t["tasks"])
    v = {c["preferred"] for e in t["tasks"].values() for c in e["candidates"].values()}
    assert v <= {"arc+corner", "profile+profile"}
    assert strategy.preferred("libero_spatial", "anything", "carry_path+place_path") is None


def test_task_options():
    t = strategy.preference_table()["tasks"]
    task = next(k for k, v in t.items() if (v.get("route") or {}).get("active"))
    off = next(k for k, v in t.items() if (v.get("route") or {}) and not v["route"].get("active"))
    assert strategy.task_options(*off.split("/", 1), {"route_prefer": True}) == {}
    suite, name = task.split("/", 1)
    assert strategy.task_options(suite, name, {}) == {}
    assert strategy.task_options(suite, name, {"route_prefer": True}) == {"route_prefer": t[task]["route"]["preferred"]}
    from libero_generator.common.params import PlanParams
    from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
    for s4 in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        pp = PP(); assert suite_options.apply_task(s4, name, PlanParams(), pp) == {} and pp == PP()
    assert PP().route_prefer is None


def test_table_fields():
    """ops/strategy_pref.json holds the fields this module reads, and only N-27 is strict."""
    t = strategy.preference_table()["tasks"]
    n27 = "libero_90/KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet"
    strict = []
    for k, e in t.items():
        assert set(e) <= {"candidates", "route"} and e["candidates"], k
        for key, c in e["candidates"].items():
            assert set(c) <= {"preferred", "active", "strict"} and isinstance(c["active"], bool), (k, key)
            assert key == "carry_path+place_path" and c["preferred"] in ("arc+corner", "profile+profile"), (k, key)
            if c.get("strict"):
                assert c["active"]
                strict.append(k)
        if "route" in e:
            assert set(e["route"]) == {"preferred", "active"} and e["route"]["preferred"] in ("straight", "bow"), k
    assert strict == [n27]
    assert sum(1 for e in t.values() if e.get("route", {}).get("active")) == 12
    assert sum(1 for e in t.values() if not all(c["active"] for c in e["candidates"].values())) == 5
