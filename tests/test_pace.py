"""runtime/pace.py: the LIBERO-90 pacing rule."""
from libero_generator.common.params import PlanParams
from libero_generator.primitives.pick_and_drop import CtrlParams as DropCtrl
from libero_generator.primitives.pick_and_place import CtrlParams as PlaceCtrl
from libero_generator.runtime import suite_options
from libero_generator.runtime.pace import PaceParams, applies, pace_factor


def _ctrl(cls, suite):
    c = cls(); suite_options.apply(suite, PlanParams(), c); return c


def test_scope():
    for cls, name in ((PlaceCtrl, "pick_and_place"), (DropCtrl, "pick_and_drop")):
        assert not cls().pace and applies(_ctrl(cls, "libero_90"), name)
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            assert not applies(_ctrl(cls, suite), name)
        assert not applies(_ctrl(cls, "libero_90"), name, "off") and applies(_ctrl(cls, "libero_object"), name, "on")
    assert not applies(_ctrl(PlaceCtrl, "libero_90"), "open_close") and not applies(_ctrl(PlaceCtrl, "libero_90"), "sequence")


def test_rule():
    p = PaceParams()
    assert pace_factor(None) is None and pace_factor({}) is None
    assert pace_factor({"avg_cartesian_jerk": 0.8, "n_steps": 0.3}) is None        # gentle enough
    assert pace_factor({"avg_cartesian_jerk": 1.9, "n_steps": 0.9}) is None        # no steps margin
    f = pace_factor({"avg_cartesian_jerk": 1.95, "n_steps": 0.32})
    assert abs(f - (p.jerk_target / 1.95) ** (1 / p.jerk_exp)) < 1e-9             # jerk-bound
    f = pace_factor({"avg_cartesian_jerk": 3.0, "n_steps": 0.5})
    assert abs(f - (0.5 / p.steps_max) ** (1 / p.steps_exp)) < 1e-9                              # steps-bound: predicted steps ratio 0.6
    assert pace_factor({"avg_cartesian_jerk": 20.0, "n_steps": 0.1}) == p.f_min
    assert pace_factor({"avg_cartesian_jerk": 0.88, "n_steps": 0.3}) is None       # under f_skip: not worth a run


def test_dest_split_scope():
    assert not DropCtrl().top_dest_split and _ctrl(DropCtrl, "libero_90").top_dest_split
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert not _ctrl(DropCtrl, suite).top_dest_split


def test_task_reference_scope():
    """pace_ref defaults to the scene rule everywhere; libero_90 keeps it too (the task
    rule is selected by --set pace_ref=task); the four suites keep the scene rule (and are not paced)."""
    for cls in (PlaceCtrl, DropCtrl):
        assert cls().pace_ref == "scene" and _ctrl(cls, "libero_90").pace_ref == "scene"
        c = cls(); c.pace_ref = "task"; assert c.pace_ref == "task"
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            assert _ctrl(cls, suite).pace_ref == "scene"


def test_task_reference_file():
    """The frozen reference covers the 90 LIBERO-90 tasks with positive steps / jerk; ratios and the task rule."""
    from libero_generator.runtime.pace import TASK_PARAMS, pace_ratios, task_reference
    doc = task_reference()
    tasks = doc["tasks"]
    assert doc["version"] >= 1 and len(tasks) == 90 and all(k.startswith("libero_90/") for k in tasks)
    assert sorted(t["task_id"] for t in tasks.values()) == [f"N-{i:02d}" for i in range(1, 91)]
    assert all(t["n_steps"] > 0 and t["avg_cartesian_jerk"] > 0 and set(t) == {"task_id", "n_steps", "avg_cartesian_jerk"} for t in tasks.values())
    key, ref = next(iter(tasks.items()))
    suite, task = key.split("/")
    r = dict(suite=suite, task=task, five=dict(n_steps=0.5 * ref["n_steps"], avg_cartesian_jerk=0.9 * ref["avg_cartesian_jerk"]),
             five_ratio=dict(n_steps=0.5, avg_cartesian_jerk=0.5))
    rat, p = pace_ratios(r, "task")
    assert p == TASK_PARAMS and abs(rat["n_steps"] - 0.5) < 1e-12 and abs(rat["avg_cartesian_jerk"] - 0.9) < 1e-12
    assert abs(pace_factor(rat, p) - TASK_PARAMS.jerk_target / 0.9) < 1e-9          # jerk-bound: 0.9 -> 0.6
    assert pace_factor(*pace_ratios(r, "scene")) is None                              # scene ratios: jerk 0.5, nothing to do
    assert pace_ratios(dict(r, task="no_such_task"), "task")[0] is None
