"""Per-task LIBERO-90 execution options (runtime/suite_options.TASK_OPTIONS) and the approach bow cap."""
from libero_generator.common.approach import capped_bulge
from libero_generator.common.params import PlanParams
from libero_generator.primitives.open_close.params import CtrlParams as OC
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options
from libero_generator.sequences import SequenceParams


def test_task_options_libero90_only():
    assert set(suite_options.TASK_OPTIONS) == {"libero_90"}
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for task in suite_options.TASK_OPTIONS["libero_90"]:
            prm, pp, oc, seq = PlanParams(), PP(), OC(), SequenceParams()
            assert suite_options.apply_task_options(suite, task, prm, pp) == {} and prm == PlanParams() and pp == PP()
            assert suite_options.apply_task_options(suite, task, PlanParams(), oc) == {} and oc == OC()
            assert suite_options.apply_task_options(suite, task, PlanParams(), seq) == {} and seq.child == {}
    assert suite_options.task_options("libero_90", "no_such_task") == {}


def test_task_options_applied_after_suite_options():
    for task, opts in suite_options.TASK_OPTIONS["libero_90"].items():
        ctrl = OC() if "drawer_of_the_cabinet" in task and task.split("_")[2] in ("open", "close") else PP()
        prm = PlanParams()
        suite_options.apply("libero_90", prm, ctrl)
        done = suite_options.apply_task_options("libero_90", task, prm, ctrl)
        assert done == opts
        for k, v in opts.items():
            assert getattr(prm, k, getattr(ctrl, k, None)) == v


def test_task_options_known_keys():
    """Every per-task key is a PlanParams field (or a primitive control field), so it is applied and never silently dropped."""
    for opts in suite_options.TASK_OPTIONS["libero_90"].values():
        for k in opts:
            assert hasattr(PlanParams(), k) or hasattr(PP(), k) or hasattr(OC(), k)


def test_capped_bulge():
    assert PlanParams().bulge_rel_max == 0.0
    assert capped_bulge(0.0225, 0.045, 0.0) == 0.0225              # off: the drawn bow unchanged
    assert abs(capped_bulge(0.0225, 0.045, 0.15) - 0.00675) < 1e-12
    assert abs(capped_bulge(-0.0225, 0.045, 0.15) + 0.00675) < 1e-12
    assert capped_bulge(0.004, 0.20, 0.15) == 0.004                # a long approach keeps its bow
