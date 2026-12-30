"""Host-side checks of the sequence composer's step-transition rules: an implicit Open that already
holds is skipped by _start, so the transition checks must look at the step that really runs next."""
import numpy as np

from libero_generator.common.paths import Path
from libero_generator.sequences.composer import SequencePolicy
from libero_generator.sequences.order import plan_steps
from libero_generator.tasks.resolve import SINGLE

MW = "microwave_1_heating_region"
TOP = "wooden_cabinet_1_top_region"
TWO_MW = [["In", "white_yellow_mug_1", MW], ["In", "porcelain_mug_1", MW]]
TWO_DRAWER = [["In", "akita_black_bowl_1", TOP], ["In", "plate_1", TOP]]
OPEN_IN = [["Open", TOP], ["In", "akita_black_bowl_1", TOP]]          # the LIBERO-90 KITCHEN_SCENE1 goal shape


def _policy(steps, holds):
    """A composer without an environment: literal i holds when holds(i)."""
    pol = SequencePolicy(None, steps, render=None)
    pol._literal_holds = holds
    return pol


def _tail(T=6):
    p = np.c_[np.linspace(0.0, 0.05, T + 1), np.zeros(T + 1), np.full(T + 1, 1.0)]
    return Path(p, np.repeat(np.eye(3)[None], T + 1, 0), {})


def test_plan_steps_puts_an_implicit_open_after_a_step():
    for goal, first in ((TWO_MW, "insert"), (TWO_DRAWER, "pick_and_place"), (OPEN_IN, "open_close")):
        steps = plan_steps(goal, SINGLE)
        i = next(k for k, s in enumerate(steps) if s["primitive"] == first and not s.get("implicit"))
        assert steps[i + 1].get("skip_if_holds") and steps[i + 1]["literal"][0] == "Open", goal


def test_next_index_skips_implicit_opens_that_hold():
    steps = plan_steps(TWO_MW, SINGLE)                                   # open, insert, open (implicit), insert
    assert [s["primitive"] for s in steps] == ["open_close", "insert", "open_close", "insert"]
    pol = _policy(steps, lambda i: steps[i]["literal"][0] == "Open")
    assert pol._next_index(2) == 3 and pol._next_index(1) == 1 and pol._next_index(4) == 4
    pol = _policy(steps, lambda i: False)                                # not open (closed again): the Open runs
    assert pol._next_index(2) == 2


def test_handover_checks_the_step_that_really_runs_next():
    steps = plan_steps(TWO_MW, SINGLE)

    class Child:                                                         # an insert still running its tilted retreat
        ready = True
        def handover(self):
            return _tail()

    pol = _policy(steps, lambda i: steps[i]["literal"][0] == "Open" or i == 1)
    pol.i, pol.child = 1, Child()
    assert pol._handover() is None and not pol._tail_ok()                # the next insert would ignore it: run it here
    pol = _policy(steps, lambda i: i == 1)                               # the microwave closed again: open_close takes it
    pol.i, pol.child = 1, Child()
    assert pol._handover() is not None and pol._tail_ok()


def test_levelling_and_lead_in_after_an_open_of_the_same_fixture():
    for goal in (OPEN_IN, TWO_DRAWER):
        steps = plan_steps(goal, SINGLE)
        i = 0 if goal is OPEN_IN else 1                                  # explicit Open / first pick_and_place
        pol = _policy(steps, lambda j: steps[j]["literal"][0] == "Open")
        pol.i = i
        assert steps[pol._next_index(i + 1)]["primitive"] == "pick_and_place"
        assert not pol._tail_ok()                                        # levelling runs in the transition (G-04)
        assert pol._lead_ok()                                            # pick_and_place joins the lift-out into its approach


def test_start_runs_a_tail_the_next_step_cannot_take():
    steps = plan_steps(TWO_MW, SINGLE)
    pol = _policy(steps, lambda i: steps[i]["literal"][0] == "Open")
    pol.k = 7
    pol.bounds.append(dict(step=1, primitive="insert", literal=steps[1]["literal"], start=0, finish=7, trans_end=7))
    pol.children.append(None)
    tail = _tail()
    pol._tail_in = tail
    pol._start(2)                                                         # skips the open Open, lands on the insert
    assert pol.child is None and pol._tail_in is None and pol.i == 3
    t = pol.trans
    assert t is not None and t["next"] == 3 and t["lift_from"] == 7 and np.allclose(t["lift"], tail.p) and not t["settle"]
    assert pol.bounds[-1]["skipped"] and pol.bounds[-1]["tail_run"] == tail.T
    p = tail.p[0]; a, pr, done = pol._transition_action(p, np.eye(3), 0.05)
    assert np.allclose(pr, tail.p[0]) and a[6] == -1.0 and not done
    pol.k = 7 + tail.T
    assert pol._transition_action(tail.p[-1], np.eye(3), 0.05)[2]       # done at the tail's end (no levelling wait)
