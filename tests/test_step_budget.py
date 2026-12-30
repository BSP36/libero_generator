"""The settings of the oracle (LG_MAX_STEPS, LG_CAMERA, LG_ENV_SEED, LG_CONTROL_FREQ; libero_cleaner.oracle.episode_oracle) and
everything that follows the step budget, without the simulator: the oracle runs on a fake environment that counts its steps
and, like the real one, refuses a step beyond its horizon; the users of the budget (the open-loop replay, the zero-action
baseline of the collision attribution, the strategy box, docker/run_sim.sh) are exercised with a budget other than the
default, so that a literal 300 in any of them fails a test."""
import os
import subprocess
import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

from libero_cleaner.oracle import episode_oracle as KR  # noqa: E402

class _Env:
    """An environment that counts its steps since the reset, raises beyond `horizon` (robosuite's message) and reports done
    from policy step `done_at` on (None: never)."""

    def __init__(self, horizon=1000, done_at=None):
        self.horizon, self.done_at, self.t, self.closed = horizon, done_at, 0, False
        self.env = self                                  # the wrapper's inner environment carries the horizon
        self.robots = [Namespace(action_dim=7)]
        self.sim = Namespace(model=Namespace(nbody=0), set_state_from_flattened=lambda s: None, forward=lambda: None)

    def reset(self):
        self.t = 0

    def step(self, action):
        if self.t >= self.horizon:
            raise ValueError("executing action in terminated episode")
        self.t += 1
        done = self.done_at is not None and self.t - KR.SETTLE_STEPS >= self.done_at
        return {"robot0_eef_pos": np.zeros(3)}, 0.0, done, {}

    def close(self):
        self.closed = True


@pytest.fixture
def kit(monkeypatch, tmp_path):
    """The oracle on a fake environment: `kit.env` is the environment every EpisodeOracle gets, `kit.made` the (camera,
    control_freq, seed) each was built with. The settings of the process are the defaults whatever the caller's environment
    says."""
    st = Namespace(env=_Env(), made=[])

    def make_env(bddl, camera, control_freq, seed):
        st.made.append((camera, control_freq, seed)); return st.env
    monkeypatch.setattr(KR, "make_env", make_env); monkeypatch.setattr(KR, "install_support_rule", lambda: None)
    d = tmp_path / "bddl"; d.mkdir(); (d / "task.bddl").write_text("(define (problem p) (:language do it) (:obj_of_interest a b) (:init))")
    st.suite = str(d)
    for name in ("MAX_STEPS", "CAMERA", "ENV_SEED", "CONTROL_FREQ"):
        monkeypatch.setattr(KR, name, getattr(KR, "DEFAULT_" + name))
    return st


A5 = np.zeros((5, 7), np.float32)


# ---------------------------------------------------------------- the oracle
def test_default_budget(kit):
    o = KR.EpisodeOracle(kit.suite, "task")
    assert KR.DEFAULT_MAX_STEPS == 300 and o.max_steps == 300 and o.language == "do it" and o.obj_of_interest == {"a", "b"}
    r = o.run(A5, np.zeros(3))
    assert r["total_steps"] == 300 and not r["done"] and kit.env.t == 300 + KR.SETTLE_STEPS      # zero padding up to the budget
    assert o.run_policy(KR.ReplayPolicy(A5), np.zeros(3))["total_steps"] == 300


def test_budget_of_the_process_and_of_the_argument(kit, monkeypatch):
    monkeypatch.setattr(KR, "MAX_STEPS", 123)
    o = KR.EpisodeOracle(kit.suite, "task")
    assert o.max_steps == 123 and o.run(A5, np.zeros(3))["total_steps"] == 123
    o = KR.EpisodeOracle(kit.suite, "task", max_steps=17)                                           # the argument wins over the process's
    assert o.max_steps == 17 and o.run(A5, np.zeros(3))["total_steps"] == 17


def test_camera_seed_and_control_rate_of_the_process_and_of_the_arguments(kit, monkeypatch):
    assert (KR.DEFAULT_CAMERA, KR.DEFAULT_ENV_SEED, KR.DEFAULT_CONTROL_FREQ) == (256, 42, 20)
    KR.EpisodeOracle(kit.suite, "task")
    assert kit.made[-1] == (256, 20, 42)
    monkeypatch.setattr(KR, "CAMERA", 128); monkeypatch.setattr(KR, "ENV_SEED", 7); monkeypatch.setattr(KR, "CONTROL_FREQ", 10)
    KR.EpisodeOracle(kit.suite, "task")
    assert kit.made[-1] == (128, 10, 7)
    o = KR.EpisodeOracle(kit.suite, "task", camera=512, seed=3, control_freq=20)
    assert kit.made[-1] == (512, 20, 3) and (o.camera, o.seed, o.control_freq) == (512, 3, 20)
    for kw, name in ((dict(camera=8), "LG_CAMERA"), (dict(camera="big"), "LG_CAMERA"), (dict(seed=-1), "LG_ENV_SEED"),
                     (dict(control_freq=0), "LG_CONTROL_FREQ"), (dict(control_freq=True), "LG_CONTROL_FREQ")):
        with pytest.raises(ValueError, match=rf"^{name}=.* is not valid: it must be an integer from "):
            KR.EpisodeOracle(kit.suite, "task", **kw)
    assert len(kit.made) == 3                                                                   # nothing was built with a bad value


def test_the_policy_gets_the_instruction_and_a_seed_per_episode(kit):
    seen = []

    class P(KR.ReplayPolicy):
        def reset(self, instruction="", seed=None):
            seen.append((instruction, seed)); super().reset()
    o = KR.EpisodeOracle(kit.suite, "task", max_steps=3, seed=100)
    o.run_policy(P(A5), np.zeros(3)); o.run_policy(P(A5), np.zeros(3)); o.run_policy(P(A5), np.zeros(3), episode_id=9)
    assert seen == [("do it", 100), ("do it", 101), ("do it", 109)]


def test_collision_is_the_l1_displacement_of_a_watched_object_from_its_settled_position(kit):
    pos = iter([np.zeros(3)] * KR.SETTLE_STEPS + [np.array([0.0004, 0.0003, 0.0003]), np.array([0.0004, 0.0004, 0.0003])])

    def step(action):
        return {"robot0_eef_pos": np.ones(3), "a_pos": np.ones(3) * 9, "plate_1_pos": next(pos), "plate_1_to_robot0_eef_pos": np.ones(3)}, 0.0, False, {}
    kit.env.step = step
    o = KR.EpisodeOracle(kit.suite, "task", max_steps=2)
    r = o.run(A5, np.zeros(3))
    assert r["collided"] and not r["success"] and r["offender"] == "plate_1" and r["object_max_disp"] == {"plate_1": pytest.approx(0.0011)}
    assert KR.COLLISION_M == 0.001                                  # 1.0 mm does not collide, the object of interest `a` is not watched


def test_a_goal_reached_after_the_budget_fails_and_one_at_the_budget_succeeds(kit):
    kit.env.done_at = 301
    r = KR.EpisodeOracle(kit.suite, "task").run(np.zeros((400, 7), np.float32), np.zeros(3))
    assert not r["success"] and not r["done"] and r["total_steps"] == 300
    assert KR.EpisodeOracle(kit.suite, "task", max_steps=600).run(np.zeros((400, 7), np.float32), np.zeros(3))["success"]
    kit.env.done_at = 300
    r = KR.EpisodeOracle(kit.suite, "task").run(np.zeros((400, 7), np.float32), np.zeros(3))
    assert r["success"] and r["total_steps"] == 300 and r["first_done"] == 300


def test_running_past_the_first_done_is_not_bound_by_the_budget(kit):
    o = KR.EpisodeOracle(kit.suite, "task", max_steps=17)
    assert o.run(np.zeros((40, 7), np.float32), np.zeros(3), stop_at_done=False)["total_steps"] == 40


@pytest.mark.parametrize("bad", [0, -1, 991, 10 ** 6, True, 3.5, "abc", "", None.__class__])
def test_an_invalid_max_steps_argument_is_refused_by_name(kit, bad):
    with pytest.raises(ValueError, match=r"EpisodeOracle\(max_steps\)=.* is not a valid episode step budget.*from 1 to 990"):
        KR.EpisodeOracle(kit.suite, "task", max_steps=bad)
    assert kit.made == []                                                                       # nothing was built with it


def test_the_limit_is_the_environments_horizon_minus_the_settle_steps(kit):
    assert (KR.ENV_HORIZON, KR.SETTLE_STEPS, KR.MAX_STEPS_LIMIT) == (1000, 10, 990)
    o = KR.EpisodeOracle(kit.suite, "task", max_steps=KR.MAX_STEPS_LIMIT)
    assert o.run(A5, np.zeros(3))["total_steps"] == 990 and kit.env.t == kit.env.horizon         # the last step the environment takes
    o.max_steps = 991                                                                           # one more is what the limit prevents
    with pytest.raises(ValueError, match="terminated episode"):
        o.run(A5, np.zeros(3))


def test_budget_is_compared_with_the_horizon_of_the_built_environment(kit):
    kit.env = _Env(horizon=500)
    assert KR.EpisodeOracle(kit.suite, "task", max_steps=490).max_steps == 490
    with pytest.raises(ValueError, match=r"step budget 491 \(LG_MAX_STEPS\) plus the 10 settle steps exceeds the horizon 500.*at most 490"):
        KR.EpisodeOracle(kit.suite, "task", max_steps=491)
    assert kit.env.closed                                                                       # the refused oracle's environment


# ---------------------------------------------------------------- reading the variable
@pytest.mark.parametrize("text, n", [("300", 300), ("1", 1), ("990", 990), (" 60 ", 60), ("0450", 450)])
def test_valid_values(text, n):
    assert KR.step_budget(text) == n and KR.step_budget(n) == n and KR.step_budget(np.int64(n)) == n


@pytest.mark.parametrize("bad", ["", " ", "abc", "0", "991", "-5", "+5", "3.0", "1e2", "300 steps", None, 0, 991, True, 300.0])
def test_invalid_values_name_the_variable_and_the_range(bad):
    with pytest.raises(ValueError) as e:
        KR.step_budget(bad)
    msg = str(e.value)
    assert msg.startswith(f"LG_MAX_STEPS={bad!r} is not a valid episode step budget") and "an integer from 1 to 990" in msg
    assert "leave LG_MAX_STEPS unset for the default 300" in msg
    with pytest.raises(ValueError, match=r"^max_steps of X="):
        KR.step_budget(bad, "max_steps of X")


def _import_with(value):
    """A fresh interpreter that imports the budget's users with LG_MAX_STEPS = value (None: unset)."""
    env = {k: v for k, v in os.environ.items() if k != "LG_MAX_STEPS"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO / "vendor"), env.get("PYTHONPATH", "")])
    if value is not None:
        env["LG_MAX_STEPS"] = value
    code = ("from libero_cleaner.oracle import episode_oracle as K; from libero_generator.runtime import strategy, collision; "
            "print(K.MAX_STEPS, strategy.MAX_STEPS, collision.BASELINE_STEPS)")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)


def test_the_variable_sets_the_budget_of_every_user():
    p = _import_with(None)
    assert p.returncode == 0 and p.stdout.split() == ["300", "300", "300"], p.stderr
    p = _import_with("450")
    assert p.returncode == 0 and p.stdout.split() == ["450", "450", "450"], p.stderr


@pytest.mark.parametrize("bad", ["", "abc", "0", "991", "60.5"])
def test_a_bad_variable_stops_the_import_with_its_name(bad):
    p = _import_with(bad)
    assert p.returncode != 0 and p.stdout == ""
    last = p.stderr.strip().split("\n")[-1]
    assert last.startswith(f"ValueError: LG_MAX_STEPS={bad!r} is not a valid episode step budget") and "from 1 to 990" in last


# ---------------------------------------------------------------- the users
def test_strategy_box_follows_the_budget(monkeypatch):
    from libero_generator.runtime import strategy
    r = lambda n: dict(five=dict(n_steps=n), five_ratio=dict(n_steps=0.9, avg_cartesian_jerk=0.8, sparc=1.0))
    monkeypatch.setattr(strategy, "MAX_STEPS", 450)
    assert strategy.box_violations(r(450)) == set() and strategy.box_violations(r(451)) == {"steps>450"}
    monkeypatch.setattr(strategy, "MAX_STEPS", 120)
    assert strategy.box_violations(r(120)) == set() and strategy.box_violations(r(121)) == {"steps>120"}


def test_collision_baseline_runs_the_budget(monkeypatch):
    from libero_generator.runtime import collision
    monkeypatch.setattr(collision, "BASELINE_STEPS", 123)
    obs = [{"bowl_1_pos": np.array([0.0, 0.0, 0.002 * t])} for t in range(4)]                     # moved 6 mm: the verdict tripped
    seen = []

    class Oracle:
        obj_of_interest = []
        env = Namespace(sim=None)

        def run(self, actions, init_state, fixture_poses=None):
            seen.append(np.asarray(actions)); return dict(obs=obs)

        def run_policy(self, policy, init_state, fixture_poses=None):
            return {}
    out = collision.attribute(Oracle(), dict(collided=True, obs=obs), np.zeros((3, 7)), np.zeros(3), None)
    assert len(seen) == 1 and seen[0].shape == (123, 7) and (seen[0][:, 6] == -1.0).all() and not seen[0][:, :6].any()
    assert out["oracle_collided"] and out["objects"]["bowl_1"]["cause"] == "scene"                   # it moves the same with the arm still


def test_replay_cuts_the_sequence_at_the_budget(monkeypatch):
    from libero_generator.replay import replayer as RK

    class Stop(Exception):
        pass
    seen = []

    class Recorder:
        def __init__(self, env, actions, ooi, n, record):
            seen.append(n)

    class Oracle:
        env = None; obj_of_interest = []

        def run_policy(self, *a, **k):
            raise Stop
    monkeypatch.setattr(RK, "_Recorder", Recorder)
    rp = object.__new__(RK.Replayer); rp.oracle = lambda bddl: Oracle()
    acts = np.zeros((400, 7))
    for budget, kw, want in ((350, {}, 350), (300, {}, 300), (120, {}, 120), (350, dict(max_steps=20), 20), (120, dict(through_done=True), 400)):
        monkeypatch.setattr(KR, "MAX_STEPS", budget)
        with pytest.raises(Stop):
            rp.replay("x.bddl", np.zeros(3), None, acts, **kw)
        assert seen[-1] == want, (budget, kw)


# ---------------------------------------------------------------- docker/run_sim.sh
def _run_sim(tmp_path, value):
    b = tmp_path / "bin"; b.mkdir(exist_ok=True)
    (b / "docker").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n'); (b / "docker").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LG_", "SIM_"))}
    env.update(PATH=f"{b}:{os.environ['PATH']}", LG_WORKSPACE=str(tmp_path / "ws"))
    if value is not None:
        env["LG_MAX_STEPS"] = value
    p = subprocess.run([str(REPO / "docker" / "run_sim.sh"), "python", "x.py"], env=env, capture_output=True, text=True)
    return p, p.stdout.split("\n")[:-1]


def test_run_sim_passes_the_variable_into_the_container(tmp_path):
    for value in (None, "450", "1", str(KR.MAX_STEPS_LIMIT)):
        p, a = _run_sim(tmp_path, value)
        assert p.returncode == 0 and a[0] == "run", p.stderr
        assert any(x == "-e" and y == "LG_MAX_STEPS" for x, y in zip(a, a[1:]))                   # by name: the host's value, when set


@pytest.mark.parametrize("bad", ["", "abc", "0", str(KR.MAX_STEPS_LIMIT + 1), "-5", "60.5", "12345"])
def test_run_sim_refuses_a_bad_value_before_the_container_starts(tmp_path, bad):
    p, a = _run_sim(tmp_path, bad)
    assert p.returncode == 2 and a == []                                                          # docker was not called
    assert f"LG_MAX_STEPS='{bad}' is not a valid episode step budget" in p.stderr and f"from 1 to {KR.MAX_STEPS_LIMIT}" in p.stderr
