"""Collision attribution: who moved an object that tripped the oracle's collision rule.

The oracle's verdict stays the recorded one. A run that trips it is attributed object by object:

  baseline   the same initial state run in the episode loop with zero motion
  R1 touch   the object makes a new contact with a robot body or an object of interest  -> robot
  R2 excess  its displacement exceeds the baseline's at the same step by more than EXCESS_MM  -> robot
  otherwise  -> scene

An episode's cause is "none", "scene" or "robot"; a run whose goal is reached and whose cause is not "robot" is
`accepted`. The attribution only reads the simulator.
"""
from __future__ import annotations

import numpy as np

RULES_VERSION = 1
LIMIT_MM = 1.0                  # the oracle's collision threshold (L1)
EXCESS_MM = 0.5                 # R2: displacement beyond the zero-action baseline that counts as caused by the run
from libero_cleaner.oracle.episode_oracle import MAX_STEPS as BASELINE_STEPS    # the episode step budget (LG_MAX_STEPS, default 300)
ROBOT_PREFIXES = ("robot0_", "gripper0_")


def _tracked(obs0: dict, interest) -> list:
    """The objects the oracle watches for the collision rule (same key filter as its episode loop)."""
    return [k[:-4] for k in obs0 if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos")
            and k[:-4] not in interest]


def _disp(obs: list, names: list) -> np.ndarray:
    """(steps, objects) L1 displacement in mm from the settled observation obs[0]."""
    P = np.array([[np.asarray(o[k + "_pos"], float) for k in names] for o in obs])
    return 1000 * np.abs(P - P[0]).sum(-1)


class ContactLog:
    """Policy replaying `actions` and recording, before every step, which bodies touch each tracked object."""

    def __init__(self, env, actions, names, interest):
        from ..common import scene as S
        self.env, self.a, self.names, self.interest, self._raw = env, np.asarray(actions, float), names, tuple(interest), S._raw
        self.reset()

    def reset(self, instruction="", seed=None):
        self.t = 0; self.touch = {k: {} for k in self.names}; self.resting = set()

    def _owner(self, body: str):
        for k in self.names:
            if body.startswith(k + "_") or body == k:
                return k
        return None

    def _robot_or_interest(self, body: str) -> bool:
        return body.startswith(ROBOT_PREFIXES) or any(body.startswith(i + "_") or body == i for i in self.interest)

    def get_action(self, obs):
        import mujoco
        m, d = self._raw(self.env.sim)
        for c in d.contact[: d.ncon]:
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or ""
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or ""
            for a_, b_ in ((b1, b2), (b2, b1)):
                k = self._owner(a_)
                if k is not None and self._robot_or_interest(b_):
                    if self.t == 0:
                        self.resting.add((k, b_))                       # contact of the settled state (not a touch)
                    elif (k, b_) not in self.resting:
                        self.touch[k].setdefault(b_, self.t)             # first step of a new contact per toucher
        a = self.a[self.t] if self.t < len(self.a) else np.zeros(7)
        self.t += 1
        return a.copy()


def classify(d: np.ndarray, base: np.ndarray, touched: dict) -> dict | None:
    """Rules R1 / R2 for one object: d, base = its L1 displacement [mm] per step in the run and in the zero-action baseline;
    touched = {toucher body: first step} of new contacts. None when the object stays within the oracle's limit."""
    mx = float(d.max())
    if mx <= LIMIT_MM:
        return None
    n = min(len(d), len(base))
    excess = float((d[:n] - base[:n]).max())
    cause = "robot" if (touched or excess > EXCESS_MM) else "scene"
    return dict(max_mm=round(mx, 3), first_over_mm_step=int(np.argmax(d > LIMIT_MM)), baseline_max_mm=round(float(base.max()), 3),
                excess_mm=round(excess, 3), touched_by=dict(touched), cause=cause,
                rule=("R1 touch" if touched else "R2 excess" if excess > EXCESS_MM else "baseline"))


def attribute(oracle, rep: dict, actions: np.ndarray, init_state, fixture_poses) -> dict:
    """Attribution record of a replayed run `rep` (EpisodeOracle.run with record_obs). Runs the baseline and the contact replay
    only when the oracle's verdict tripped."""
    interest = set(oracle.obj_of_interest)
    obs = rep.get("obs")
    if not rep["collided"] or not obs:
        return dict(rules=RULES_VERSION, oracle_collided=bool(rep["collided"]), cause="none", objects={})
    names = _tracked(obs[0], interest)
    D = _disp(obs, names)
    A0 = np.zeros((BASELINE_STEPS, 7), np.float32); A0[:, 6] = -1.0
    base = oracle.run(A0, init_state, fixture_poses=fixture_poses)
    B = _disp(base["obs"], names)
    cl = ContactLog(oracle.env, actions, names, interest)
    oracle.run_policy(cl, init_state, fixture_poses=fixture_poses)
    objs = {}
    for j, k in enumerate(names):
        c = classify(D[:, j], B[:, j], {b: int(s) for b, s in cl.touch[k].items() if s < len(D)})
        if c is not None:
            objs[k] = c
    cause = "robot" if any(v["cause"] == "robot" for v in objs.values()) else "scene"
    return dict(rules=RULES_VERSION, oracle_collided=True, cause=cause, excess_mm_limit=EXCESS_MM, objects=objs)
