"""Primitive skills and the chain that runs them.

A primitive skill is one motion with its own planning, phase logic, gripper command, parameters and metadata (META).
A primitive task is an ordered list of skills. SkillChain is a policy (`reset`, `get_action`) that runs them one after
another: in every control step the active skill is updated; when it reports done, the next skill starts and is updated in
the same step.

The skills share state through the chain (`ctx`): env, prm, ctrl, var, obs; scene, tkey; gaps; the gripper events
(closed_at, touched_at, touch_run, released_at, grasped_at); hand_ref, the reference pose where the last motion skill
ended.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..common import scene as S
from ..policy_base import PrimitivePolicy


@dataclass
class TrackingParams:
    """Tracking gains (common.control.Gains), shared by every chain."""
    g_rot: tuple = (0.0322, 0.0149, 0.0239)
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.30
    kr: float = 0.15
    rot_kr: float = -1.0          # > 0: rotation feedback gain of the tracker instead of kr (LIBERO-90 only: suite option 0.8,
                                  # runtime/suite_options.py)
    rot_kr_w_lo: float = 0.0      # > 0 (with rot_kr): rot_kr only while the planned turn rate over the last rot_kr_hold steps stays
    rot_kr_w_hi: float = 0.028    # at most this (rad/step), kr from rot_kr_w_hi, linear between, followed at rot_kr_rate per step
    rot_kr_hold: int = 15         # (policy_base._schedule_kr; LIBERO-90: w_lo 0.014 = 0.8 deg/step, hold 1000 = the rest of the step;
    rot_kr_rate: float = 0.2      # fast planned turns get jerkier with a stiff gain)


@dataclass
class PlanningSceneParams:
    # planning scene: "auto" = fine (split geom boxes, hand mesh) in tabletop scenes, coarse on the floor | "on" | "off"
    fine_scene: str = "auto"


def planning_scene(sim, scene, keep, mode: str):
    """Scene for the clearance tests. Tabletop scenes (a table body, libero_10 / goal / spatial): the table is the
    support, every other multi-geom body is split into oriented geom boxes and the hand is modelled from its mesh.
    Floor scenes (libero_object) are planned with the coarse model. The fingers come from their meshes too: the
    true tip is 3 mm above the finger box, which lets the pads reach 3 mm lower on 17 mm boxes."""
    tab = S.tables_as_support(scene)
    if mode == "off" or (mode == "auto" and tab.support_z == scene.support_z):
        return tab
    return S.tables_as_support(S.refine_fingers(S.refine_hand(S.split_large(scene, keep=keep, max_extent=0.0), sim), sim))


class Skill:
    """One primitive skill. Subclasses set `name` and META and implement start / update / reference / gripper.
    META keys: does, starts, ends, applies, variation, used_by."""
    name = "skill"
    META: dict = {}

    def __init__(self, ctx):
        self.ctx = ctx
        self.phase = self.name
        self.k0 = None                      # step at which the skill started

    def start(self, k, p, R, gap):
        """Plan from the current state (called once, in the step the previous skill finished)."""

    def update(self, k, p, R, gap) -> bool:
        """Advance the skill's own phases; True when it is finished (the next skill starts in the same step)."""
        raise NotImplementedError

    def reference(self, k):
        """(p_ref[k], p_ref[k+1], R_ref[k], R_ref[k+1])."""
        raise NotImplementedError

    def gripper(self, k, p, gap) -> float:
        c = self.ctx
        return 1.0 if (c.closed_at is not None and c.released_at is None) else -1.0

    def summary(self) -> dict:
        return {}


class SkillChain(PrimitivePolicy):
    """Runs a list of skills (built by `build`) as one policy. An entry may also be a factory
    `f(k, p, R, gap) -> Skill | None`, resolved when the chain reaches it (a skill chosen from what the previous ones
    found, e.g. the place skill from the place plan); None skips the entry in the same step."""

    def build(self) -> list:
        raise NotImplementedError

    def _resolve(self, i, k, p, R, gap):
        """Skill at chain position i (resolving a factory), started at step k; None when the factory skipped it."""
        e = self.skills[i]
        if not isinstance(e, Skill):
            e = e(k, p, R, gap)
            if e is None:
                return None
            self.skills[i] = e
        e.k0 = k
        e.start(k, p, R, gap)
        return e

    def _reset(self):
        self.gaps = []; self.closed_at = None; self.touched_at = None; self.touch_run = 0; self.released_at = None; self.touch_pred = None
        self.grasped_at = None; self.hand_ref = None; self.scene = None
        self.skills = []; self.i = 0; self.finished = False

    def setup(self, obs):
        self.obs = obs
        self.skills = self.build()
        p, R = self._site()
        _, gap = S.pad_state(*S._raw(self.env.sim))
        self._resolve(0, 0, p, R, gap)

    def update(self, k, p, R, gap):
        self.gaps.append(gap)
        if self.finished:
            return
        while True:
            sk = self.skills[self.i]
            done = sk.update(k, p, R, gap)
            self.phase = sk.phase
            if not done:
                return
            while True:                                  # next entry (factories may skip themselves)
                if self.i + 1 >= len(self.skills):
                    self.finished = True; self.phase = "done"; return
                self.i += 1
                if self._resolve(self.i, k, p, R, gap) is not None:
                    break
                self.skills.pop(self.i); self.i -= 1

    def _skill_at(self, k):
        for sk in reversed(self.skills[: self.i + 1]):
            if isinstance(sk, Skill) and sk.k0 is not None and sk.k0 <= k:
                return sk
        return self.skills[0]

    def reference(self, k):
        return self._skill_at(k).reference(k)

    def gripper(self, k, p, gap) -> float:
        g = self.skills[self.i].gripper(k, p, gap)
        return -g if getattr(self, "caddy_internal", False) else g    # caddy: internal grasp (skills/caddy.internal_top)

    def track_touch(self, k):
        """Both pads touching the object: run length and first step (once the close command is out)."""
        if self.closed_at is None:
            return
        pads = {n for n, b, _ in S.contacts_with(self.env.sim, getattr(self, "touch_keys", None) or {self.tkey}) if "pad" in n or "finger" in n}
        both = len(pads) >= 2
        rate = float(getattr(getattr(self, "ctrl", None), "touch_gap_rate", 0.0) or 0.0)
        if both and rate > 0.0 and getattr(self, "touch_gap_gate", False) and len(self.gaps) >= 2 and self.gaps[-2] - self.gaps[-1] > rate:
            both = False                       # optional gate: the pads still close fast, so they have not caught the object yet
        self.touch_run = self.touch_run + 1 if both else 0
        if self.touch_run == 1 and self.touched_at is None:
            self.touched_at = k

    def skill(self, name):
        return next((s for s in self.skills if isinstance(s, Skill) and s.name == name), None)
