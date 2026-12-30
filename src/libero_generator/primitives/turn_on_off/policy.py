"""turn_on_off: grasp the knob's ridge and turn it about its hinge until LIBERO's Turnon / Turnoff
holds (libero_goal "turn on the stove", the Turnon literals of libero_10 L-03 / L-09).

A chain of skills (skills/, docs/skills.md): approach_pick with the grasp target KnobGrasp (the knob's ridge, the
approach leaned back toward the base near it; close command led by the predicted pad travel time, aligned across the
ridge) -> grip_settle (connector: both pads touch the ridge, then `grip_hold` steps) -> turn_knob (the grip site and
the hand rotate together about the hinge by turn_scale x (the remaining angle to the threshold + turn_margin), S-curve;
extended once by turn_extra if short, then release_wait steps). Phase labels: approach, hold, turn, wait, done.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import scene as S
from ...common.approach import plan_summary
from ...common.params import PlanParams
from ...common.variation import Variation
from ...skills.approach_pick import ApproachPick
from ...skills.base import SkillChain
from ...skills.grasp_targets import KnobGrasp
from ...skills.grip_settle import GripSettle
from ...skills.turn_knob import TurnKnob
from .params import CtrlParams


class TurnOnOffPolicy(SkillChain):
    name = "turn_on_off"
    CHAIN = "approach_pick[knob] -> grip_settle -> turn_knob"

    def __init__(self, env, target: str, on: bool = True, prm: PlanParams = PlanParams(), ctrl: CtrlParams = CtrlParams(),
                 variation: Variation = Variation(), render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand")):
        self.target, self.on = target, on
        self.var = variation.draw()
        prm = replace(prm, axis_speed=ctrl.axis_speed, level=ctrl.level, terminal_unclear=ctrl.terminal_unclear)       # this primitive's planning choices
        super().__init__(env, prm, ctrl, render, cameras)

    def _reset(self):
        super()._reset()
        self.knob = None; self.q_log = []; self.lean = 0.0

    def build(self) -> list:
        return [ApproachPick(self, KnobGrasp(self.target)), GripSettle(self, "touch", min_gaps=False), TurnKnob(self, self.on)]

    def update(self, k, p, R, gap):
        self.q_log.append(self._q())
        super().update(k, p, R, gap)

    def _q(self) -> float:
        import mujoco
        m, d = S._raw(self.env.sim)
        return float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self.knob.joint)]])

    lift_at_release = True      # a sequence may start the lift-out with the release command (composer lead_in_at_release): the pads
                                # pinch a ridge that turns only about the vertical hinge

    @property
    def retreat_after(self) -> float:
        """A sequence's next step starts after a straight lift of this much (composer / skills/lead_in.py) when `lift_out` is on:
        the open fingers still straddle the ridge after the release, and a next approach that moves sideways before its rise
        has cleared the ridge turns the knob back (LIBERO-90 N-46). Off by
        default (the four-suite L-03 sequence departs with the knob turning further on)."""
        if not self.ctrl.lift_out or not self.skills:
            return 0.0
        g = self.plan.grasp
        out = max(0.0, float(g.top) + self.prm.margin_z - (float(g.z) + self.scene.tip_dz))
        if getattr(self, "_rise_z", None) is not None:                  # turn_rise: the part already risen (lift >= 5 mm)
            out = max(min(out, 0.005), out - float(self._rise_z))
        return out

    @property
    def rise_v(self) -> float:
        """Upward reference speed of the running turn_rise (m/step; 0 when none): the composer hands it over."""
        return float(getattr(self, "_rise_v", 0.0) or 0.0)

    @property
    def rise_p(self):
        """Reference position of the running turn_rise at the next step (None when none, or turn_rise_ref off): the next step's lift
        starts there, not at the lagging measured hand."""
        return getattr(self, "_rise_p", None) if getattr(self.ctrl, "turn_rise_ref", False) else None

    # ---- the skills' records under the primitive's names (result.json, log.npz) ----------------------
    @property
    def plan(self):
        return self.skills[0].plan

    @property
    def turn(self):
        s = self.skill("turn_knob")
        return s.turn if s is not None else None

    def summary(self) -> dict:
        kn = self.knob; tk = self.skill("turn_knob"); turn = self.turn
        return dict(plan=plan_summary(self.plan), lean_deg=self.lean, knob=dict(joint=kn.joint, body=kn.body, axis=kn.axis.tolist(), anchor=kn.anchor.tolist(), q0=kn.q,
                                                            on_min=kn.on_min, off_max=kn.off_max),
                    turn=(dict(T=turn["T"], dq=turn["dq"], q0=turn["q0"]) if turn is not None else None), extended=(tk.extended if tk is not None else False))

    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict:
        plan = self.plan; ql = np.array(self.q_log); a = self.skills[0]; tk = self.skill("turn_knob")
        return dict(**self.summary(), q_final=(float(ql[min(n_int, len(ql)) - 1]) if len(ql) else None), q_max=(float(ql.max()) if len(ql) else None),
                    steps=dict(close=self.closed_at, arrive=a.arrived_at, touched=self.touched_at, grasped=self.grasped_at,
                               turn=(tk.turn_from if tk is not None else None), turn_end=(tk.turn_end if tk is not None else None),
                               done=done_step, interest=n_int, trigger=a.trigger),
                    grasp_ok=self.grasped_at is not None,
                    skills=[dict(name=s.name, start=s.k0) for s in self.skills if hasattr(s, "k0")],
                    track_err_mm=dict(max=float(1000 * np.abs(L["p"][: plan.T + 1] - L["p_ref"][: plan.T + 1]).max()),
                                      arrive=float(1000 * np.linalg.norm(L["p"][min(plan.T, len(L["p"]) - 1)] - plan.p[-1]))))

    def log_arrays(self) -> dict:
        plan, sc = self.plan, self.scene; tk = self.skill("turn_knob"); turn = self.turn
        pr = plan.profile
        return dict(plan_p=plan.p, plan_R=plan.R, prof_s=pr["s"], prof_xy=pr["xy"], prof_req=pr["req"], prof_ground=pr["ground"],
                    prof_binding=np.asarray(pr["binding"]), prof_t=pr["t"], stages=np.array(plan.stages, float), finger_axis=plan.grasp.finger_axis,
                    gripper_parts=np.array([[q.z_lo, q.z_hi, q.radius, q.finger, q.eu, q.ew] for q in sc.gripper]),
                    bodies=np.array(list(sc.bodies)), body_lo=np.array([B.lo for B in sc.bodies.values()]), body_hi=np.array([B.hi for B in sc.bodies.values()]),
                    support_z=sc.support_z, tip_dz=sc.tip_dz, knob_q=np.array(self.q_log),
                    tr_p=(turn["p"] if turn is not None else np.zeros((0, 3))), tr_from=(tk.turn_from if turn is not None else -1))
