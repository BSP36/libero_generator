"""pick_and_drop: pick an object resting on a support and drop it into a container (libero_object:
"pick up the X and place it in the basket").

A chain of three skills (skills/): approach_pick with the grasp target TopGrasp (approach; the close command leads the arrival by the
predicted pad travel time) -> grip_settle (connector: until both pads touch, then `grip_hold` steps) -> lift_arc_drop
(carry from a fresh snapshot, open command led by the predicted release lag, done when the goal holds or after
`release_wait` steps). Without a destination: approach_pick -> grip_settle (settle) -> verify_lift.
Phase labels in the logs: approach, hold, transport, release, lift, done.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common.params import PlanParams
from ...common.variation import Variation
from ...skills.approach_pick import ApproachPick
from ...skills.base import SkillChain
from ...skills.grasp_targets import TopGrasp
from ...skills.grip_settle import GripSettle
from ...skills.lift_arc_drop import LiftArcDrop, lowered_kind
from ...skills.verify_lift import VerifyLift
from .params import CtrlParams


class PickAndDropPolicy(SkillChain):
    name = "pick_and_drop"
    CHAIN = "approach_pick[top] -> grip_settle -> lift_arc_drop"

    lead_in_ok = "release_lift"             # takes a lift-out joined into its approach (skills/lead_in.py; release_lift)

    @property
    def retreat_after(self) -> float:
        """release_lift: the next sequence step starts with this lift-out joined into its approach (0: off)."""
        return float(getattr(self.ctrl, "release_lift", 0.0) or 0.0)

    @property
    def rise_v(self) -> float:
        """Upward reference speed of the running release rise (m/step; 0 when none): the composer hands it over."""
        return float(getattr(self, "_rise_v", 0.0) or 0.0)

    def __init__(self, env, target: str, dest: str | None = None, prm: PlanParams = PlanParams(), ctrl: CtrlParams = CtrlParams(),
                 variation: Variation = Variation(), render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand"),
                 pack: bool = False):
        self.target, self.dest = target, dest
        self.pack = pack                    # more objects will follow into the same container: drop into a corner
        self.var = variation.draw()
        super().__init__(env, prm, ctrl, render, cameras)

    def _reset(self):
        super()._reset()
        if hasattr(self, "_prm0"):                                     # undo the roomy-drop acceleration of a previous scene
            self.prm = self._prm0
        self.roomy = False

    def build(self) -> list:
        kind = lowered_kind(self.env, self.target, self.dest, self.ctrl) if self.dest is not None and self.ctrl.lower_a_max is not None else None
        if kind is not None:
            a = self.ctrl.lower_a_max_shallow if kind == "shallow" and self.ctrl.lower_a_max_shallow is not None else self.ctrl.lower_a_max
            self.prm = replace(self.prm, a_max=float(a))                     # LIBERO-90 caddy right / front compartments: gentler
            self.lower_a_max_used = float(a)                                 # ramps for the whole episode (LiftArcDropParams.lower_a_max)
        chain = [ApproachPick(self, TopGrasp(self.target, self.dest)), GripSettle(self, "touch" if self.dest is not None else "settle")]
        if self.dest is not None:
            chain.append(LiftArcDrop(self, self.dest, self.pack))
        elif self.ctrl.lift > 0:
            chain.append(VerifyLift(self))
        return chain

    # ---- the skills' records under the primitive's names (result.json, log.npz) ----------------------
    @property
    def plan(self):
        return self.skills[0].plan

    @property
    def transport(self):
        s = self.skill("lift_arc_drop")
        return s.transport if s is not None else None

    @property
    def tr_from(self):
        s = self.skill("lift_arc_drop")
        return s.k0 if s is not None else None

    def summary(self) -> dict:
        a = self.skills[0]; d = self.skill("lift_arc_drop")
        tr = d.summary() if (d is not None and d.transport is not None) else dict(transport=None, drop_goal=None, align_deg=None)
        return dict(plan=a.summary()["plan"], transport=tr["transport"], drop_goal=tr["drop_goal"], margin_level=a.planner.margin_level,
                    pack=self.pack, align_deg=tr["align_deg"], roomy=bool(getattr(self, "roomy", False)), **({"lean": a.planner.lean_info} if a.planner.lean_info else {}),
                    **({"dest_split": a.planner.split_info} if getattr(a.planner, "split_info", None) else {}),
                    **({"strip_fit": a.planner.strip_info} if getattr(a.planner, "strip_info", None) else {}))

    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict:
        """Primitive-specific entries of result.json: phase steps, grasp / lift checks, grip slip, release lag."""
        plan, c = self.plan, self.ctrl
        k_g = self.grasped_at
        lift_ok = None
        if c.lift > 0 and k_g is not None:
            tz = L["target_pos"][:, 2]
            lift_ok = bool(tz[min(n_int - 1, len(tz) - 1)] - tz[k_g] > 0.8 * c.lift)
        slip_mm = drop_lag = None
        if self.tr_from is not None:                    # grip quality during the carry: how far the object lags the hand vertically
            k0 = self.tr_from; k1 = self.released_at if self.released_at is not None else len(L["p"])
            dz_site = L["p"][k0:k1, 2] - L["p"][k0, 2]; dz_obj = L["target_pos"][k0:k1, 2] - L["target_pos"][k0, 2]
            slip_mm = float(1000 * np.max(dz_site - dz_obj)) if k1 > k0 else 0.0
            if self.released_at is not None:
                zr = L["target_pos"][self.released_at, 2]
                drop_lag = next((k - self.released_at for k in range(self.released_at, len(L["p"])) if L["target_pos"][k, 2] < zr - 0.001), None)
        d = self.skill("lift_arc_drop")
        return dict(**self.summary(), slip_mm=slip_mm, drop_lag=drop_lag, release_pred=(d.release_pred if d is not None else None),
                    transport_arrival=(self.tr_from + self.transport.T if self.transport is not None else None),
                    steps=dict(close=self.closed_at, arrive=self.skills[0].arrived_at, touched=self.touched_at, grasped=k_g, transport=self.tr_from,
                               released=self.released_at, done=done_step, interest=n_int, trigger=self.skills[0].trigger),
                    grasp_ok=k_g is not None, lift_ok=lift_ok,
                    skills=[dict(name=s.name, start=s.k0) for s in self.skills],
                    track_err_mm=dict(max=float(1000 * np.abs(L["p"][: plan.T + 1] - L["p_ref"][: plan.T + 1]).max()),
                                      arrive=float(1000 * np.linalg.norm(L["p"][min(plan.T, len(L["p"]) - 1)] - plan.p[-1]))))

    def log_arrays(self) -> dict:
        """Primitive-specific arrays of log.npz (plans, profiles, scene boxes) for the figures."""
        plan, tr, sc = self.plan, self.transport, self.scene
        pr = plan.profile
        return dict(plan_p=plan.p, plan_R=plan.R, prof_s=pr["s"], prof_xy=pr["xy"], prof_req=pr["req"], prof_ground=pr["ground"],
                    prof_binding=np.asarray(pr["binding"]), prof_t=pr["t"], stages=np.array(plan.stages, float), finger_axis=plan.grasp.finger_axis,
                    gripper_parts=np.array([[q.z_lo, q.z_hi, q.radius, q.finger, q.eu, q.ew] for q in sc.gripper]),
                    bodies=np.array(list(sc.bodies)), body_lo=np.array([B.lo for B in sc.bodies.values()]), body_hi=np.array([B.hi for B in sc.bodies.values()]),
                    support_z=sc.support_z, tip_dz=sc.tip_dz,
                    tr_p=(tr.p if tr is not None else np.zeros((0, 3))), tr_u=(tr.profile["u"] if tr is not None else np.zeros(0)),
                    tr_xy=(tr.profile["xy"] if tr is not None else np.zeros((0, 2))), tr_req=(tr.profile["req"] if tr is not None else np.zeros(0)),
                    tr_from=(self.tr_from if tr is not None else -1), tr_zc=(tr.z_cruise if tr is not None else np.nan),
                    tr_held_dz=(tr.held_part.z_lo if tr is not None else np.nan))
