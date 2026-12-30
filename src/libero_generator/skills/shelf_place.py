"""Shelf place: put a rim object into an open shelf compartment through its side opening with the side grasp
(primitives/pick_and_place/shelf.py plan_place_side; insert ctrl.shelf_place, off by default).

Chain (insert): approach_pick[ShelfPlaceGrasp] -> grip_settle -> shelf_place. The grasp target plans the side grasp that is
admissible both where the object stands and at a set-down pose just inside the opening; shelf_place follows one path: the
grasp's exit (the object lifted off its support), a transfer over the scene with the hand turning to the goal's orientation,
the goal's way in reversed from the pick's exit (level in through the opening, then the short move along the approach axis),
the release, and the goal's way out (the pick's entry reversed, hand only), then up."""
from __future__ import annotations

import numpy as np

from .base import Skill


class ShelfPlaceGrasp:
    """Grasp target for approach_pick: plan_place_side (records ctx.shelf_info, ctx.grasp_kind = 'rim_side')."""

    def __init__(self, target: str, dest: str):
        self.target, self.dest = target, dest

    def plan(self, ctx):
        from dataclasses import replace
        from ..common import scene as S
        from ..common.variation import scaled
        from ..primitives.pick_and_place.params import CtrlParams as PPC
        from ..primitives.pick_and_place.shelf import plan_place_side
        ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        key = S.find_body(ctx.scene, self.target)
        c = replace(PPC(), stacked_preshape=bool(getattr(ctx.ctrl, "stacked_preshape", False)))   # the side grasp's own parameters
        if getattr(ctx.ctrl, "shelf_level_place", False):               # + the level pinch (shelf_level.py)
            c = replace(c, shelf_level=True)
        plan, ctx.shelf_info = plan_place_side(ctx, key, self.dest, scaled(ctx.prm, ctx.var["speed"]), c)
        if plan is None:
            from ..common.infeasible import PlanningInfeasible
            raise PlanningInfeasible(f"insert: no side grasp admissible at both ends for {self.target} ({ctx.shelf_info.get('reason')})",
                                     dict(primitive="insert", check="shelf_place", target=self.target, needs_skill="shelf_place",
                                          info={k: v for k, v in ctx.shelf_info.items() if k in ("reason", "goals", "tried")}))
        ctx.grasp_kind = "rim_side"; ctx.margin_level = 1.0; ctx.shelf_c = c
        return plan

    @staticmethod
    def aligned(p, gap, g, c):
        if g.bounds.get("level"):                                        # level pinch: on the level entry line (closes on the move)
            from .grasp_targets import PlaceGrasp
            return PlaceGrasp.aligned(np.asarray(p, float), gap, g, getattr(c, "_pp", None) or _LevelGate)
        return float(np.linalg.norm(np.asarray(p)[:2] - g.xy)) < 0.010


class _LevelGate:
    shelf_level_close_d = 0.025
    shelf_level_close_lat = 0.012


class ShelfPlace(Skill):
    name = "shelf_place"
    META = dict(
        does="carry an object held by a side grasp into an open compartment through its side opening and set it down just "
             "inside; release; back out the way the hand would have come in to pick it there",
        starts="object held by the side grasp (rim_side)", ends="hand outside the compartment, object released inside",
        applies="In(rim object, open shelf compartment) (KS9 wooden_two_layer_shelf), with insert ctrl.shelf_place",
        variation="speed scale", used_by=("insert",),
    )

    def __init__(self, ctx, plan):
        super().__init__(ctx)
        self.plan = plan; self.path = None; self.phase = "carry"

    def start(self, k, p, R, gap):
        from ..common.paths import blend, linear
        ctx = self.ctx; c = ctx.shelf_c; pl = self.plan.grasp.bounds["place"]
        Rs = self.plan.R[-1]; Rg = np.asarray(pl["R"], float); a = ctx.prm.a_max; v = c.shelf_v
        W1 = [np.asarray(self.plan.p[-1], float)] + [np.asarray(w, float) for w in pl["src_out"]]
        W2 = [np.asarray(w, float) for w in pl["transfer"]]               # up, over, down to the way in's first point
        W3 = [np.asarray(w, float) for w in pl["way_in"][1:]] + [np.asarray(pl["q"], float)]
        segs = []
        for i in range(len(W1) - 1):
            segs.append(linear(W1[i], Rs, W1[i + 1], Rs, v, a))
        P = [W1[-1]] + W2
        for i in range(len(P) - 1):                                      # the hand turns to the goal's orientation on the transfer
            Ra = Rs if i == 0 else (Rg if i >= 2 else Rs)
            Rb = Rs if i == 0 else Rg
            segs.append(linear(P[i], Ra, P[i + 1], Rb, ctx.prm.v_max, a, w=ctx.prm.w_max))
        Q = [P[-1]] + W3
        for i in range(len(Q) - 1):
            segs.append(linear(Q[i], Rg, Q[i + 1], Rg, v, a))
        ov = [int(round(0.5 * min(x.T, y.T))) for x, y in zip(segs[:-1], segs[1:])]
        ov[-1] = 0                                                       # arrive at the set-down pose (the release follows)
        J, _ = blend(segs, ov)
        out = [np.asarray(pl["q"], float)] + [np.asarray(w, float) for w in pl["way_out"]]
        out.append(out[-1] + np.r_[0.0, 0.0, c.shelf_exit_rise])
        rs = [linear(out[i], Rg, out[i + 1], Rg, v, a) for i in range(len(out) - 1)]
        Rt, _ = blend(rs, [int(round(0.5 * min(x.T, y.T))) for x, y in zip(rs[:-1], rs[1:])])
        self.path, self.T_in, self.retreat = J, J.T, Rt
        self.k_release = None; ctx.carry_from = k
        ctx.hand_ref = (Rt.p[-1], Rt.R[-1])

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx; j = k - self.k0
        if self.phase == "carry" and j >= self.T_in:
            self.phase = "release"; ctx.released_at = k; self.k_release = k
        if self.phase == "release" and k >= self.k_release + int(ctx.ctrl.release_wait):
            self.phase = "retreat"; self.k_ret = k
        return self.phase == "retreat" and k >= self.k_ret + self.retreat.T

    def reference(self, k):
        if self.phase == "retreat" and k >= getattr(self, "k_ret", 10 ** 9):
            Q = self.retreat; j = min(k - self.k_ret, Q.T)
        else:
            Q = self.path; j = min(k - self.k0, Q.T)
        j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]
