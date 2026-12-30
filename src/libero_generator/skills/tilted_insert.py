"""Tilted insert skills (insert, L-10): after the tilted handle grasp (grasp target handle_tilted)
the hand keeps its tilt through the carry, so the object goes in as deep as it has to in one move and no push-in follows.
Algorithm: primitives/insert/tilted.py.

    tilted_carry     from a fresh snapshot: turn about the vertical so the handle points out of the opening (small: gated by
                     tilt_max_turn), lift into the opening's height window and carry straight in, the hand tilted as grasped,
                     to the deepest release the tilted hand and the wrist links allow; lower, open, wait release_wait
    tilted_retreat   back out of the opening and level the hand on the way (one move: out, up and turned to vertical), so the
                     next step plans from a vertical hand (the composer's levelling is not needed)
"""
from __future__ import annotations

import numpy as np

from .base import Skill


class TiltedCarry(Skill):
    name = "tilted_carry"
    META = dict(
        does="carry an object held by its handle with a tilted hand into an enclosure through its side opening, keeping the tilt: "
             "turned handle-out, lifted into the height window, straight in to the deepest release the tilted hand allows, "
             "lowered, released, wait",
        starts="object held by its handle, hand tilted (grasp target handle_tilted)",
        ends="released inside (open command tilt_release_lead steps before the set-down ends), once the pad gap grew by tilt_release_gap (or tilt_release_wait steps)",
        applies="In(obj, enclosure with a ceiling and a side opening) after a handle_tilted grasp (L-10 mug into the microwave)",
        variation="speed scale", used_by=("insert",),
    )

    def __init__(self, ctx):
        super().__init__(ctx)
        self.phase = "carry"

    def start(self, k, p, R, gap):
        from ..primitives.insert.tilted import plan_tilted_carry
        plan_tilted_carry(self.ctx, k, p, R)
        from ..common import robust
        rb = robust.place_offset(self.ctx.prm)
        if rb is not None:                                             # test only: robustness audit (PlanParams.rb_place): the release
            Q = self.ctx.carry; j_r = int(self.ctx.k_lowered - k - self.ctx.ctrl.tilt_release_lead)
            Q.p, Q.R = robust.shift_path(Q.p, Q.R, j_r, self.ctx.prm.rb_lead, rb)
        self.ctx.hand_ref = (self.ctx.carry.p[-1], self.ctx.carry.R[-1])

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx
        c = ctx.ctrl
        if self.phase == "carry" and k >= ctx.k_lowered - c.tilt_release_lead:   # the pads answer the open command ~3 steps late
            self.phase = "release"; ctx.released_at = k; self.gap0 = gap
        if self.phase != "release" or k < ctx.k_lowered:
            return False
        if c.tilt_release_gap > 0 and gap >= self.gap0 + c.tilt_release_gap:     # the pads are off the handle: retreat now
            return True
        return k >= ctx.released_at + c.tilt_release_wait

    def reference(self, k):
        Q = self.ctx.carry; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]


class SagCarry(TiltedCarry):
    name = "sag_carry"
    META = dict(
        does="tilted_carry with the mug's sag in the handle pinch compensated: each step the hand is turned about the finger axis by "
             "the measured rotation of the mug in the grip (and shifted so that the mug's origin stays on the plan), within the range "
             "whose posed hand / wrist clearances were checked at the carry start; the fingers open only once the mug stands within "
             "sag_release_deg of upright (or after sag_release_wait steps)",
        starts="object held by its handle, hand tilted (grasp target handle_tilted)",
        ends="released inside, upright, once the pad gap grew by tilt_release_gap (or tilt_release_wait steps)",
        applies="insert of a tall handled mug whose free height in the enclosure is below sag_window (e.g. a red_coffee_mug in the microwave: "
                "11.3 mm of free height), or sag_comp=on",
        variation="speed scale", used_by=("insert",),
    )

    def start(self, k, p, R, gap):
        from dataclasses import replace
        ctx = self.ctx
        c0 = ctx.ctrl
        ctx.ctrl = replace(c0, tilt_carry_accel=c0.sag_carry_accel)    # the sag carry's own acceleration (plan_tilted_carry reads it)
        try:
            super().start(k, p, R, gap)
        finally:
            ctx.ctrl = c0
        from ..primitives.insert.tilted import plan_sag
        self.sp = plan_sag(ctx, p, R)
        self.s_cmd = 0.0; self.s_prev = 0.0; self.I_r = 0.0; self.I_z = 0.0
        self.sh = np.zeros(3); self.sh_prev = np.zeros(3); self.frozen = False
        self.refs = {}; self.log = []; self.gate = None
        g = ctx.tracker.g; self.gains0 = (g.kp, g.kr)
        if c0.sag_kr > 0:
            g.kr = c0.sag_kr
        if c0.sag_kp > 0:
            g.kp = c0.sag_kp
        ctx.info["sag"] = dict(ctx.info.get("sag", {}), **self.sp["info"])

    def _measure(self, k, p, R):
        """The compensation for this step: in-grip rotation s (measured) + an integral of the mug's world orientation error about the
        finger axis (the wrist's compliance under the load and the tracking lag); the hand shift that keeps the mug's origin on the
        plan + an integral of its height error."""
        from ..primitives.insert.tilted import sag_measure, _body_pose
        from ..common.rotation import log_rot
        ctx = self.ctx; c = ctx.ctrl; sp = self.sp
        s, x_h, tilt = sag_measure(ctx, sp, p, R)
        Q = ctx.carry; j = min(k - self.k0, Q.T)
        o, Ro, _ = _body_pose(ctx)
        e_r = float(log_rot(Ro @ (Q.R[j] @ sp["rel0"]).T) @ (R @ sp["f_h"]))   # mug vs its planned orientation, about the finger axis
        e_z = float((Q.p[j] + Q.R[j] @ sp["x0"])[2] - o[2])               # planned origin height - measured
        if not self.frozen:
            lim = np.radians(c.sag_int_max_deg)
            self.I_r = float(np.clip(self.I_r + c.sag_ki * e_r, -lim, lim))
            self.I_z = float(np.clip(self.I_z + c.sag_kz * e_z, -c.sag_int_max_z, c.sag_int_max_z))
            tgt = float(np.clip(c.sag_gain * s + self.I_r, sp["s_lo"], sp["s_hi"]))
            r = np.radians(c.sag_rate_deg)
            self.s_prev = self.s_cmd
            self.s_cmd = self.s_cmd + float(np.clip(tgt - self.s_cmd, -r, r))
            from ..primitives.insert.tilted import rodrigues
            Rd = Q.R[j] @ rodrigues(sp["f_h"] * (-self.s_cmd))
            sh = Q.R[j] @ sp["x0"] - Rd @ x_h + np.array([0.0, 0.0, self.I_z])
            n = float(np.linalg.norm(sh))
            if n > sp["shift_max"]:
                sh = sh * (sp["shift_max"] / n)
            self.sh_prev = self.sh; self.sh = sh
        self.log.append((k, np.degrees(s), np.degrees(self.s_cmd), tilt, np.degrees(e_r), 1000 * e_z))
        return s, tilt

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx
        c = ctx.ctrl
        s, tilt = self._measure(k, p, R)
        if self.phase == "carry" and k >= ctx.k_lowered - c.tilt_release_lead:   # the upright gate: open once the mug stands
            waited = k - (ctx.k_lowered - c.tilt_release_lead)
            if tilt <= c.sag_release_deg or waited >= c.sag_release_wait:
                self.phase = "release"; ctx.released_at = k; self.gap0 = gap; self.frozen = True
                self.sh_prev = self.sh; self.s_prev = self.s_cmd
                self.gate = dict(step=int(k), waited=int(waited), tilt_deg=round(tilt, 2), in_grip_deg=round(float(np.degrees(s)), 2),
                                 comp_deg=round(float(np.degrees(self.s_cmd)), 2), upright=bool(tilt <= c.sag_release_deg))
                Q = ctx.carry
                ctx.sag_release = self._pose(Q.p[-1], Q.R[-1])
                ctx.hand_ref = ctx.sag_release
                g = ctx.tracker.g; g.kp, g.kr = self.gains0               # the retreat tracks with the chain's gains
        if self.phase != "release" or k < max(ctx.k_lowered, ctx.released_at + c.tilt_release_lead):
            return False
        if c.tilt_release_gap > 0 and gap >= self.gap0 + c.tilt_release_gap:
            self._record(k)
            return True
        if k >= ctx.released_at + c.tilt_release_wait:
            self._record(k)
            return True
        return False

    def _pose(self, P, Rp, ahead: bool = False):
        """(P, Rp) with the current compensation; ahead: extrapolated one step (the tracker's feed-forward sees its rate)."""
        from ..primitives.insert.tilted import rodrigues
        s, sh = self.s_cmd, self.sh
        if ahead and not self.frozen:
            s, sh = 2 * self.s_cmd - self.s_prev, 2 * self.sh - self.sh_prev
        return P + sh, Rp @ rodrigues(self.sp["f_h"] * (-s))

    def _record(self, k):
        from ..primitives.insert.tilted import handle_inside_mm
        self.ctx.info["sag"] = dict(self.ctx.info.get("sag", {}), **self.stats(), handle_inside_mm=handle_inside_mm(self.ctx))

    def stats(self) -> dict:
        """Measured so far: the release gate, the compensation range, max in-grip rotation / compensation / mug tilt, the per-step
        log rows (k, in-grip deg, compensation deg, tilt deg)."""
        ctx = self.ctx
        L = np.array([r[1:] for r in self.log]) if self.log else np.zeros((0, 3))
        k_lift = ctx.carry_from
        return dict(gate=self.gate, range_deg=[round(float(np.degrees(self.sp["s_lo"])), 2), round(float(np.degrees(self.sp["s_hi"])), 2)],
                    in_grip_max_deg=round(float(np.max(np.abs(L[:, 0]))), 2) if len(L) else None,
                    comp_max_deg=round(float(np.max(np.abs(L[:, 1]))), 2) if len(L) else None,
                    tilt_max_deg=round(float(np.max(L[:, 2])), 2) if len(L) else None,
                    tilt_end_deg=round(float(L[-1, 2]), 2) if len(L) else None,
                    T=len(L), k0=int(k_lift) if k_lift is not None else None,
                    log=[[int(r[0])] + [round(float(x), 2) for x in r[1:]] for r in self.log])

    def reference(self, k):
        hit = self.refs.get(k)
        if hit is not None:
            return hit
        Q = self.ctx.carry; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
        p0, R0 = self._pose(Q.p[j], Q.R[j]); p1, R1 = self._pose(Q.p[j1], Q.R[j1], ahead=True)
        out = (p0, p1, R0, R1)
        self.refs[k] = out
        return out


class TiltedRetreat(Skill):
    name = "tilted_retreat"
    META = dict(
        does="after a tilted release: back out of the opening, rise and level the hand in one move (two when the joined move "
             "does not clear: back along the approach axis first)",
        starts="object released inside the enclosure, hand tilted", ends="hand outside, vertical",
        applies="after tilted_carry", variation="speed scale", used_by=("insert",),
    )

    def __init__(self, ctx):
        super().__init__(ctx)
        self.path = None
        self.phase = "retreat"

    def start(self, k, p, R, gap):
        from ..primitives.insert.tilted import plan_tilted_retreat
        ctx = self.ctx
        self.path = ctx.retreat_path = plan_tilted_retreat(ctx); ctx.retreat_from = k

    def update(self, k, p, R, gap) -> bool:
        return k >= self.k0 + self.path.T

    def reference(self, k):
        Q = self.path; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]


class PitchedCarry(TiltedCarry):
    name = "pitched_carry"
    META = dict(
        does="carry an object without a handle (held from above across its thickness) into an open compartment through its front "
             "opening: lift, turn about the vertical (finger axis along the opening direction), pitch the hand toward the opening "
             "(the object's bottom leads, it lies nearly flat) while moving to a pre-insert pose, straight in; release, wait",
        starts="object held by a top grasp", ends="released inside (LIBERO's In usually holds earlier, on the way in)",
        applies="In(obj, open shelf compartment) for an object without a handle (LIBERO-90 STUDY_SCENE4 books)",
        variation="speed scale", used_by=("insert",),
    )

    def start(self, k, p, R, gap):
        from ..common.paths import Path
        from ..primitives.insert.pitched import plan_pitched_carry
        ctx = self.ctx
        self.failed = None
        try:
            plan_pitched_carry(ctx, k, p, R)
        except NotImplementedError as ex:                                 # no release pose for this attempt: hold the object where it
            self.failed = str(ex)[:2000]                                 # is (the episode runs out and fails like any other attempt),
            q, Rq = (np.asarray(x, float).copy() for x in ctx.hand_ref)  # so generate.py's fail-retries can try other variation seeds
            ctx.carry = Path(np.array([q, q]), np.array([Rq, Rq]), {})  # of the same initial state instead of the process aborting
            ctx.k_lowered = k + 1; ctx.carry_from = k; ctx.pitched = True   # with the episode's remaining seeds
            ctx.info.update(pitched=dict(failed=self.failed))
        ctx.hand_ref = (ctx.carry.p[-1], ctx.carry.R[-1])

    def update(self, k, p, R, gap) -> bool:
        if self.failed is not None:
            self.phase = "failed"
            return False                                                 # never released, never finished
        return self._update(k, p, R, gap)

    def _update(self, k, p, R, gap) -> bool:
        """tilted_carry's release without its pad-gap trigger: the measured gap is the horizontal projection of the pads' distance
        (common.scene.pad_state), meaningless with the finger axis pitched toward the vertical; the retreat waits tilt_release_wait."""
        ctx = self.ctx; c = ctx.ctrl
        if self.phase == "carry" and k >= ctx.k_lowered - c.tilt_release_lead:
            self.phase = "release"; ctx.released_at = k
        return self.phase == "release" and k >= max(ctx.k_lowered, ctx.released_at + c.tilt_release_wait)
