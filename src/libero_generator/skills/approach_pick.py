"""Skill approach_pick: from the start pose to the moment of the grasp. The grasp target (where to grasp, the hand's
orientation, the incidence: straight down, pitched to a rim's flare, a level slide in under an overhang) comes from a
grasp-target planner (skills/grasp_targets.py), which returns the whole approach plan; this skill runs it and fires the
close command so that the pads reach the object when the hand arrives (the command leads the arrival by the predicted
pad travel time). Ends at the arrival once the close command is out; the pads may still be closing (the connector
grip_settle waits for them). One skill for the whole approach: the turn into the incidence is part
of the approach path, not a hand-over (a skill boundary would stop the hand)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common import scene as S
from ..common.approach import plan_summary
from ..common.gripper import CLOSE_PROFILE, CLOSE_RATE, steps_to_close
from .base import PlanningSceneParams, Skill


@dataclass
class ApproachPickParams(PlanningSceneParams):
    # gripper close model (common.gripper)
    close_profile: tuple = CLOSE_PROFILE
    close_rate: float = CLOSE_RATE
    # close: aim pad contact this many steps after the arrival ("predict"), or close once arrived ("arrival")
    contact_after: float = 0.0
    close_mode: str = "predict"
    margin_levels: tuple = (1.0, 0.6, 0.3)   # grasp: scale on margin_xy / margin_z, tried in order only when nothing fits


@dataclass
class FlowParams:
    # "flow" (default off; on in ops/recipe/options.txt and per task in suite_options): blend the grasp pause into the motion so the speed
    # profile is closer to two back-to-back bells (near-still steps between the two bells lower the spectral smoothness).
    #   flow_contact_after: the close command aims pad contact this many steps after the arrival (negative: before it, while the
    #     hand still creeps down); a grasp target with its own positive lead (careful nested grasp) keeps it
    #   flow_grip_hold: the carry starts this many steps after both pads touch (grip_settle's grip_hold)
    #   flow_lift_lead: ... or this many steps before the predicted pad contact (0: off)
    flow: bool = False
    flow_contact_after: float = 0.0
    flow_grip_hold: int = 0
    flow_lift_lead: int = 0
    # "sharp" (default off; a task option): retime the approach's end / the carry's start (same path, common.timing.
    # sharpen_end / sharpen_start) so the speed falls to / rises from rest linearly from the step of steepest deceleration /
    # acceleration instead of on the min-jerk tail: the grasp becomes a V in the speed row instead of a flat bottom.
    #   sharp_arrive: 0 off, else the gain of the approach's final fall (1: the same peak deceleration, > 1 steeper)
    #   sharp_lift: 0 off, else the gain of the carry's first rise (place skills, lift_arc_drop)
    #   sharp_arrive_rim: also for rim grasps (kind rim*; default off: a sharp arrival raises the rim slip)
    sharp_arrive: float = 0.0
    sharp_arrive_rim: bool = False
    sharp_arrive_rim_h: float = 0.0  # ... also for rim grasps of held objects lower than this (m; 0 off): the plate (L-G-06);
                                     # leaves lift_rim_gate untouched
    sharp_lift: float = 0.0
    lift_rim_gate_h: float = 0.0  # ... only for held objects lower than this (m; 0: all): the plate (~2 cm), not the bowls
    lift_rim_gate: object = False # True | "lead" | "sharp" (which of the two it gates): sharp_lift and flow_lift_lead skip rim grasps too (as sharp_arrive without sharp_arrive_rim):
                                  # with both on, the plate's rim grasp slips; False: off
    # "skew" (default off; switched on for libero_90 by runtime/suite_options.py): retime the approach and the
    # carry along their own paths (common.timing.skew_retime) so that the approach's speed bell leans late (slow build-up, firmer
    # arrival) and the carry's leans early (quick lift-off, long gentle set-down): two separate symmetric bells around the grasp
    # stop modulate the speed spectrum; leaned toward the stop they form one hump with a notch.
    #   skew_approach: c of the approach (> 0: peak later; 0 off)
    #   skew_carry: c of the carry, applied as -c (> 0: peak earlier; 0 off); place skills, lift_arc_drop
    skew_approach: float = 0.0
    skew_carry: float = 0.0
    # approach_stretch (default 1.0 = off; LIBERO-90 task option): the approach plan retimed uniformly along its
    # own path f times slower (common.timing.stretch_retime; speeds / f, accelerations / f^2), so the approach's speed bell stays
    # below the carry's in the spectrum.
    approach_stretch: float = 1.0
    # xy tolerance of the close gate for a rim grasp (m; 0 = PlaceGrasp.aligned's 6 mm); S-09
    close_align_rim: float = 0.0
    # a touch (ctx.track_touch, grip_settle's carry gate) counts only once the pad gap closes slower than this (m/step;
    # 0 off); only for the rim grasps that sharp_arrive_rim_h retimed (ctx.touch_gap_gate): fingers that brush the plate while
    # still closing fast are not a touch
    touch_gap_rate: float = 0.0
    # S-01; default off: rim grasps of held objects at least rim_tall_h tall (the bowls, not the ~2 cm plate)
    #   rim_tall_sharp: sharp_arrive also for them (lift_rim_gate and touch_gap_rate untouched); the grasp's flat bottom
    #     becomes a V
    #   rim_tall_contact_after: their flow_contact_after (the close aims pad contact this many steps after the arrival; 0: the
    #     common flow_contact_after); -1: the pads close before the lift lead raises the hand
    #   rim_tall_lift: their sharp_lift gain (0: the common sharp_lift)
    rim_tall_h: float = 0.0
    rim_tall_sharp: bool = False
    # default off: top / box grasps (TopGrasp, PlaceGrasp kind "box") of held objects
    # lower than low_box_h (m; 0 off): the lift waits for the grip (flow_lift_lead skipped, and a touch counts only once the pad gap
    # closes slower than touch_gap_rate). A low box (the 18 mm cream cheese) is otherwise caught by the pads' lower edge while the
    # hand already rises
    low_box_h: float = 0.0
    rim_tall_contact_after: float = 0.0
    rim_tall_lift: float = 0.0
    # flat grasp (default off): top / box grasps of held objects lower than flat_close_h (m; 0 off;
    # butter / cream cheese / pudding / cookies are 17-27 mm) close only once the hand has ARRIVED at the grasp pose: the close
    # command waits until the reference has ended (k >= T) and the grip site is within flat_close_dz above its planned grasp height
    # (or flat_close_wait steps after k = T without the xy alignment); the predicted lead would close the hand above the grasp
    # while it still descends. flat_preshape_margin > 0: the opening is
    # narrowed during the approach (stacked.preshape_options: from the reset state by opening steps, from fully open by closing
    # steps) to the narrowest reachable opening that keeps this margin per side over the box's width across the pads, so the pads
    # close in fewer steps after the arrival.
    flat_close_h: float = 0.0
    flat_close_dz: float = 0.003
    flat_close_wait: int = 2
    flat_close_v: float = 0.003   # ... or earlier (from T - 2) once the hand is within flat_close_dz, descends <= this (m/step) and is
    flat_close_xy: float = 0.010  # within this of the grasp pose in xy
    flat_preshape_margin: float = 0.0
    flat_close_skip: tuple = ("bowl", "ramekin", "plate", "mug", "cup")   # ... never for round / hollow objects (the white bowl is 34-36 mm)


def skew_carry(ctrl, P, R):
    """The carry path retimed with its speed peak earlier (FlowParams.skew_carry); (P, R, tau) with tau[n] the old index of new step
    n (tau = None when off)."""
    c = float(getattr(ctrl, "skew_carry", 0.0) or 0.0)
    if c <= 0.0:
        return P, R, None
    from ..common.timing import skew_retime
    return skew_retime(P, R, -c)


def rim_gated(ctx, which: str) -> bool:
    """A rim grasp that the lift option `which` ("lead" | "sharp") skips (FlowParams.lift_rim_gate)."""
    c = ctx.ctrl; g = getattr(c, "lift_rim_gate", False); h = float(getattr(c, "lift_rim_gate_h", 0.0) or 0.0)
    if h > 0.0:
        b = getattr(getattr(ctx, "scene", None), "bodies", {}).get(getattr(ctx, "tkey", None))
        if b is None or float(b.hi[2] - b.lo[2]) >= h:
            return False
    return ((g is True or g == which) and str(getattr(ctx, "grasp_kind", None) or "").startswith("rim")
            and not getattr(c, "sharp_arrive_rim", False))


def rim_tall(ctx) -> bool:
    """A rim grasp of a held object at least FlowParams.rim_tall_h tall (False when rim_tall_h is 0)."""
    h = float(getattr(ctx.ctrl, "rim_tall_h", 0.0) or 0.0)
    if h <= 0.0 or not str(getattr(ctx, "grasp_kind", None) or "").startswith("rim"):
        return False
    b = getattr(getattr(ctx, "scene", None), "bodies", {}).get(getattr(ctx, "tkey", None))
    return b is not None and float(b.hi[2] - b.lo[2]) >= h


def low_box(ctx, planner) -> bool:
    """A top / box grasp of a held object lower than FlowParams.low_box_h (False when low_box_h is 0)."""
    h = float(getattr(ctx.ctrl, "low_box_h", 0.0) or 0.0)
    if h <= 0.0 or type(planner).__name__ not in ("TopGrasp", "PlaceGrasp"):
        return False
    if str(getattr(ctx, "grasp_kind", None) or "box") != "box":
        return False
    b = getattr(getattr(ctx, "scene", None), "bodies", {}).get(getattr(ctx, "tkey", None))
    return b is not None and float(b.hi[2] - b.lo[2]) < h


def flat_box(ctx, planner) -> bool:
    """Flat grasp: a top / box grasp of a held object lower than FlowParams.flat_close_h (False when it is 0)."""
    h = float(getattr(ctx.ctrl, "flat_close_h", 0.0) or 0.0)
    if h <= 0.0 or type(planner).__name__ not in ("TopGrasp", "PlaceGrasp"):
        return False
    if str(getattr(ctx, "grasp_kind", None) or "box") not in ("box", "box_under"):   # (box_under: pudding / cookies boxes the
        return False                                                               # planner takes in under a neighbour's overhang)
    tk = str(getattr(ctx, "tkey", None) or "")
    if any(w in tk for w in (getattr(ctx.ctrl, "flat_close_skip", ()) or ())):
        return False
    b = getattr(getattr(ctx, "scene", None), "bodies", {}).get(getattr(ctx, "tkey", None))
    return b is not None and float(b.hi[2] - b.lo[2]) < h


def flat_preshape(ctx, plan):
    """Flat grasp: (command sign, steps, gap) of the narrowest opening reachable from the current pad gap that keeps
    FlowParams.flat_preshape_margin per side over the grasp's width across the pads; None when off / nothing narrower fits."""
    mg = float(getattr(ctx.ctrl, "flat_preshape_margin", 0.0) or 0.0)
    if mg <= 0.0:
        return None
    from ..primitives.pick_and_place.stacked import preshape_options
    m, d = S._raw(ctx.env.sim)
    _, gap_now = S.pad_state(m, d)
    g = plan.grasp; w = float(max(g.contact_width or 0.0, g.width or 0.0))
    opts = [o for o in preshape_options(float(gap_now)) if o[1] > 0 and o[2] >= w + 2 * mg]
    return min(opts, key=lambda o: o[2]) if opts else None


def rim_low(ctx) -> bool:
    """Plate rim grasp: a rim grasp of a held object LOWER than FlowParams.rim_tall_h (the ~2 cm plate; False when
    rim_tall_h is 0)."""
    h = float(getattr(ctx.ctrl, "rim_tall_h", 0.0) or 0.0)
    if h <= 0.0 or not str(getattr(ctx, "grasp_kind", None) or "").startswith("rim"):
        return False
    b = getattr(getattr(ctx, "scene", None), "bodies", {}).get(getattr(ctx, "tkey", None))
    return b is not None and float(b.hi[2] - b.lo[2]) < h


def sharp_lift(ctrl, P, R, gain=None):
    """The carry path with its start retimed (FlowParams.sharp_lift; `gain` overrides it); (P, R, saved steps), saved 0 when off
    or unchanged."""
    g = float(getattr(ctrl, "sharp_lift", 0.0) or 0.0) if gain is None else float(gain)
    if g <= 0.0:
        return P, R, 0
    from ..common.timing import sharpen_start
    return sharpen_start(P, R, gain=g)


class ApproachPick(Skill):
    name = "approach_pick"
    META = dict(
        does="approach an object and close on it; the grasp target (point, orientation, incidence) from a grasp-target planner",
        starts="hand free, gripper open, anywhere above the scene",
        ends="hand at the grasp pose, close command given (pads may still be closing)",
        applies="any object the grasp-target planners find a grasp for (top: box footprint fits the open gripper; rim: "
                "hollow objects wider than the gripper; under: rim under an overhang)",
        variation="common.variation: approach bow (bulge_a), descent delay, preferred-yaw jitter, speed scale; grasp height "
                  "(pick_and_place targets)",
        used_by=("pick_and_drop", "pick_and_place", "turn_on_off", "insert"),
    )

    def __init__(self, ctx, planner):
        super().__init__(ctx)
        self.planner = planner
        self.plan = None; self.arrived_at = None; self.trigger = {}; self.lead_info = None; self.lift = None
        self.phase = "approach"

    def start(self, k, p, R, gap):
        ctx = self.ctx
        lead = getattr(ctx, "lead_in", None)                             # a sequence's lift-out joined into this approach (lead_in.py):
        if lead is not None:                                             # the lift runs while the scene settles, then the plan
            from .lead_in import lift_path
            self.lift = lift_path(p, R, *lead)
            ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
            ctx.tkey = S.find_body(ctx.scene, self.planner.target)
            ctx.hand_ref = (self.lift.p[-1], self.lift.R[-1])
            return
        from .lift_off import needs_settle
        if type(self.planner).__name__ == "PlaceGrasp" and needs_settle(ctx, self.planner.target):   # the target still moves on a
            from ..common.paths import Path                                     # movable object: hold, plan once it rests
            n = int(ctx.ctrl.lift_off_wait) + 1                                 # (skills/lift_off.py; joined as a lead-in)
            self.lift = Path(np.repeat(np.asarray(p, float)[None], n, 0), np.repeat(np.asarray(R, float)[None], n, 0), dict(T=n - 1))
            self._settle_wait = True
            ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
            ctx.tkey = S.find_body(ctx.scene, self.planner.target)
            ctx.hand_ref = (self.lift.p[-1], self.lift.R[-1])
            return
        self._plan(ctx)

    def _plan(self, ctx, j=None):
        self.plan = self.planner.plan(ctx)
        ctx.tkey = getattr(self.planner, "tkey", None) or self.plan.grasp.target   # a knob: the fixture's root body
        from .lift_off import grasp_clearance
        grasp_clearance(ctx, self.plan.grasp)                            # off a movable support: fingers to support (a record)
        if j is not None:
            from .lead_in import join
            P, Rs, k_a, info = join(ctx, self.plan, self.lift, skip={ctx.tkey}, j_min=j)
            self.plan.p, self.plan.R, self.plan.T = P, Rs, len(P) - 1
            self.lead_info = dict(info, k_approach=int(k_a)); self.lift = None
        g = float(getattr(ctx.ctrl, "sharp_arrive", 0.0) or 0.0); ctx.touch_gap_gate = False
        if str(getattr(ctx, "grasp_kind", None) or "").startswith("rim") and not getattr(ctx.ctrl, "sharp_arrive_rim", False):
            h = float(getattr(ctx.ctrl, "sharp_arrive_rim_h", 0.0) or 0.0)
            bd = getattr(getattr(ctx, "scene", None), "bodies", {}).get(getattr(ctx, "tkey", None)) if h > 0.0 else None
            if bd is None or float(bd.hi[2] - bd.lo[2]) >= h:
                g = 0.0
            ctx.touch_gap_gate = g > 0.0                                 # touch_gap_rate applies to this grasp only
            if g == 0.0 and getattr(ctx.ctrl, "rim_tall_sharp", False) and rim_tall(ctx):
                g = float(getattr(ctx.ctrl, "sharp_arrive", 0.0) or 0.0)     # the bowls (FlowParams.rim_tall_sharp)
        g_p = float(getattr(ctx.ctrl, "ps_rim_arrive", 0.0) or 0.0)
        if g_p > 0.0 and g > 0.0 and rim_low(ctx):                       # plate rim grasp: the plate's own (steeper) gain
            g = g_p
        g_t = float(getattr(ctx.ctrl, "tilt_sharp_arrive", 0.0) or 0.0)
        if g_t > 0.0 and getattr(ctx, "tilted", False):                 # insert's tilted handle grasp (its own option)
            g = g_t
        g_k = float(getattr(ctx.ctrl, "turn_sharp_arrive", 0.0) or 0.0)
        if g_k > 0.0 and getattr(ctx, "knob", None) is not None and getattr(ctx, "seq_next", False):
            g = g_k                                                      # a knob approach in a sequence (turn_on_off option)
        ctx.low_box = low_box(ctx, self.planner)
        self.flat = None
        if flat_box(ctx, self.planner):                                  # flat grasp: close after the arrival
            ps = flat_preshape(ctx, self.plan) if getattr(ctx, "preshape", None) is None else None
            self.flat = dict(pre=None if ps is None else dict(cmd=float(ps[0]), steps=int(ps[1]), gap=float(ps[2]), k0=None))
            self.plan.checks["flat_close"] = dict(preshape_gap_mm=None if ps is None else round(1000 * ps[2], 1))
        if ctx.low_box:
            ctx.touch_gap_gate = True                                    # FlowParams.low_box_h: the lift waits for the grip
        if g > 0.0:                                                      # sharp arrival (FlowParams.sharp_arrive)
            from ..common.timing import sharpen_end
            P2, R2, saved = sharpen_end(self.plan.p, self.plan.R, gain=g)
            if saved > 0:
                self.plan.p, self.plan.R, self.plan.T = P2, R2, len(P2) - 1
            self.plan.checks["sharp_arrive_saved"] = int(saved)
        ca = float(getattr(ctx.ctrl, "skew_approach", 0.0) or 0.0)
        if ca > 0.0:                                                     # leaning approach bell (FlowParams.skew_approach)
            from ..common.timing import skew_retime
            T0 = self.plan.T
            P2, R2, _tau = skew_retime(self.plan.p, self.plan.R, ca)
            self.plan.p, self.plan.R, self.plan.T = P2, R2, len(P2) - 1
            self.plan.checks["skew_approach"] = dict(c=ca, T0=int(T0), T=int(self.plan.T))
        fs = float(getattr(ctx.ctrl, "approach_stretch", 1.0) or 1.0)
        if fs > 1.0:                                                     # slower approach (FlowParams.approach_stretch)
            from ..common.timing import stretch_retime
            T0 = self.plan.T
            P2, R2 = stretch_retime(self.plan.p, self.plan.R, fs)
            self.plan.p, self.plan.R, self.plan.T = P2, R2, len(P2) - 1
            self.plan.checks["approach_stretch"] = dict(f=fs, T0=int(T0), T=int(self.plan.T))
        from ..common import robust
        rb = robust.grasp_offset(ctx.prm)
        if rb is not None:                                               # test only: robustness audit (PlanParams.rb_grasp)
            self.plan.p, self.plan.R = robust.shift_path(self.plan.p, self.plan.R, self.plan.T, ctx.prm.rb_lead, rb[0], rb[1])
            self.plan.checks["rb_grasp"] = [float(x) for x in ctx.prm.rb_grasp]
            self._rb_d = rb[0]
        ctx.hand_ref = (self.plan.p[-1], self.plan.R[-1])

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx
        self._sf_p = p                                                   # read only by stillfix.gate_reference
        if self.lift is not None:                                        # lead-in: plan once the scene's joints have settled
            from .lead_in import settled
            j = k - self.k0
            if getattr(self, "_settle_wait", False):                       # skills/lift_off.py: wait for the target to rest
                from .lift_off import settled_target
                if not (settled_target(ctx) or j >= self.lift.T):
                    return False
                from ..common.paths import Path
                self.lift = Path(self.lift.p[:j + 1], self.lift.R[:j + 1], dict(T=j))   # the hold so far, then the approach
                ctx.lift_off_settle["waited"] = int(j)
                ctx.start_pos = self.lift.p[-1].copy(); self._plan(ctx, j)
            elif not (settled(ctx.env.sim, ctx.ctrl.lead_in_settle) or j >= ctx.ctrl.lead_in_wait):
                return False
            else:
                ctx.start_pos = self.lift.p[-1].copy(); self._plan(ctx, j)
        if self.phase == "approach" and k >= self.plan.T:
            self.phase = "hold"; self.arrived_at = k              # arrived; the close command may still be due
        if self.arrived_at is not None and ctx.closed_at is not None:
            return True                                          # the connector tracks the pads from this step on
        ctx.track_touch(k)
        return False

    def reference(self, k):
        if self.lift is not None:
            Q = self.lift; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
            return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]
        P, R, T = self.plan.p, self.plan.R, self.plan.T
        if k > T and getattr(self.ctx.ctrl, "sf_gate_boost", 0.0):     # sf_gate_boost: stacked close gate, held reference
            from .stillfix import gate_active, gate_reference
            if gate_active(self.ctx):
                return gate_reference(self, P[T], R[T])
        return P[min(k, T)], P[min(k + 1, T)], R[min(k, T)], R[min(k + 1, T)]

    def gripper(self, k, p, gap) -> float:
        ctx = self.ctx
        if ctx.closed_at is None and self.lift is None:
            fire, self.trigger = self._close_trigger(k, p, gap)
            if fire:
                ctx.closed_at = k
                ctx.touch_pred = k + float(self.trigger.get("n_touch", 0.0))   # predicted step of pad contact (flow lift lead)
        if ctx.closed_at == k and getattr(ctx, "stacked_info", None) and (ctx.stacked_info or {}).get("chosen"):   # stacked grasp:
            from ..primitives.pick_and_place.stacked import close_gate                                   # close only once the hand
            if not close_gate(ctx, self, k, p):                                                         # has stopped over the grasp
                ctx.closed_at = None
        if ctx.closed_at is None and getattr(ctx, "caddy_aperture", None) is not None:   # skills/caddy.py: reduced aperture
            from .caddy import aperture_command
            return aperture_command(ctx, gap)
        fl = getattr(self, "flat", None)
        if ctx.closed_at is None and fl is not None and fl.get("pre") is not None and self.lift is None:
            ps = fl["pre"]                                               # flat grasp: narrowed opening
            if ps["k0"] is None:
                ps["k0"] = int(k)
            return ps["cmd"] if k - ps["k0"] < ps["steps"] else 0.0
        if ctx.closed_at is None and (getattr(ctx.ctrl, "stacked_preshape", False) or getattr(ctx.ctrl, "stacked_plate", False)):   # stacked grasp: pre-shaped opening
            if self.lift is not None and getattr(self, "_settle_wait", False):
                return 0.0                                       # (the finger target kept at its reset while the target settles)
            if getattr(ctx, "preshape", None) is not None:
                from ..primitives.pick_and_place.stacked import preshape_command
                return preshape_command(ctx, k)
        return super().gripper(k, p, gap)

    def _close_trigger(self, k, p, gap):
        """Predicted steps to arrival vs predicted steps until the pads touch the object."""
        P, T = self.plan.p, self.plan.T; c = self.ctx.ctrl
        if k >= T:
            n_arr = 0.0
        else:
            vz = abs(P[k + 1, 2] - P[k, 2]); lag = max(0.0, p[2] - P[k, 2]) / max(vz, 1e-3)
            cap = float(getattr(c, "s10_lag_cap", 0.0) or 0.0)            # s10_lag_cap: box / top grasps only (a rim
            if cap > 0.0 and str(getattr(self.ctx, "grasp_kind", None) or "box").startswith("rim"):   # grasp closed on a hand still
                cap = 0.0                                                  # moving slips)
            n_arr = (T - k) + min(lag, cap or 10.0)
            if ((getattr(self.ctx, "cc_info", None) or {}).get("chosen")):   # cream cheese grasp: the planned time only (the
                n_arr = float(T - k)                                   # z lag over the slow last mm holds the close to the arrival)
        g = self.plan.grasp; pl = self.planner
        width = pl.touch_width(g) if hasattr(pl, "touch_width") else (g.contact_width or g.width)
        n_touch = steps_to_close(max(0.0, gap - width), c.close_profile, c.close_rate)
        p_al = p if getattr(self, "_rb_d", None) is None else np.asarray(p, float) - self._rb_d   # test only (rb_grasp): nominal target
        aligned = pl.aligned(p_al, gap, g, c) if hasattr(pl, "aligned") else np.linalg.norm(p_al[:2] - g.xy) < 0.006
        if not aligned and getattr(c, "wn_reach_xy", 0.0):              # skills/wine.py: reach-limited vertical descent
            from .wine import reach_aligned
            aligned = reach_aligned(self, k, p_al, g)
        if not aligned and getattr(c, "q_handle_gate", 0.0):            # skills/quality.py: reach-limited handle descent
            from .quality import handle_aligned
            aligned = handle_aligned(self, k, p_al, gap, g)
        lead = pl.contact_after(c) if hasattr(pl, "contact_after") else c.contact_after
        s10 = float(getattr(c, "s10_loose_ca", 99.0))
        if s10 < 99.0 and lead > s10 and getattr(self.ctx, "stacked_on", None) is not None:
            lead = s10                                                 # skills/stills10.py: loose support, earlier pad contact
        if getattr(c, "flow", False) and lead <= 0.0:                 # flow: pad contact before the arrival (FlowParams)
            ca = float(getattr(c, "rim_tall_contact_after", 0.0) or 0.0)
            lead = min(lead, ca if ca != 0.0 and rim_tall(self.ctx) else c.flow_contact_after)
        pl_lead = float(getattr(c, "ps_rim_lead", 0.0) or 0.0)
        if pl_lead > 0.0 and rim_low(self.ctx):                         # plate rim grasp: the plate's pinch closes earlier
            lead = lead - pl_lead
        if getattr(self, "flat", None) is not None:                     # flat grasp: only once arrived
            dz = float(p[2] - P[T, 2])
            w = int(c.flat_close_wait)                                   # arrived: aligned, or w steps after the reference ended
            vz = float(self._flat_pz - p[2]) if getattr(self, "_flat_pz", None) is not None else 1.0
            self._flat_pz = float(p[2])
            near = (k >= T - 2 and dz <= float(c.flat_close_dz) and vz <= float(c.flat_close_v)
                    and float(np.linalg.norm(np.asarray(p, float)[:2] - P[T, :2])) <= float(c.flat_close_xy))
            fire = near or (k >= T and dz <= float(c.flat_close_dz) and (aligned or k >= T + w)) or k >= T + w + 4
            out = dict(n_arr=float(n_arr), n_touch=float(n_touch), flat_dz_mm=round(1000 * dz, 2), flat_vz_mm=round(1000 * vz, 2))
            return fire, out
        if getattr(c, "close_mode", "predict") == "arrival":
            fire = aligned and k >= T and np.linalg.norm(p - P[T]) < 0.002
        else:
            fire = (aligned and (n_arr + lead <= n_touch or k >= T + 3)) or k >= T + 8   # never wait forever
            if not fire and getattr(c, "sf_stall_v", 0.0):              # sf_stall_v: blocked hand, close now
                from .stillfix import stall_close
                fire = stall_close(self, k, p)
        out = dict(n_arr=float(n_arr), n_touch=float(n_touch))
        if getattr(self, "trigger_wn", None) is not None:              # skills/wine.py (only when reach_aligned passed)
            out["wn"] = self.trigger_wn
        if getattr(self, "trigger_q", None) is not None:               # skills/quality.py (only when handle_aligned passed)
            out["q_handle"] = self.trigger_q
        return fire, out

    def summary(self) -> dict:
        return dict(plan=plan_summary(self.plan), lead_in=self.lead_info)
