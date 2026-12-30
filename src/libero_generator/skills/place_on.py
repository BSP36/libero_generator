"""Place skills: carry a held object and set it down on (or into) a destination so that On / In holds. One planner
(primitives/pick_and_place/place.plan_place, from a fresh snapshot at the hand-over) compares the routes and the carry
shapes; the skill is the shape it chose. All three share the execution: release when the held object touches the
destination ('touch'), or led by the predicted release lag ('drop'); done once the goal holds or after release_wait.

    low_carry_place   small lift to a near place (cruise <= corner_lift over the grasp, <= corner_dist away): the L's
                      corners as circular fillets at the same cruise height, one constant speed
    lift_move_place   any other place on a destination: lift / move / set-down with their own time laws, the move
                      starting as early as the clearance allows (rounded corners)
    place_into        In(obj, fixture region) (a drawer): the set-down spot inside the region's box
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..common import scene as S
from ..common.gripper import release_lag
from ..common.regions import free_point
from .base import Skill
from .scenes import fine_planning_scene, inner_env


def contact_first_tail(pl, c, press: float) -> None:
    """Contact-first set-down (CtrlParams.tall_contact_v): from the start of the plan's final descent the height is
    re-timed to accelerate (tall_contact_a) to tall_contact_v, pass the contact height (z_end + press) at that speed
    and brake to rest at the plan's end. The start is delayed until at most tall_contact_xy of the plan's xy travel
    is left at the contact. Changes pl.p / pl.R / pl.T in place; records checks['contact_first']."""
    P = np.asarray(pl.p, float); Rs = np.asarray(pl.R, float); T = len(P) - 1
    z_end = float(P[-1, 2]); zc = z_end + press; a = float(c.tall_contact_a); vmax = float(c.tall_contact_v)
    seg = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1); rem = np.r_[np.cumsum(seg[::-1])[::-1], 0.0]   # xy travel left
    up = np.where(np.diff(P[:, 2]) > 1e-6)[0]
    j_fall = int(up[-1]) + 1 if len(up) else 0                    # the final descent starts here
    def profile(j0):
        v = max(float(P[j0, 2] - P[j0 + 1, 2]), 0.0); z = float(P[j0, 2]); zs = []
        for _ in range(400):
            d = z - z_end                                         # remaining distance; brake so that v^2 / 2a fits in it
            v = min(vmax, v + a, float(np.sqrt(max(2.0 * a * max(d - v, 0.0), 0.0)))) if d > 0 else 0.0
            v = max(v, min(a, d))
            z = max(z - v, z_end); zs.append(z)
            if z <= z_end + 1e-7:
                break
        return np.asarray(zs)
    for j0 in range(j_fall, T - 1):
        zs = profile(j0); n = len(zs)
        idx = np.minimum(np.arange(j0 + 1, j0 + 1 + n), T)
        kc = int(np.argmax(zs <= zc + 1e-9))                       # first new step at / below the contact height
        if rem[idx[kc]] <= c.tall_contact_xy and np.all(zs[:kc] >= np.minimum(P[idx[:kc], 2], zc) - 1e-9):
            break
    else:
        pl.checks["contact_first"] = dict(skipped="no start"); return
    tail = np.c_[P[idx, :2], zs]
    pl.p = np.vstack([P[:j0 + 1], tail]); pl.R = np.concatenate([Rs[:j0 + 1], Rs[idx]])
    Tn = len(pl.p) - 1; vel = -np.diff(pl.p[:, 2])
    pl.checks["contact_first"] = dict(j0=int(j0), j_fall=j_fall, h0_mm=round(1000 * float(P[j0, 2] - zc), 1), T0=int(T), T=int(Tn),
                                      v_contact_mm=round(1000 * float(vel[j0 + kc]), 2), xy_left_mm=round(1000 * float(rem[idx[kc]]), 1))
    pl.T = Tn
    pl.t_d = min(int(pl.t_d), Tn); pl.t_h = min(int(pl.t_h), Tn)


class PlaceSkill(Skill):
    """Shared execution of the place skills (the plan comes from `place_factory`)."""
    name = "place"

    def __init__(self, ctx, place):
        super().__init__(ctx)
        self.place = place
        self.phase = "place"
        self.corr = None                                             # (step index of the correction, xy shift of the path end)

    def start(self, k, p, R, gap):
        from .approach_pick import rim_gated, rim_tall, sharp_lift
        pl = self.place
        gt = float(getattr(self.ctx.ctrl, "rim_tall_lift", 0.0) or 0.0)
        gt = gt if gt > 0.0 and rim_tall(self.ctx) else None             # the bowls' own gain (FlowParams.rim_tall_lift)
        gp = float(getattr(self.ctx.ctrl, "ps_rim_lift", 0.0) or 0.0)
        if gp > 0.0:                                                   # plate rim grasp: the plate's own gain
            from .approach_pick import rim_low
            gt = gp if rim_low(self.ctx) else gt
        P2, R2, saved = sharp_lift(self.ctx.ctrl, pl.p, pl.R, gt)      # sharp carry start (FlowParams.sharp_lift)
        if saved > 0 and not rim_gated(self.ctx, "sharp"):
            pl.p, pl.R, pl.T = P2, R2, len(P2) - 1
            pl.t_d = max(0, pl.t_d - saved); pl.t_h = max(0, pl.t_h - saved)
            if pl.checks.get("slide"):
                pl.checks["slide"]["carry_T"] = int(pl.checks["slide"]["carry_T"]) - saved
            pl.checks["sharp_lift_saved"] = int(saved)
        from .approach_pick import skew_carry
        P2, R2, tau = skew_carry(self.ctx.ctrl, pl.p, pl.R)            # carry bell leaning early (FlowParams.skew_carry)
        if tau is not None:
            from ..common.timing import retimed_index as ri
            T0 = pl.T
            pl.p, pl.R, pl.T = P2, R2, len(P2) - 1
            pl.t_d = ri(tau, pl.t_d); pl.t_h = ri(tau, pl.t_h)
            if pl.checks.get("slide"):
                pl.checks["slide"]["carry_T"] = ri(tau, int(pl.checks["slide"]["carry_T"]))
            pl.checks["skew_carry"] = dict(c=float(self.ctx.ctrl.skew_carry), T0=int(T0), T=int(pl.T))
        ng = getattr(self.ctx, "nested_geom", None)
        if ng is not None:                                             # S-06 dedicated grasp: lift along the bowl's axis, level it
            nested_lift(pl, ng, self.ctx.ctrl)
        from .lift_off import apply as _lift_off
        _lift_off(self.ctx, pl)                                        # off a movable support: straight up first (skills/lift_off.py)
        if getattr(self.ctx.ctrl, "stacked_slow_lift", 0.0):          # stacked grasp: slow first lift off a movable support
            from ..primitives.pick_and_place.stacked import slow_lift
            slow_lift(self.ctx, pl)
        if (getattr(self.ctx, "tall_setdown", False) and getattr(self.ctx.ctrl, "tall_contact_v", None) is not None
                and pl.mode == "touch" and not pl.checks.get("slide")):
            contact_first_tail(pl, self.ctx.ctrl, float(getattr(self.ctx, "place_press", self.ctx.ctrl.press)))
        self._through = self._press_through() if getattr(self.ctx.ctrl, "place_through", 0.0) > 0.0 else False
        self.ctx.hand_ref = (self.place.p[-1], self.place.R[-1])
        sl = self.place.checks.get("slide")
        self.place.t_s_shift = int(sl["carry_T"]) if sl else int(self.place.t_d)
        rb = getattr(self.ctx.prm, "rb_place", None)
        if rb is not None and any(rb):                                 # test only (rb_place): the next skill starts at the shifted end
            from ..common import robust
            Q = self.place.p; last = len(Q) - 1
            self._rb_at = int(self.place.t_s_shift)
            if not sl:                                                 # the final descent: from the path's top, the first step
                k_top = int(np.argmax(Q[:, 2]))                        # within 30 mm of the set-down height (t_d is the carry's
                j_desc = next((j for j in range(k_top, last + 1) if Q[j, 2] - Q[-1, 2] < 0.03), last)   # descent for some modes)
                self._rb_at = max(self._rb_at, int(j_desc))
            self.ctx.hand_ref = (Q[-1] + robust.blend(last, self._rb_at, self.ctx.prm.rb_lead) * robust.place_offset(self.ctx.prm),
                                 self.place.R[-1])

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx; c = ctx.ctrl; pl = self.place; end = self.k0 + pl.T
        if getattr(self, "_df_k", None) is not None and len(pl.checks["drop_free"].setdefault("h_seq", [])) < 12:   # drop_free: log the
            h = S.min_clearance(ctx.env.sim, sorted(ctx._held_geoms), sorted(ctx._support_geoms), dmax=0.05)          # release
            pl.checks["drop_free"]["h_seq"].append([int(k - self._df_k), round(1000 * h, 2), round(1000 * float(gap), 2)])
        if getattr(ctx, "hang", None) is not None:
            _hang_clearance(ctx, self, k)
        if self.phase == "place":
            if pl.mode == "touch":
                k_on = self.k0 + 3                                       # a hanging plate's edge stays on the table while it
                if getattr(ctx, "hang", None) is not None:              # is lifted: touches count from the path's top on
                    k_on = self.k0 + int(np.argmax(pl.p[:, 2]))
                if getattr(ctx, "grasp_kind", None) in ("rim_side", "box_side"):   # shelf side grasp: the object may still rest
                    k_on = max(k_on, self.k0 + int(np.argmax(pl.p[:, 2])))         # on the rack / shelf while it comes out
                if ctx.landed_at is None and k > k_on and self._landed():
                    ctx.landed_at = k
                if (getattr(ctx, "tall_setdown", False) and getattr(c, "tall_open_lead", None) is not None and ctx.released_at is None
                        and k - self.k0 >= int(pl.t_d)):
                    self._open_on_approach(k, p, gap)
                    if ctx.released_at is not None:
                        return False
                free = (self._free_due(k, p, gap) if getattr(c, "drop_free_touch", False) and self._df_on()
                        and getattr(ctx, "hang", None) is None and ctx.landed_at is None else False)
                due = (c.touch_open and ctx.landed_at is not None) or free or k >= end + 3
                if due and getattr(c, "hang_hold", 0) > 0 and getattr(ctx, "hang", None) is not None:   # hanging-plate hold
                    self._hold_from = getattr(self, "_hold_from", None) or k
                    due = k >= self._hold_from + int(c.hang_hold)
                if due:
                    self.phase = "release"; ctx.released_at = k; self._gap_rel = gap
                    if free:
                        pl.checks.setdefault("drop_free", {})["fired"] = int(k - self.k0); self._df_k = k
            elif getattr(self, "_through", False):                    # press-through (place_through): release on contact
                if ctx.landed_at is None and k > self.k0 + 3 and self._landed():
                    ctx.landed_at = k
                if ctx.landed_at is not None or k >= end + 5:
                    self.phase = "release"; ctx.released_at = k; self._gap_rel = gap
            else:
                lead = self._release_lead(gap); last = len(pl.p) - 1
                near = getattr(c, "drop_release_near", 0.0)
                due = k >= end - lead or (near > 0 and np.linalg.norm(self._q(min(k - self.k0 + lead, last)) - self._q(last)) < near)
                if "wedge" in pl.checks and getattr(c, "wedge_stall_n", 0) > 0:   # wedge set-down: the hand held up low in the drawer
                    j = min(k - self.k0, last); pp = getattr(self, "_p_prev", None)   # (the bowl on the floor or the panel edge early)
                    stalled = (pp is not None and np.linalg.norm(p - pp) < c.wedge_stall_v and np.linalg.norm(self._q(j) - p) > 0.003
                               and float(self._q(j)[2] - pl.p[-1][2]) < c.wedge_stall_h)
                    self._stall = getattr(self, "_stall", 0) + 1 if stalled else 0
                    self._p_prev = np.array(p, float)
                    if self._stall >= c.wedge_stall_n:              # releases at once (no still run waiting for the plan)
                        self.phase = "release"; ctx.released_at = k; pl.checks["wedge"]["stall_release"] = int(k - self.k0)
                        return False
                ln = int(getattr(c, "shelf_level_stall_n", 0) or 0)
                if ln > 0 and (getattr(ctx, "shelf_info", None) or {}).get("level") and k > self.k0 + int(pl.t_d):   # shelf level pinch:
                    pp = getattr(self, "_lp_prev", None); self._lp_prev = np.array(p, float)                       # a level-held
                    st_ = (pp is not None and np.linalg.norm(p - pp) < c.shelf_level_stall_v                       # object lowered: the
                           and np.linalg.norm(p - self._q(last)) < c.shelf_level_stall_d)                          # plant stalls above
                    self._lstall = getattr(self, "_lstall", 0) + 1 if st_ else 0                                     # the end -> open now
                    if self._lstall >= ln:
                        self.phase = "release"; ctx.released_at = k; pl.checks["level_stall_release"] = int(k - self.k0)
                        return False
                free = self._free_due(k, p, gap) if self._df_on() else False
                if (due and np.linalg.norm(p - self._q(last)) < c.release_window) or free or k >= end + 5:
                    self.phase = "release"; ctx.released_at = k
                    if free and not due:
                        pl.checks.setdefault("drop_free", {})["fired"] = int(k - self.k0); self._df_k = k
        return self.phase == "release" and k >= ctx.released_at + c.release_wait

    def reference(self, k):
        ctx = self.ctx
        Q = self.place.p; QR = self.place.R; j = min(k - self.k0, len(Q) - 1); j1 = min(j + 1, len(Q) - 1)
        if ctx.landed_at is not None:                                # hold the landing pose (do not keep pressing)
            j = j1 = min(ctx.landed_at - self.k0, len(Q) - 1)
        if (self.corr is None and getattr(ctx.ctrl, "land_correct", False) and j >= min(self.place.t_d, len(Q) - 1)
                and "slide" not in self.place.checks and "lay" not in self.place.checks):
            self._correct(j)
        Rj, Rj1 = QR[j], QR[j1]
        if getattr(ctx.ctrl, "moka_h2_relevel", False) and (getattr(ctx, "moka_info", None) or {}).get("kind") == "moka_handle2":
            Rj, Rj1 = self._relevel(j, Rj), self._relevel(j1, Rj1)
        q, q1 = self._q(j), self._q(j1)
        c = ctx.ctrl; ra = ctx.released_at
        kf = getattr(self, "_df_k", None); sv = float(getattr(c, "drop_free_slow_v", 0.0) or 0.0)
        if kf is not None and sv > 0.0:                              # drop_free_slow_v: keep descending slowly through the
            if getattr(self, "_df_z", None) is None:                 # predicted contact while the pads open, at least sv per step
                self._df_z = float(q[2])                             # from the reference at the open command, at most
            zf = self.place.p[-1][2] - c.drop_free_through           # drop_free_through below the plan's end
            q = q.copy(); q1 = q1.copy()
            q[2] = min(q[2], max(zf, self._df_z - sv * (k - kf))); q1[2] = min(q1[2], max(zf, self._df_z - sv * (k + 1 - kf)))
        t0 = None
        if getattr(c, "release_rise", 0.0) > 0 and ra is not None:
            if self.place.mode != "touch":
                if getattr(ctx, "release_pred", None) is not None:
                    t0 = ra + ctx.release_pred + c.release_rise_delay
                    if kf is not None and sv > 0.0:                  # ... and rise only once the pads are predicted free + 2
                        t0 = max(t0, kf + ctx.release_pred + 2)
            elif getattr(c, "release_rise_touch", 0.0) > 0:            # set down: rise once the pads have opened this much more
                if getattr(self, "_free_at", None) is None and ctx.gaps and ctx.gaps[-1] > getattr(self, "_gap_rel", 1.0) + c.release_rise_touch:
                    self._free_at = k
                t0 = getattr(self, "_free_at", None)
        if t0 is not None:                                           # leave the released object (CtrlParams.release_rise)
            from ..common.timing import release_rise
            dz = lambda kk: release_rise(kk - t0, c.release_rise, c.release_rise_v, c.release_rise_ramp)
            q = q + np.array([0.0, 0.0, dz(k)]); q1 = q1 + np.array([0.0, 0.0, dz(k + 1)])
            self.ctx._rise_v = dz(k + 1) - dz(k)
        return q, q1, Rj, Rj1

    def _relevel(self, j, R):
        """moka handle2 (moka_h2_relevel): the pot hangs tilted about the pad line once lifted; from moka_h2_relevel_at steps into
        the carry the hand turns by the pot's measured tilt (at most moka_h2_relevel_max, min-jerk over moka_h2_relevel_ramp
        steps, done before the set-down starts) so the pot is carried and set down level."""
        ctx = self.ctx; c = ctx.ctrl
        if getattr(self, "lev", None) is None:
            if j < c.moka_h2_relevel_at:
                return R
            from ..common.rotation import rodrigues
            _, d = S._raw(ctx.env.sim); zp = d.xmat[ctx._tb].reshape(3, 3)[:, 2]
            ax = np.cross(zp, np.array([0.0, 0.0, 1.0])); n = float(np.linalg.norm(ax))
            ang = float(np.arcsin(np.clip(n, 0.0, 1.0))); ang = min(ang, np.radians(c.moka_h2_relevel_max))
            T = max(1, min(int(c.moka_h2_relevel_ramp), int(self.place.t_d) - int(j)))
            self.lev = (int(j), (ax / n) if n > 1e-9 else np.zeros(3), ang, T)
            ctx.relevel_info = dict(at=int(j), tilt_deg=round(float(np.degrees(ang)), 2), ramp=int(T))
        j0, ax, ang, T = self.lev
        if ang <= 0.0 or j <= j0:
            return R
        from ..common.rotation import rodrigues
        from ..common.timing import mj
        f = float(mj(np.clip((j - j0) / T, 0.0, 1.0)))
        return rodrigues(ax * ang * f) @ R

    def _q(self, j):
        Q = self.place.p
        sh = getattr(self.ctx.ctrl, "place_shift", (0.0, 0.0))
        if sh[0] or sh[1]:                                          # robustness test option: the final approach (from
            from ..common.timing import mj                          # place_shift_lead steps before the set-down / slide)
            t0 = max(0, self.place.t_s_shift - self.ctx.ctrl.place_shift_lead)   # shifted by place_shift (min-jerk blend)
            f = float(mj(np.clip((j - t0) / max(self.ctx.ctrl.place_shift_lead, 1), 0.0, 1.0)))
            Q = Q.copy(); Q[j] = Q[j] + np.r_[np.asarray(sh, float) * f, 0.0]
        rb = getattr(self.ctx.prm, "rb_place", None)
        if rb is not None and any(rb):                              # test only: robustness audit (PlanParams.rb_place), blended in
            from ..common import robust                             # over rb_lead steps before the set-down / slide start
            f = robust.blend(j, self._rb_at, self.ctx.prm.rb_lead)
            Q = Q.copy(); Q[j] = Q[j] + f * robust.place_offset(self.ctx.prm)
        if not self.corr:
            return Q[j]
        from ..common.timing import mj
        jc, dxy = self.corr; T = len(Q) - 1
        f = float(mj(np.clip((j - jc) / max(T - jc, 1), 0.0, 1.0)))
        return Q[j] + np.r_[dxy * f, 0.0]

    def _correct(self, j):
        """Shift the rest of the path (min-jerk blend to the end) so the object's origin, where it sits in the hand now,
        lands on the goal (the destination's current origin for an object destination)."""
        ctx = self.ctx; pl = self.place
        _, d = S._raw(ctx.env.sim)
        goal = np.asarray(pl.obj_goal_xy, float).copy()
        if getattr(ctx, "_dest_b", None) is not None and getattr(ctx, "dest_p0", None) is not None and not getattr(self, "contain", False):
            goal = goal + (d.xpos[ctx._dest_b][:2] - ctx.dest_p0[:2])
        site = ctx._site()[0] if hasattr(ctx, "_site") else None
        if site is None:
            self.corr = False; return
        rel = d.xpos[ctx._tb][:2] - site[:2]                         # object origin relative to the site now
        dxy = (goal - rel) - pl.p[-1][:2]
        n = float(np.linalg.norm(dxy)); cap = ctx.ctrl.land_correct_max
        if n > cap:
            dxy = dxy * cap / n
        self.corr = (int(j), dxy)
        ctx.land_corr_mm = round(1000 * float(np.linalg.norm(dxy)), 1)

    def _open_on_approach(self, k, p, gap):
        """Tall set-down (CtrlParams.tall_open_lead): open once the measured time to contact is within the release lag +
        tall_open_lead steps, so the pads free the object as it meets the support (the hand keeps descending)."""
        ctx = self.ctx; c = ctx.ctrl; pl = self.place
        pz = getattr(self, "_pz_prev", None); self._pz_prev = float(p[2])
        if pz is None:
            return
        zc = float(pl.z_end) + float(getattr(ctx, "place_press", c.press)) + float(getattr(c, "tall_open_dz", 0.0))   # hand height at the planned contact (+ test-only error)
        h = float(p[2]) - zc; v = pz - float(p[2])                          # height above it, measured descent speed (m/step)
        if ctx.landed_at is not None or (v > 1e-4 and h <= c.tall_open_h and h / v <= release_lag(gap, c.release_model or (1.32, 0.108)) + c.tall_open_lead):
            self.phase = "release"; ctx.released_at = k; self._gap_rel = gap
            pl.checks["tall_open"] = dict(k=int(k - self.k0), h_mm=round(1000 * h, 1), v_mm=round(1000 * v, 2), landed=ctx.landed_at is not None)

    def _landed(self) -> bool:
        """Does the held object touch its support-to-be (the destination, or static geometry for a table region)?"""
        ctx = self.ctx
        _, d = S._raw(ctx.env.sim)
        held = ctx._held_geoms
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in held and c.geom2 in ctx._support_geoms) or (c.geom2 in held and c.geom1 in ctx._support_geoms):
                return True
        return False

    def _press_through(self) -> bool:
        """place_through: from the first step of the final descent whose planned rate falls below place_through_v, the
        set-down continues at that rate down to place_through below the planned end (xy / rotation of the plan's tail, then its
        end); returns whether the path was changed."""
        c = self.ctx.ctrl; pl = self.place
        if pl.mode != "drop" or "slide" in pl.checks or "lay" in pl.checks or "wedge" in pl.checks:
            return False
        Q = pl.p; QR = pl.R; z = Q[:, 2]; last = len(Q) - 1; ze = float(z[-1]); v = float(c.place_through_v)
        k_top = int(np.argmax(z))
        j = next((i for i in range(max(k_top, 1), last + 1) if z[i - 1] - z[i] < v and z[i - 1] - z[i] >= 0.0 and z[i] - ze < 0.05), None)
        if j is None:
            return False
        zb = ze - float(c.place_through)
        n = int(np.ceil(max(0.0, z[j - 1] - zb) / v))
        P = [Q[i].copy() for i in range(j)]; Rs = [QR[i].copy() for i in range(j)]
        for i in range(n):
            q = Q[min(j + i, last)].copy(); q[2] = max(zb, z[j - 1] - v * (i + 1)); P.append(q); Rs.append(QR[min(j + i, last)].copy())
        T0 = pl.T
        pl.p = np.array(P); pl.R = np.array(Rs); pl.T = len(pl.p) - 1
        pl.checks["place_through"] = dict(from_step=int(j), T0=int(T0), T=int(pl.T), z_end_mm=round(1000 * (zb - ze), 1), v_mm=round(1000 * v, 1))
        return True

    def _df_on(self) -> bool:
        c = self.ctx.ctrl
        return bool(getattr(c, "drop_free", False)) or getattr(c, "drop_free_h", 0.0) > 0.0

    def _free_due(self, k, p, gap) -> bool:
        """drop_free_h (place margin): is the held object predicted to be within drop_free_h of its support-to-be when the
        fingers let go (measured clearance - descent rate x release lag)? Read-only distance queries (common.scene.min_clearance)."""
        ctx = self.ctx; c = ctx.ctrl; pl = self.place
        if k <= self.k0 + 3 or float(p[2] - pl.p[-1][2]) > c.drop_free_scan:
            self._h_prev = None
            return False
        held = sorted(getattr(ctx, "_held_geoms", ()) or ()); sup = sorted(getattr(ctx, "_support_geoms", ()) or ())
        if not held or not sup:
            return False
        h = S.min_clearance(ctx.env.sim, held, sup, dmax=0.05)
        hp = getattr(self, "_h_prev", None); self._h_prev = h
        if hp is None:
            return False
        v = max(0.0, hp - h)
        lag = release_lag(gap, c.release_model) if c.release_model is not None else 3.0
        ctx.release_pred = float(lag)
        fire = v > 0.0 and h <= c.drop_free_hmax and h - v * lag <= c.drop_free_h
        if fire:
            pl.checks["drop_free"] = dict(h_mm=round(1000 * h, 2), v_mm=round(1000 * v, 2), lag=round(float(lag), 2), at=int(k - self.k0))
        return bool(fire)

    def _release_lead(self, gap: float) -> int:
        c = self.ctx.ctrl
        if c.release_model is None:
            return 3
        lag = release_lag(gap, c.release_model)
        self.ctx.release_pred = float(lag)
        return max(0, int(np.floor(lag)))


_EXEC = "release on touch ('touch') or led by the predicted release lag ('drop'); done when the goal holds or after release_wait"


class LowCarryPlace(PlaceSkill):
    name = "low_carry_place"
    META = dict(
        does="small lift to a near place: vertical lift, circular fillet (R <= 30 mm) into the cruise at the unchanged "
             "height, fillet down into the vertical set-down; one constant speed along the path, <= 6 mm/step in the fillets",
        starts="object held at the grasp pose", ends=_EXEC,
        applies="cruise <= corner_lift (55 mm) over the grasp incl. the variation's extra lift and straight distance <= "
                "corner_dist (15 cm), e.g. a bowl onto the plate next to it",
        variation="extra lift (lift_extra) raises the cruise; speed jitter 0.97-1.03 (pick_and_place)",
        used_by=("pick_and_place",),
    )


class LiftMovePlace(PlaceSkill):
    name = "lift_move_place"
    META = dict(
        does="lift, move and set down on a destination with their own time laws, the move starting as early as the "
             "clearance allows (the corners rounded by the overlap)",
        starts="object held at the grasp pose (or at the end of slide_out)", ends=_EXEC,
        applies="On(obj, X) whenever low_carry_place does not apply",
        variation="route bow (bulge_t / route_bows), extra lift, speed jitter",
        used_by=("pick_and_place",),
    )


class PlaceInto(PlaceSkill):
    name = "place_into"
    META = dict(
        does="carry into a fixture region (drawer) and set down at the spot inside its box that needs the lowest approach",
        starts="object held", ends=_EXEC,
        applies="In(obj, fixture region) with a moving body (drawer); a drawer short of its open threshold is opened first by the "
                "sequence, and such an episode can reach the step budget",
        variation="as lift_move_place",
        used_by=("pick_and_place",),
    )


class LayInto(PlaceSkill):
    name = "lay_into"
    META = dict(
        does="lay a tall held object down into a drawer: lift it upright, move over the drawer while pitching the hand about the "
             "finger axis (the bottom swings to the far end), descend until its lowest point is lay_drop over the floor, release: "
             "it falls over onto its side inside the drawer",
        starts="object held (top grasp)", ends=_EXEC,
        applies="In(obj, drawer region) when the object standing on the floor would have its origin above the region top "
                "(LIBERO-90 KITCHEN_SCENE5 ketchup); every other In(obj, drawer) keeps place_into",
        variation="speed scale", used_by=("pick_and_place",),
    )


def nested_lift(pl, ng, c):
    """S-06 (ctrl.nested_tilt): the carry's first nested_lift_h of rise shifted along the held target's own axis (its lean: the
    nested contacts separate instead of being dragged), faded out over the next nested_lift_h; then the hand turned back about
    the finger axis by nested_unroll x the lean over nested_unroll_steps (the bowl carried level)."""
    import numpy as np
    from ..common.rotation import rodrigues
    from ..common.timing import mj
    P = pl.p.copy(); R = pl.R.copy(); dz = P[:, 2] - P[0, 2]; info = {}
    h = float(c.nested_lift_h)
    if h > 0.0:
        rise = np.maximum.accumulate(dz.clip(0.0))                     # (the carry rises first; monotone for the blend)
        ax = P[0, :2][None, :] + (np.tan(ng["lean"]) * np.minimum(rise, h))[:, None] * np.asarray(ng["tip"])[None, :2]
        w = mj(np.clip((rise - h) / h, 0.0, 1.0))[:, None]           # the path's own horizontal motion only above h, blended in
        P[:, :2] = (1.0 - w) * ax + w * P[:, :2]                       # over the next h (arc carries start sideways at once)
        info["lift_off_mm"] = round(1000 * float(np.tan(ng["lean"]) * h), 1)
        info["xy_dev_mm"] = round(1000 * float(np.abs(P[:, :2] - pl.p[:, :2]).max()), 1)
    if c.nested_unroll > 0.0 and c.nested_unroll_steps > 0:
        j1 = int(np.argmax(dz >= max(h, 0.010))) if np.any(dz >= max(h, 0.010)) else None
        if j1 is not None:
            n = int(c.nested_unroll_steps); ang = -float(c.nested_unroll) * float(ng["lean"])
            s = mj(np.clip((np.arange(len(R)) - j1) / n, 0.0, 1.0))
            a = np.asarray(ng["axis"], float); a = a / np.linalg.norm(a)
            R = np.stack([rodrigues(a * ang * x) @ Rk for x, Rk in zip(s, R)])
            info.update(unroll_deg=round(float(np.degrees(ang)), 1), from_step=j1)
    pl.p, pl.R = P, R
    pl.checks["nested_lift"] = info


def place_factory(ctx, dest: str, contain: bool, pack: bool):
    """Factory entry of the chain: plan the place from a fresh snapshot and return
    the place skill the plan is (place_into for a fixture region, low_carry_place when the planner used the filleted
    corner, else lift_move_place)."""
    def make(k, p, R, gap):
        from ..primitives.pick_and_place.place import plan_place
        pre = getattr(ctx, "pre_place", None)                           # planned and joined by the slide out (slide_out.py)
        if pre is not None:
            ctx.pre_place = None
            return pre
        if (getattr(ctx.ctrl, "mw_handle_place", False) and not contain and not pack   # handle place: a handle-held object
                and (getattr(ctx, "shelf_info", None) or {}).get("handle")):            # (mw_take_handle) to a table region
            from .handle_place import HandlePlace, plan_handle_place
            hp, ctx.handle_place_info = plan_handle_place(ctx, dest, p)
            if hp is not None:
                return HandlePlace(ctx, hp)
            from ..common.infeasible import PlanningInfeasible            # lift_move_place cannot do it either (goal out of reach)
            raise PlanningInfeasible(f"pick_and_place: no handle place pose for {getattr(ctx, 'target', '?')} ({ctx.handle_place_info.get('reason')})",
                                     dict(primitive="pick_and_place", check="handle_place", needs_skill="handle_place",
                                          info={k: v for k, v in ctx.handle_place_info.items() if k in ("cands", "rejected", "start_room", "ik_seen")}))
        pl = _plan_place(ctx, dest, contain, pack, p)
        cls = (LayInto if pl.checks.get("lay") else PlaceInto) if contain else (LowCarryPlace if pl.checks.get("corner_used") else LiftMovePlace)
        return cls(ctx, pl)
    return make


def resolve_destination(env, scene: S.Scene, dest: str):
    """(destination body key or None, object goal xy, landing surface z, kind) of an On destination:
    an object (goal = its body origin, as ObjectState.check_ontop compares origins within 3 cm) or a
    site region (goal = the site centre; contact with the region's parent fixture, or with static
    scene geometry for table regions, is what the predicate checks)."""
    e = getattr(env, "env", env)
    sites = getattr(e, "object_sites_dict", {}) or {}
    m, d = S._raw(env.sim)
    if dest in sites:
        so = sites[dest]; pos = np.array(e.sim.data.get_site_xpos(dest)); parent = getattr(so, "parent_name", None)
        key = S.find_body(scene, parent) if parent else None
        xy = pos[:2]; kind = "region"
    else:
        key = S.find_body(scene, dest)
        import mujoco
        xy = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)][:2].copy(); kind = "object"
    # landing surface: highest geom box of the destination (or, for a table region, of any static body) under the goal point
    cands = []
    for k, B in scene.bodies.items():
        if key is not None and k != key:
            continue
        for i in range(len(B.geoms)):
            cor = B.corners[8 * i: 8 * i + 8]; lo, hi = cor.min(0), cor.max(0)
            if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]:
                cands.append(float(hi[2]))
    if key is None:                                                     # table region: the table (or floor) under the point
        cands = [c for c in cands if c <= (pos[2] + 0.01)] or [scene.support_z]
    surface = max(cands) if cands else scene.support_z
    return key, xy, surface, kind


def _surface_at(scene, key, xy, default):
    """resolve_destination's landing surface rule (highest geom box of body key under xy) at another point."""
    B = scene.bodies[key]; cands = []
    for i in range(len(B.geoms)):
        cor = B.corners[8 * i: 8 * i + 8]; lo, hi = cor.min(0), cor.max(0)
        if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]:
            cands.append(float(hi[2]))
    return max(cands) if cands else default


def _foot_r(B) -> float:
    """Footprint radius of a body for the pass-over test: half its smaller horizontal extent (a moka pot's body, not its
    handle and spout)."""
    return 0.5 * float(np.min(B.hi[:2] - B.lo[:2]))


def _seg_dist(a, b, q) -> float:
    """Horizontal distance of point q from the segment a-b."""
    a, b, q = (np.asarray(x, float)[:2] for x in (a, b, q)); d = b - a
    t = float(np.clip((q - a) @ d / max(float(d @ d), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(q - (a + t * d)))


def _pack_goal(ctx, snap, centre, size, obj0, nxt, c):
    """First object of a pack (several objects onto one region): of the region's diagonal corners (pack_diagonal of
    the half sizes from the centre), the one with the shortest carries such that no carry passes over an object
    standing or placed before it (within both footprint radii + pack_clear). Falls back to the corner toward the
    start. Records ctx.pack_info."""
    import itertools
    corners = [centre + np.array(sg) * size * c.pack_diagonal for sg in itertools.product((-1.0, 1.0), repeat=2)]
    me = snap.bodies[ctx.tkey]; later = [snap.bodies[k] for k in nxt]
    starts = [np.asarray(obj0, float)] + [0.5 * (B.lo[:2] + B.hi[:2]) for B in later]
    radii = [_foot_r(me)] + [_foot_r(B) for B in later]
    best = None
    for assign in itertools.permutations(range(len(corners)), 1 + len(later)):
        goals = [corners[i] for i in assign]; ok = True
        for j in range(len(goals)):                           # object j's carry: clear of the placed (< j) and waiting (> j) ones
            for k in range(len(goals)):
                if k == j:
                    continue
                at = goals[k] if k < j else starts[k]
                if _seg_dist(starts[j], goals[j], at) < radii[j] + radii[k] + c.pack_clear:
                    ok = False
        cost = sum(float(np.linalg.norm(goals[j] - starts[j])) for j in range(len(goals)))
        if ok and (best is None or cost < best[0]):
            best = (cost, goals)
    v = np.asarray(obj0, float) - centre
    fallback = centre + np.where(v >= 0.0, 1.0, -1.0) * size * c.pack_diagonal
    ctx.pack_info = dict(clear=best is not None, goals=[g.tolist() for g in best[1]] if best else None)
    return best[1][0] if best is not None else fallback


def _plan_place(ctx, dest, contain, pack, p):
    from ..primitives.pick_and_place.place import plan_place, setdown_height
    sim = ctx.env.sim; c = ctx.ctrl
    snap = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    if getattr(ctx, "nested", ()):                                  # a carried stack (stack.py): the nested objects are part of the held one
        from ..primitives.pick_and_place.stack import merged
        nk = {S.find_body(snap, n) for n in ctx.nested}
        snap = replace(snap, bodies={**{k: B for k, B in snap.bodies.items() if k not in nk},
                                     ctx.tkey: merged(snap.bodies[ctx.tkey], [snap.bodies[k] for k in nk])})
    if (getattr(c, "moka_h2_place_dz", 0.0) > 0.0 and getattr(ctx, "lean_deg", 0.0)
            and (getattr(ctx, "moka_info", None) or {}).get("kind") == "moka_handle2"):   # leaned hand: offset slices, not a box
        from ..primitives.pick_and_place.moka import offset_parts                         # centred on the site
        snap = replace(snap, gripper=offset_parts(sim, snap, c.moka_h2_place_dz))
    dkey, goal_xy, surface, kind = resolve_destination(ctx.env, snap, dest)
    _, d = S._raw(sim)
    p_end, R_end = ctx.hand_ref
    press = c.press; ctx.region_surface_was = None; table_top = False
    if kind == "region" and dkey is None and not contain and getattr(c, "region_table_top", False):
        tops = [float(B.top) for k, B in snap.bodies.items() if k != ctx.tkey and float(np.max(B.hi[:2] - B.lo[:2])) >= 0.5
                and np.all(B.lo[:2] <= goal_xy) and np.all(goal_xy <= B.hi[:2])]
        if tops and max(tops) > surface:                            # the table top (a table region's site sits below it)
            ctx.region_surface_was = float(surface); surface = max(tops)
            if getattr(c, "region_press", None) is not None:
                press = float(c.region_press)
    dest_geoms = None
    Bh0 = snap.bodies[ctx.tkey]; ext = Bh0.hi - Bh0.lo                  # a rim-held flat object hangs from the pinch (G-06)
    hang_kinds = ("rim", "rim_under") if getattr(c, "hang_rim_under", False) else ("rim",)   # under-rim grasps hang too
    hang = (c.rim_hang_slip if (getattr(ctx, "grasp_kind", None) in hang_kinds and not contain and c.rim_hang_flat > 0
                                and float(ext[2]) < c.rim_hang_flat * float(min(ext[0], ext[1]))) else None)
    ctx.hang = hang
    if hang is not None and getattr(c, "press_hang", None) is not None:
        press = float(c.press_hang)                                      # a hanging object's own set-down depth
    tall = (getattr(c, "tall_setdown_h", 0.0) > 0.0 and hang is None and not contain and float(ext[2]) >= c.tall_setdown_h)
    ctx.tall_setdown = tall                                              # tall set-down (CtrlParams.tall_setdown_h)
    if tall and getattr(c, "tall_press", None) is not None:
        press = float(c.tall_press)
    ctx.place_press = press
    if hang is not None:                                                 # where the origin hangs, relative to the planned grasp
        from ..primitives.pick_and_place.place import hang_corners
        _, o_rel = hang_corners(Bh0.corners - snap.site_pos, hang, (d.xpos[ctx._tb] - snap.site_pos)[None])
        hang_obj_xy = p_end[:2] + o_rel[0, :2]
    fix_split = None
    if (not contain and kind == "region" and dkey is not None and hang is None and c.fixture_dest_split > 0
            and getattr(ctx, "grasp_kind", None) == "rim" and len(snap.bodies[dkey].geoms) > 1
            and snap.bodies[dkey].top - surface > c.fixture_dest_split):    # a fixture region under a taller part of the
        dest_geoms = set(snap.bodies[dkey].geoms)                          # fixture (G-02's stove knob): geom by geom
        fix_split = dict(union_top=round(float(snap.bodies[dkey].top), 4), surface=round(float(surface), 4))
    if (getattr(c, "support_goal", False) and kind == "object" and not contain and dkey is not None and hang is None
            and not getattr(ctx, "nested", ())):                      # stability-aware goal (skills/support.py)
        from .support import support_goal
        m_ = S._raw(sim)[0]
        g_s, s_info = support_goal(m_, d, ctx._tb, ctx.body_id(dkey), ctx.var.get("seed"), c)
        if g_s is not None:
            s_info["surface_at_goal"] = round(float(_surface_at(snap, dkey, g_s, surface)), 4)   # (box rule at the new origin
            s_info["surface"] = round(float(surface), 4); goal_xy = g_s        # point: a rim piece; the footprint lands at the centre)
        ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}), support=s_info)
    if contain:
        goal_xy, surface, dest_geoms = _contain_goal(ctx, dest, snap, dkey, d, p, c)
    elif kind == "region":                                          # objects already in the region (a pot on the burner): set down beside them
        e = inner_env(ctx.env, "object_sites_dict")
        size = np.asarray(e.object_sites_dict[dest].size, float)[:2]
        lo, hi = goal_xy - size, goal_xy + size
        occ = [B for k, B in snap.bodies.items() if k not in (ctx.tkey, dkey) and "table" not in k
               and np.all(0.5 * (B.lo[:2] + B.hi[:2]) > lo) and np.all(0.5 * (B.lo[:2] + B.hi[:2]) < hi)]
        if getattr(c, "region_occ_overlap", False) and dkey is None:    # also raised bodies overlapping it
            _ids = {id(B) for B in occ}
            occ = occ + [B for k, B in snap.bodies.items() if k not in (ctx.tkey, dkey) and "table" not in k and id(B) not in _ids
                         and float(B.hi[2]) > surface + 0.01 and float(B.hi[0] - B.lo[0]) < 0.5 and float(B.hi[1] - B.lo[1]) < 0.5
                         and np.all(B.hi[:2] > lo) and np.all(B.lo[:2] < hi) and not k.startswith(("robot", "gripper", "mount"))]
        free = None
        tt_spot = False
        if ctx.region_surface_was is not None and (occ or hang is not None or pack):   # table top only for an empty region
            surface, press, ctx.region_surface_was = ctx.region_surface_was, c.press, None
        if ctx.region_surface_was is not None:                  # set down on the table top (LIBERO-90 option): a region next to a
            boxes0 = fine_planning_scene(ctx, snap, keep={ctx.tkey})  # taller body (plate, caddy) whose centre admits no touch: the
            obj0 = d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2])        # nearest spot in the region that does (as for an occupied one)
            zr, zt = setdown_height(snap, boxes0, ctx.tkey, "", goal_xy, obj0, surface, p_end, ctx.prm, press=press,
                                    goal_zone=c.goal_zone, dest_margin=c.dest_margin, sag_deg=ctx._sag)
            tt_spot = zr > zt + 1e-6; table_top = not tt_spot
            ctx.dest_info_extra = dict(table_top=dict(was=round(ctx.region_surface_was, 4), centre_touch=not tt_spot))
        if ((not occ or getattr(c, "hang_region_room", False))         # also an occupied one (else
                and dkey is None and hang is not None):        # no box set-down spot: a drop on the plate's edge)
            # hanging object onto an empty table region (G-06): the spot
            free = _hang_goal(ctx, snap, goal_xy, size, hang_obj_xy, p_end, hang, c)   # with the most room
            if getattr(c, "hang_touch_spot", False):           # a spot the plan can set it down on
                from .triage_fail import hang_touch_goal, table_top_under
                s_tt = table_top_under(snap, ctx.tkey, goal_xy)  # (a table region whose site sits below the table top:
                if s_tt is not None and s_tt > surface + 0.01:   # surface 0.0, no touch anywhere, a drop)
                    ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}), hang_surface=dict(was=round(float(surface), 4), top=round(s_tt, 4)))
                    surface = s_tt
                q_t, t_info = hang_touch_goal(ctx, snap, fine_planning_scene(ctx, snap, keep={ctx.tkey}), goal_xy, size, hang_obj_xy,
                                              p_end, hang, surface, press, ctx.prm, c)
                ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}), hang_touch=t_info)
                if q_t is not None:
                    free = q_t
        elif getattr(c, "hang_touch_spot", False) and hang is not None and dkey is not None and not occ:   # set-down:
            from .triage_fail import hang_touch_goal                    # a hanging plate onto a fixture's top region
            M_ = np.asarray(e.sim.data.get_site_xmat(dest), float)[:2, :2]      # world half sizes of a turned site box
            q_t, t_info = hang_touch_goal(ctx, snap, fine_planning_scene(ctx, snap, keep={ctx.tkey, dkey}), goal_xy, np.abs(M_).T @ size,
                                          hang_obj_xy, p_end, hang, surface, press, ctx.prm, c, dest_key=dkey)   # (instead of a drop)
            ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}), hang_touch=t_info)
            if q_t is not None:
                free = q_t
        elif occ or tt_spot:                                               # the free spot where the planner itself can set the object down
            boxes0 = fine_planning_scene(ctx, snap, keep={ctx.tkey} | ({dkey} if dkey else set()))
            obj0 = d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2])
            a_, b_ = lo + c.region_inset * size, hi - c.region_inset * size
            cands = sorted([np.array([x, y]) for x in np.linspace(a_[0], b_[0], 9) for y in np.linspace(a_[1], b_[1], 9)],
                           key=lambda q: float(np.linalg.norm(q - goal_xy)))
            ctx._off_occ = None
            if getattr(c, "region_off_occupants", False) and occ and dkey is None:   # a table
                from .triage_fail import off_occupants                        # region's spot must rest on the table, not on an
                cands = off_occupants(cands, snap, ctx.tkey, occ, obj0, d.xpos[ctx._tb][:2], c.region_margin)   # occupant
                ctx._off_occ = cands if getattr(cands, "off", False) else None
            if pack and c.pack_order:                           # a later object of a pack: first the spots whose carry passes
                r_o = _foot_r(snap.bodies[ctx.tkey])            # over none of the placed objects (stable: nearest the centre)
                over = lambda q: any(_seg_dist(obj0, q, 0.5 * (B.lo[:2] + B.hi[:2])) < r_o + _foot_r(B) + c.pack_clear for B in occ)
                cands = [q for q in cands if not over(q)] + [q for q in cands if over(q)]
            for level in ((1.0,) if tt_spot else c.margin_levels):   # shrink the margins only when no spot admits a set-down
                prm_l = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, tr_margin_z=ctx.prm.tr_margin_z * level)
                for q in cands:
                    zr, zt = setdown_height(snap, boxes0, ctx.tkey, dkey or "", q, obj0, surface, p_end, prm_l, press=press,
                                            goal_zone=c.goal_zone, dest_margin=c.dest_margin, sag_deg=ctx._sag)
                    if zr <= zt + 1e-6:
                        free = q; ctx.place_margin_level = level; break
                if free is not None:
                    break
            if free is None and tt_spot:                        # no touch spot in the region: the centre and the region's surface
                ctx.dest_info_extra["table_top"]["spot"] = None    # (the drop; N-38)
                surface, press = ctx.region_surface_was, c.press
            elif tt_spot:
                table_top = True
            elif free is None:                                  # nowhere to set it down: the most open spot (drop)
                Bh = snap.bodies[ctx.tkey]
                free = free_point(a_, b_, occ, 0.5 * float(np.min(Bh.hi[:2] - Bh.lo[:2])), margin=c.region_margin, shrink=0.0)
                if getattr(c, "region_off_occupants", False) and dkey is None and getattr(ctx, "_off_occ", None):   # the
                    free = ctx._off_occ[0]                      # drop spot off the occupants too
        if (free is None and not pack and not occ and dkey is not None and hang is None and dest in c.near_sites
                and getattr(ctx, "grasp_kind", None) in c.near_grasps):     # a fixture's site (G-05): nearest the start
            free = _near_goal(ctx, e, dest, snap, dkey, d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2]), c)
        if free is None and pack:                               # first of several: the half of the region nearest the object
            v = d.xpos[ctx._tb][:2] - goal_xy; n = float(np.linalg.norm(v))
            nxt = [S.find_body(snap, t) for t in getattr(ctx, "pack_next", ())] if c.pack_order else []
            if c.pack_diagonal > 0.0 and nxt:                       # order-aware: the corner that keeps the carries clear
                free = _pack_goal(ctx, snap, goal_xy, size, d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2]), nxt, c)
            elif c.pack_diagonal > 0.0:                             # on the region's diagonal toward the start: equal edge
                sg = np.where(v >= 0.0, 1.0, -1.0)                  # margins, the most room for the next object (L-L-09)
                free = goal_xy + sg * size * c.pack_diagonal
            else:
                free = goal_xy + (v / n if n > 1e-6 else np.zeros(2)) * c.pack_offset * float(np.min(size))
            ctx.dest_info_extra = dict(pack=True, free_goal=free.tolist(), **({"order": ctx.pack_info} if getattr(ctx, "pack_info", None) else {}))
        elif free is not None:
            ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}) if (hang is not None or not occ) else {}, occupants=len(occ), free_goal=free.tolist())
            if tt_spot:
                ctx.dest_info_extra["table_top"]["spot"] = free.tolist()
        if free is not None:
            goal_xy = free
    # the destination stays one body (plate, bowl) except a fixture region: a drawer is checked geom by geom
    boxes = fine_planning_scene(ctx, snap, keep={ctx.tkey} | ({dkey} if (dkey and not contain and fix_split is None) else set()))
    ctx.dest_info = dict(key=dkey, goal_xy=np.asarray(goal_xy).tolist(), surface_z=surface, kind=kind, **getattr(ctx, "dest_info_extra", {}))
    if fix_split is not None:
        ctx.dest_info["fixture_split"] = fix_split
    ctx.dest_key = dkey
    obj_xy = d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2])                  # object origin relative to the planned grasp pose
    if hang is not None:
        obj_xy = hang_obj_xy
    prm = ctx.prm if (ctx.grasp_kind != "rim" or c.rim_carry_axis_speed) else replace(ctx.prm, axis_speed=False)
    if getattr(ctx, "tall_setdown", False) and getattr(c, "tall_vertical_h", 0.0) > 0.0:
        prm = replace(prm, setdown_h1_min=float(c.tall_vertical_h))     # profile place ends in a vertical set-down this long
    if table_top and getattr(c, "region_setdown_blend", 0.0) > 0:  # the table-top set-down: a long descent blended into the move
        prm = replace(prm, setdown_blend=float(c.region_setdown_blend))
    prm_full = prm                                                  # the slide plans with the full margins
    if ctx.place_margin_level < 1.0:
        prm = replace(prm, margin_xy=prm.margin_xy * ctx.place_margin_level, tr_margin_z=prm.tr_margin_z * ctx.place_margin_level)
    pl = None
    if contain and c.lay_tall:                                      # a tall object that cannot stand in the region (its origin
        from ..primitives.pick_and_place.lay import plan_lay        # would stay above the region top): laid down (LIBERO-90 N-33);
        pl = plan_lay(ctx, dest, snap, d, p, c)                     # None for anything that stands (every four-suite drawer task)
    from_pp = pl is None                                            # the ordinary or slide plan (not a lay)
    if pl is None and contain and c.contain_mode == "wedge":        # set it down in the drawer, pushing it open as needed
        pl = _wedge_plan(ctx, dest, snap, d, p, c, prm_full, boxes)
        ctx.dest_info["wedge"] = dict(getattr(ctx, "wedge_info", {}), used=pl is not None)
        if pl is not None:
            ctx.place_margin_level = 1.0
        else:                                                       # no wedge plan: the mode 'auto' chose
            c = ctx.ctrl = replace(c, contain_mode=c.wedge_fallback)
    if pl is None and contain and c.contain_mode == "slide":        # screw the object into the drawer (3-D checked slide)
        lvl = ctx.place_margin_level; ctx.place_margin_level = 1.0
        pl = _slide_plan(ctx, dest, snap, d, p, c, prm_full, boxes)
        if pl is None:
            ctx.place_margin_level = lvl                            # no slide: the drop fallback with its own margins
        ctx.dest_info["slide"] = pl is not None; ctx.dest_info["slide_search"] = dict(getattr(ctx, "slide_info", {}))
    req3 = None
    if contain and getattr(ctx, "contain3d", None) is not None:      # the drop spot was chosen in 3-D: the place plan too
        req3 = ctx.contain3d; ctx.contain3d = None
    if getattr(ctx, "grasp_kind", None) == "rim_drawer" and getattr(c, "drawer_carry", False) and not contain:
        from ..primitives.pick_and_place.drawer import carry_requirement   # lifted out of an open drawer (S-05): the drawer's
        req3 = carry_requirement(ctx, snap, boxes, ctx.tkey, c.start_zone, ctx._sag, c)   # fixture checked in 3-D, not as columns
    if pl is None:
        pl = plan_place(snap, boxes, ctx.tkey, dkey or "", goal_xy, obj_xy, surface, p_end, R_end,
                        prm, ctx.var, press=press, start_zone=c.start_zone, goal_zone=c.goal_zone, dest_margin=c.dest_margin,
                        sag_deg=ctx._sag, route_bows=c.route_bows, route_gain=c.route_gain, route_gain_scaled=getattr(c, "route_gain_scaled", False),
                        dest_geoms=dest_geoms, margins=(c.support_margin_z, None if contain else c.dest_near_margin),
                        path=c.place_path, corner_radius=c.corner_radius, corner_sag=ctx._corner_sag,
                        corner_lift=c.corner_lift, corner_dist=c.corner_dist, corner_an=c.corner_an,
                        corner_flat_extra=c.corner_flat_extra, hang=hang, lift_raises=getattr(c, "place_lift_raises", ()),
                        raise_cost=getattr(c, "place_raise_cost", 2.0),
                        raise_after=getattr(c, "place_raise_after", 5),
                        profile_an=getattr(c, "profile_an", 0.0012), profile_flat_extra=getattr(c, "profile_flat_extra", 10),
                        lmove_raises=tuple(getattr(c, "lmove_raises", ()) or ()), profile_apex=getattr(c, "profile_apex", 0.0),
                        profile_resample=(getattr(c, "profile_resample", 0.0) if float(ext[2]) >= getattr(c, "profile_resample_h", 0.0) else 0.0),
                        route_prefer=getattr(c, "route_prefer", None), **({"req3": req3} if req3 is not None else {}))
        if req3 is not None and c.drawer_curve:                     # ... and one curve out of it to the destination
            from ..primitives.pick_and_place.drawer import carry_curve
            pl2, ctx.drawer_curve_info = carry_curve(pl, prm, c, ctx.var)
            if pl2 is not None:
                pl = pl2
    if contain and pl is not None and from_pp and getattr(c, "drawer_turn", False):   # drawer turn: the wrist turned
        from ..primitives.pick_and_place.drawer_turn import turned_place           # in the carry so the hand comes down lower
        flat = (getattr(ctx, "grasp_kind", None) in ("rim", "rim_under") and c.rim_hang_flat > 0
                and float(ext[2]) < c.rim_hang_flat * float(min(ext[0], ext[1])))
        pl2, t_info = turned_place(ctx, pl, snap, dest, c, c.rim_hang_slip if (flat and c.drawer_turn_hang) else None)
        ctx.dest_info["drawer_turn"] = t_info
        if pl2 is not None:
            pl = pl2
    if (not contain and pl is not None and from_pp and getattr(c, "shelf_level_setdown", False)
            and (getattr(ctx, "shelf_info", None) or {}).get("level")):   # shelf level pinch: after it, the wrist
        from ..primitives.pick_and_place.level_setdown import level_setdown   # turned about the vertical in the carry, a low release
        pl2, sd_info = level_setdown(ctx, pl, snap, c)
        ctx.dest_info["level_setdown"] = sd_info
        if pl2 is not None:
            pl = pl2
    if contain and pl is not None and from_pp and getattr(c, "plateins", False):    # plate insert: a plate carried
        from ..primitives.pick_and_place.plateins import tilted_insert              # tilted, slid in under the overhang
        pl2, ctx.dest_info["plateins"] = tilted_insert(ctx, pl, snap, dest, c)
        if pl2 is not None:
            pl = pl2
            if c.plateins_release_near > 0.0:                                       # released while still moving in
                c = ctx.ctrl = replace(c, drop_release_near=float(c.plateins_release_near))
    if contain and pl is not None and float(getattr(c, "drawer_drop_max", 0.0) or 0.0) > 0.0:   # drawer_drop_max: lower,
        hb = (pl.checks or {}).get("held_bottom_dz")                                # then release (no high drops into drawers)
        if hb is not None:
            drop = float(pl.z_end) + float(hb) - float(pl.surface_z)
            ctx.dest_info["drawer_drop"] = dict(drop_mm=round(1000 * drop, 1), max_mm=round(1000 * float(c.drawer_drop_max), 1), mode=pl.mode)
            if pl.mode == "drop" and drop > float(c.drawer_drop_max):
                from ..common.infeasible import PlanningInfeasible
                raise PlanningInfeasible(
                    f"pick_and_place: drop {1000 * drop:.0f} mm into {dest} > drawer_drop_max",
                    dict(primitive="pick_and_place", check="drawer_drop_max", target=ctx.tkey, dest=dest, drop_mm=round(1000 * drop, 1),
                         drawer_turn=ctx.dest_info.get("drawer_turn"), depends_on=dict(drawer_drop_max=float(c.drawer_drop_max))))
    if hang is not None:
        _lift_away(ctx, pl, snap, c)
    elif from_pp and pl is not None and getattr(c, "lift_clear", False):
        _lift_clear(ctx, pl, snap, d, c)
    ctx.pl_scene = snap
    ctx._dest_b = ctx.body_id(dkey) if dkey else None
    ctx.dest_p0 = d.xpos[ctx._dest_b].copy() if dkey else None
    ctx._held_geoms = set(snap.bodies[ctx.tkey].geoms)
    if dest_geoms:
        ctx._support_geoms = set(dest_geoms)
    elif dkey is not None:
        ctx._support_geoms = set(snap.bodies[dkey].geoms)
    else:                                                           # table region: static scene geometry (LIBERO's On test for a table region needs contact with it)
        e = getattr(ctx.env, "env", ctx.env)
        objects = {S.find_body(snap, n) for n in getattr(e, "objects_dict", {})}
        ctx._support_geoms = {g for k2, B in snap.bodies.items() if k2 not in objects for g in B.geoms}
    return pl


def _hang_clearance(ctx, skill, k):
    """Measured clearance (collision geoms, mj_geomDistance) between the hanging held object and every other movable
    object, per step (read-only), its minimum kept in ctx.hang_clear by phase: 'lift' (until the reference is 60 %
    up), 'carry', 'setdown'; 'after' = the smaller of the last two."""
    import mujoco
    m, d = S._raw(ctx.env.sim)
    if getattr(skill, "_hc_geoms", None) is None:
        e = inner_env(ctx.env, "objects_dict")
        def geoms(root):
            b0 = ctx.body_id(root); out = []
            for g in range(m.ngeom):
                x = int(m.geom_bodyid[g])
                while x not in (0, b0):
                    x = int(m.body_parentid[x])
                if x == b0 and (m.geom_contype[g] or m.geom_conaffinity[g]):
                    out.append(g)
            return out
        def key(n):
            try:
                return S.find_body(ctx.pl_scene, n)
            except KeyError:
                return None
        keys = {n: key(n) for n in getattr(e, "objects_dict", {})}
        skip = (ctx.tkey, getattr(ctx, "dest_key", None)) if getattr(ctx.ctrl, "hang_clear_skip_dest", False) else (ctx.tkey,)
        skill._hc_geoms = (geoms(ctx.tkey), {n: geoms(kk) for n, kk in keys.items() if kk is not None and kk not in skip})
        # (hang_clear_skip_dest: the destination object the plate is set down on is not a neighbour)
        z = skill.place.p[:, 2]; skill._hc_split = skill.k0 + int(np.argmax(z >= z[0] + 0.6 * (z.max() - z[0])))
        hi = np.nonzero(z >= z.max() - 0.005)[0]; skill._hc_down = skill.k0 + (int(hi[-1]) if len(hi) else len(z) - 1)
        ctx.hang_clear = dict(lift_mm=None, lift_obj=None, carry_mm=None, carry_obj=None, setdown_mm=None, setdown_obj=None,
                              after_mm=None, ok=True)
    held, others = skill._hc_geoms
    best, who = 0.2, None; fr = np.zeros(6)
    con = {(int(d.contact[i].geom1), int(d.contact[i].geom2)) for i in range(d.ncon)}
    for n, gs in others.items():
        for a in held:
            for b in gs:
                dd = mujoco.mj_geomDistance(m, d, a, b, 0.2, fr)
                if dd == 0.0 and (a, b) not in con and (b, a) not in con:     # spurious exact zero
                    continue
                if dd < best:
                    best, who = float(dd), n
    hc = ctx.hang_clear; key = "lift" if k < skill._hc_split else ("carry" if k < skill._hc_down else "setdown")
    if who is not None and (hc[key + "_mm"] is None or 1000 * best < hc[key + "_mm"]):
        hc[key + "_mm"] = round(1000 * best, 1); hc[key + "_obj"] = who
    after = [hc[x] for x in ("carry_mm", "setdown_mm") if hc[x] is not None]
    hc["after_mm"] = min(after) if after else None
    hc["ok"] = hc["after_mm"] is None or hc["after_mm"] >= 1000 * ctx.ctrl.rim_hang_clear_min


def _rect_box_dist(C, lo, hi) -> float:
    """Horizontal distance between a convex polygon C (4, 2) and the axis-aligned box [lo, hi] (negative: overlap depth)."""
    B = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    sep = -np.inf
    for P in (C, B):                                             # separating axes: the edge normals of both
        for k in range(4):
            e = P[(k + 1) % 4] - P[k]; nrm = np.array([-e[1], e[0]]) / max(float(np.linalg.norm(e)), 1e-12)
            a, b = C @ nrm, B @ nrm
            sep = max(sep, float(max(b.min() - a.max(), a.min() - b.max())))
    if sep < 0.0:
        return sep
    def seg(p, a, b):
        t = np.clip(float((p - a) @ (b - a)) / max(float((b - a) @ (b - a)), 1e-12), 0.0, 1.0)
        return float(np.linalg.norm(p - (a + t * (b - a))))
    return min(min(seg(p, Q[k], Q[(k + 1) % 4]) for k in range(4)) for P, Q in ((C, B), (B, C)) for p in P)


def _hang_goal(ctx, snap, centre, size, obj0, p_end, hang, c):
    """Landing spot of a hanging (rim-held flat) object on an empty table region. Candidates: the region's box
    rim_hang_inset inside its edges; the hanging footprint (place.held_box with hang) at each and its horizontal
    distance to every other body's box. Takes the candidate nearest the centre among those with >= rim_hang_clear,
    else the one with the most room."""
    from ..primitives.pick_and_place.place import held_box
    hb = held_box(snap, ctx.tkey, snap.site_pos, hang=hang)
    u = snap.finger_axis[:2] / max(float(np.linalg.norm(snap.finger_axis[:2])), 1e-12); w = np.array([-u[1], u[0]])
    others = [B for k, B in snap.bodies.items() if k != ctx.tkey and float(np.max(B.hi[:2] - B.lo[:2])) < 0.5]
    a_, b_ = centre - size + c.rim_hang_inset, centre + size - c.rim_hang_inset
    rows = []
    for x in np.linspace(a_[0], b_[0], 17):
        for y in np.linspace(a_[1], b_[1], 17):
            q = np.array([x, y]); g = p_end[:2] + (q - obj0); m = g + hb.du * u + hb.dw * w
            C = np.array([m + su * hb.eu * u + sw * hb.ew * w for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            clr = min((_rect_box_dist(C, B.lo[:2], B.hi[:2]) for B in others), default=1.0)
            rows.append((q, clr, float(np.linalg.norm(q - centre))))
    ok = [r for r in rows if r[1] >= c.rim_hang_clear]
    q, clr, _ = min(ok, key=lambda r: r[2]) if ok else max(rows, key=lambda r: r[1])
    at_c = min(rows, key=lambda r: r[2])[1]
    ctx.dest_info_extra = dict(hang_clear_mm=round(1000 * clr, 1), hang_clear_centre_mm=round(1000 * at_c, 1),
                               hang_clear_max_mm=round(1000 * max(r[1] for r in rows), 1))
    return q


def _near_goal(ctx, e, dest, snap, dkey, obj0, c):
    """Landing spot on a fixture's site region nearest the object's start: the origin near_inset inside the site box
    and the held object's footprint near_edge inside the destination body's top box. Both are boxes in the site's
    axes, so the spot is the start clamped into their intersection (the centre when it is empty)."""
    sp = np.asarray(e.sim.data.get_site_xpos(dest), float)[:2]; M = np.asarray(e.sim.data.get_site_xmat(dest), float)[:2, :2]
    hw = np.abs(M).T @ np.asarray(e.object_sites_dict[dest].size, float)[:2]        # world half sizes of the site box
    Bh, Bd = snap.bodies[ctx.tkey], snap.bodies[dkey]; r = 0.5 * (Bh.hi[:2] - Bh.lo[:2])
    lo = np.maximum(sp - hw + c.near_inset, Bd.lo[:2] + r + c.near_edge)
    hi = np.minimum(sp + hw - c.near_inset, Bd.hi[:2] - r - c.near_edge)
    q = np.where(lo <= hi, np.clip(np.asarray(obj0, float), lo, hi), sp)
    ctx.dest_info_extra = dict(near=dict(site=np.round(sp, 4).tolist(), lo=np.round(lo, 4).tolist(), hi=np.round(hi, 4).tolist(),
                                         start=np.round(obj0, 4).tolist(), goal=np.round(q, 4).tolist()))
    return q


def _lift_away(ctx, pl, snap, c):
    """A hanging (rim-held flat) object with a taller neighbour within rim_hang_near of its box is slid away from it
    by rim_hang_away while it still rests on the table (min-jerk over rim_hang_away_T steps); the shift is blended
    back out between the moment the hand is 60 % up and the end of the cruise."""
    Bh = snap.bodies[ctx.tkey]; ch = 0.5 * (Bh.lo[:2] + Bh.hi[:2]); v = np.zeros(2); near = []
    for k, B in snap.bodies.items():
        if k == ctx.tkey or float(np.max(B.hi[:2] - B.lo[:2])) >= 0.5 or B.top <= Bh.top:
            continue
        gap = float(np.max(np.r_[B.lo[:2] - Bh.hi[:2], Bh.lo[:2] - B.hi[:2]]))
        if gap < c.rim_hang_near:
            u = ch - 0.5 * (B.lo[:2] + B.hi[:2]); v += u / max(float(np.linalg.norm(u)), 1e-9); near.append(k)
    if not near or float(np.linalg.norm(v)) < 1e-9:
        return
    from ..common.timing import mj
    D = c.rim_hang_away * v / float(np.linalg.norm(v))
    z = pl.p[:, 2]; z0, zt = float(z[0]), float(z.max()); n = len(z); j = np.arange(n, dtype=float)
    jp = int(np.argmax(z >= z0 + 0.6 * (zt - z0))); hi = np.nonzero(z >= zt - 0.005)[0]; jd = int(hi[-1]) if len(hi) else n - 1
    if jd <= jp:
        jd = n - 1
    f = np.array([float(mj(x)) for x in np.clip(j / max(c.rim_hang_away_T, 1), 0, 1)]) \
        - np.array([float(mj(x)) for x in np.clip((j - jp) / max(jd - jp, 1), 0, 1)])
    pl.p = pl.p.copy(); pl.p[:, :2] += np.outer(f, D)
    pl.checks["lift_away"] = dict(near=near, d=np.round(D, 4).tolist(), blend_out=[jp, jd])


def _lift_clear(ctx, pl, snap, d, c):
    """lift_clear: the place path moves the hand and the held object rigidly; with the oriented boxes of the geoms
    (_OBBClear) a pair apart by lift_clear_margin at the grasp must stay so apart and a closer pair must not meet.
    When the planned path breaks this for a geom of a movable object, the path is shifted horizontally away from
    those geoms (shift s complete when the hand has risen lift_clear_slope * s) and the shift is blended back out
    once the held object's bottom is lift_clear_above over them. The smallest shift that keeps every pair is taken;
    none: the plan is kept."""
    import mujoco
    from ..common.timing import mj
    m, _ = S._raw(ctx.env.sim)
    held = list(snap.bodies[ctx.tkey].geoms)
    bname = lambda g: S._name(m, 1, int(m.geom_bodyid[g]))
    hand = [g for g in range(m.ngeom) if S.is_collision(m, g) and (bname(g).startswith("gripper0") or bname(g) in ("robot0_link7", "robot0_right_hand"))]
    mov = hand + held
    lo0 = min(float(S.geom_world_box(m, d, g)[:, 2].min()) for g in held)
    Hc = np.mean([d.geom_xpos[g] for g in held], 0)
    obst = [g for g in range(m.ngeom) if S.is_collision(m, g) and g not in held and g not in hand
            and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and not S.robot_geom(S._name(m, mujoco.mjtObj.mjOBJ_GEOM, g)) and not S.robot_geom(bname(g))]
    P0 = pl.p[0].copy(); D = pl.p - P0; n = len(D)
    R = float(np.max(np.abs(D[:, :2]))) + 0.1                          # geoms the path can reach
    obst = [g for g in obst if np.all(np.abs(d.geom_xpos[g][:2] - Hc[:2]) < R + float(np.max(m.geom_rbound[g])))]
    if not obst:
        return
    BX = _OBBClear([_obb(m, d, g) for g in mov], [_obb(m, d, g) for g in obst])

    def sep(delta, mg):                                                # (n_moving, n_fixed) separated by mg
        dd = BX.d0 - BX.L @ np.asarray(delta, float)
        return np.any((np.abs(dd) > BX.r + mg) & BX.ok, axis=2)
    s_mg, s_0 = sep(np.zeros(3), c.lift_clear_margin), sep(np.zeros(3), 0.0)
    need = np.where(s_mg, c.lift_clear_margin, 0.0); chk = s_0         # per pair: keep the margin, or do not meet

    def bad(Dp, j1):                                                   # pairs broken anywhere on Dp[:j1]
        B = np.zeros_like(chk)
        for j in range(1, j1):
            dd = BX.d0 - BX.L @ Dp[j]
            ok = np.any((np.abs(dd) > BX.r + need[..., None]) & BX.ok, axis=2)
            B |= chk & ~ok
        return B
    z = D[:, 2]; zt = float(z.max()); hi = np.nonzero(z >= zt - 0.005)[0]; jd = int(hi[-1]) if len(hi) else n - 1
    def free(g):                                                       # a geom of a movable object (a body with a free joint)
        b = int(m.geom_bodyid[g])
        while b > 0:
            if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
                return True
            b = int(m.body_parentid[b])
        return False
    fr = np.array([free(g) for g in obst])
    B0 = bad(D, jd + 1)
    T0 = B0 & fr[None, :]                                              # pairs to fix: the lift hits a movable object
    if not T0.any():
        return
    hitf = sorted(set(np.nonzero(T0)[1].tolist()))
    info = dict(hit=[S._name(m, mujoco.mjtObj.mjOBJ_GEOM, obst[k]) for k in hitf])
    top = max(float(S.geom_world_box(m, d, obst[k])[:, 2].max()) for k in hitf)
    v = np.zeros(2)
    for k in hitf:
        u = Hc[:2] - d.geom_xpos[obst[k]][:2]; v += u / max(float(np.linalg.norm(u)), 1e-9)
    if float(np.linalg.norm(v)) < 1e-9:
        pl.checks["lift_clear"] = dict(info, ok=False, why="no direction"); return
    v /= float(np.linalg.norm(v)); j = np.arange(n, dtype=float); zr = np.maximum.accumulate(z)   # the rise so far (no undo on the way down)
    up = np.nonzero(lo0 + z >= top + c.lift_clear_above)[0]
    jp = int(up[0]) if len(up) else -1
    if jp < 0 or jp >= jd:
        pl.checks["lift_clear"] = dict(info, ok=False, why="no room to blend out"); return
    for s in c.lift_clear_shifts:
        for t in c.lift_clear_turns:
            a = np.radians(t); w = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ v
            H = max(c.lift_clear_slope * s, 1e-4)
            f = 1.0 - (1.0 - np.clip(zr / H, 0, 1)) ** 3 - mj(np.clip((j - jp) / max(jd - jp, 1), 0, 1))   # leads the rise (3:1 at its start)
            Dp = D.copy(); Dp[:, :2] += np.outer(f, s * w)
            if not (bad(Dp, jd + 1) & ~(B0 & ~fr[None, :])).any():     # fixes them, breaks nothing the plan kept
                pl.p = P0 + Dp
                pl.checks["lift_clear"] = dict(info, ok=True, shift=round(float(s), 4), turn=t, d=np.round(s * w, 4).tolist(), blend_out=[jp, jd])
                return
    pl.checks["lift_clear"] = dict(info, ok=False, why="no shift")


def _contain_goal(ctx, dest, snap, dkey, d, p, c):
    """In(obj, fixture region): (object goal xy, landing surface, the moving body's geoms). The region is LIBERO's
    in_box (site position +- |R size|, floor 1 cm lower); candidate points inside it (1 cm in) are tried from its
    centre outward and the first where the planner can set the object down (only the drawer's own geoms exempt,
    the cabinet frame an obstacle) is taken."""
    import mujoco
    from ..primitives.pick_and_place.place import setdown_height
    e = inner_env(ctx.env, "object_sites_dict")
    so = e.object_sites_dict[dest]; m, _ = S._raw(ctx.env.sim)
    pos = np.array(e.sim.data.get_site_xpos(dest)); mat = np.array(e.sim.data.get_site_xmat(dest)).reshape(3, 3)
    half = np.abs(mat @ np.asarray(so.size, float)); lb, ub = pos - half, pos + half; lb[2] -= 0.01
    geoms = set()
    for jn in getattr(so, "joints", []) or []:
        b = int(m.jnt_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        geoms |= {g for g in range(m.ngeom) if m.geom_bodyid[g] == b and S.is_collision(m, g)}
    boxes0 = fine_planning_scene(ctx, snap, keep={ctx.tkey})
    p_end = ctx.hand_ref[0]
    obj0 = d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2])
    a_, b_ = lb[:2] + 0.01, ub[:2] - 0.01
    across = None
    if c.contain_inset > 0:
        from .scenes import drawer_frame
        fr = drawer_frame(ctx.env, dest); across = fr[4] if fr is not None else None
    if across is not None:                                      # contain_inset: the goal away from the drawer's side walls
        half_x = float(np.abs(across) @ half[:2]); lim = max(half_x - c.contain_inset, 0.0)
    inside = (lambda q: True) if across is None else (lambda q: abs(float((q - pos[:2]) @ across)) <= lim + 1e-9)

    def grid(nx, ny):
        return sorted([q for q in (np.array([x, y]) for x in np.linspace(a_[0], b_[0], nx) for y in np.linspace(a_[1], b_[1], ny)) if inside(q)],
                      key=lambda q: float(np.linalg.norm(q - pos[:2])))

    def surface_at(q):
        tops = [float(B.hi[2]) for k, B in boxes0.bodies.items() if set(B.geoms) & geoms and B.lo[0] <= q[0] <= B.hi[0] and B.lo[1] <= q[1] <= B.hi[1]]
        return max(tops) if tops else float(lb[2] + 0.01)
    ring = [np.array([np.cos(a), np.sin(a)]) * (c.goal_zone + 0.01) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    sag = ctx._sag

    def sd(q, prm_l, zone=c.goal_zone):
        return setdown_height(snap, boxes0, ctx.tkey, dkey or "", q, obj0, surface_at(q), p_end, prm_l, press=c.press, goal_zone=zone,
                              dest_margin=c.dest_margin, sag_deg=sag, dest_geoms=geoms or None)
    # passes: the full margins on the 7 x 9 grid, then the finer grid with shrinking margins (no spot admits a set-down)
    passes = [(1.0, grid(7, 9))] + [(lv, grid(*c.contain_grid)) for lv in (c.contain_margin_levels if c.contain_low_drop else ())[1:]]
    if c.contain_reach > 0:                                     # contain_reach: after the full-margin touch pass, spots where In holds
        passes.insert(1, ("reach", grid(*c.contain_grid)))     # during the descent (the origin below the region top)
    o_dz = float(d.xpos[ctx._tb][2] - snap.site_pos[2])         # the object's origin relative to the grip site
    chosen = None
    for level, cands in passes:                                 # admissible set-down spots; among them the one whose
        reach = level == "reach"; level = 1.0 if reach else level
        prm_l = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, tr_margin_z=ctx.prm.tr_margin_z * level)
        for q in cands:                                         # surroundings need the lowest approach (away from the frame)
            zr, zt = sd(q, prm_l)
            if zr > zt + 1e-6 and not (reach and zr + o_dz <= ub[2] - c.contain_reach):
                continue
            around = max(sd(q + v, prm_l, 0.0)[0] for v in ring)
            score = around + 0.2 * float(np.linalg.norm(q - pos[:2]))
            if chosen is None or score < chosen[2]:
                chosen = (q, surface_at(q), score)
        if chosen is not None:
            if level < 1.0:
                ctx.place_margin_level = level; ctx.dest_info_extra = dict(contain_margin_level=level)
            if reach:
                ctx.dest_info_extra = dict(contain_reach=True, origin_low_mm=round(1000 * (sd(chosen[0], prm_l)[0] + o_dz - ub[2]), 1))
            break
    if chosen is not None:
        chosen = chosen[:2]
    elif c.contain_low_drop:
        # the lowest drop (full margins) that lands the held object's bottom footprint (its geoms within 1 cm of its lowest
        # point, around its origin) inside the region (L-04: a bottom over the drawer's front wall tips the bowl)
        Bh = snap.bodies[ctx.tkey]; o_xy = d.xpos[ctx._tb][:2]
        low = [Bh.corners[8 * i: 8 * i + 8] for i in range(len(Bh.geoms)) if Bh.corners[8 * i: 8 * i + 8, 2].min() <= Bh.lo[2] + 0.01]
        r_bot = float(max(np.linalg.norm(cr[:, :2] - o_xy, axis=1).max() for cr in low)) if low else 0.0
        spot_ok = lambda q: np.all(q - r_bot >= lb[:2]) and np.all(q + r_bot <= ub[:2])
        if getattr(c, "drawer_setdown", False):                     # drawer set-down: the footprint inside the drawer's
            from ..primitives.pick_and_place.drawer_interior import setdown_spot_ok   # interior, not the narrow BDDL region
            spot_ok = setdown_spot_ok(ctx, snap, dkey, pos, lb, ub, low, o_xy, surface_at, c)
        best = None                                             # per margin level the lowest drop: the first level whose
        for level in c.contain_margin_levels:                   # drop is within contain_drop_ok, else the full margins'
            prm_l = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, tr_margin_z=ctx.prm.tr_margin_z * level)
            drop = None
            for q in grid(*c.contain_grid) + list(getattr(spot_ok, "extra", [])):
                if spot_ok(q):
                    zr, zt = sd(q, prm_l)
                    if drop is None or zr - zt < drop[1] - 1e-9:
                        drop = (q, zr - zt, level)
            if drop is not None and (best is None or (level < 1.0 and drop[1] <= c.contain_drop_ok)):
                best = drop                                     # full margins, unless a smaller margin brings the
            if best is not None and best[1] <= c.contain_drop_ok:  # drop within contain_drop_ok
                break
        sd3 = None
        if (c.contain_drop3d or getattr(c, "drawer_setdown", False)) and dkey and (getattr(ctx, "grasp_kind", None) == "rim"
                                                                          or getattr(c, "drawer_setdown", False)):   # (rim-held: a box grasp's held box is tight; drawer set-down: any grasp)
            sd3 = _contain_drop3d(ctx, snap, dkey, boxes0, p_end, obj0, surface_at, sag, c)
            b3 = None                                           # the 3-D drop spot, taken when it drops lower by contain_drop3d_gain
            for q in grid(*c.contain_grid) + list(getattr(spot_ok, "extra", [])):
                if spot_ok(q):
                    zr, zt = sd3(q)
                    if b3 is None or zr - zt < b3[1] - 1e-9:
                        b3 = (q, zr - zt, 1.0)
            ctx.drop3d_info = dict(column_mm=round(1000 * best[1]) if best else None, fixture3d_mm=round(1000 * b3[1]) if b3 else None)
            if b3 is not None and (best is None or b3[1] < best[1] - c.contain_drop3d_gain):
                best = b3
            else:
                sd3 = None
        if best is not None:
            chosen = (best[0], surface_at(best[0]))
            if best[2] < 1.0:
                ctx.place_margin_level = best[2]
            ctx.dest_info_extra = dict(contain_fallback="low_drop", drop_mm=round(1000 * best[1]), contain_margin_level=best[2],
                                       bottom_radius_mm=round(1000 * r_bot), **({"drop3d": True} if sd3 else {}),
                                       **({"drop3d_cmp": ctx.drop3d_info} if getattr(ctx, "drop3d_info", None) else {}))
            if sd3:
                ctx.contain3d = sd3.req3
    if chosen is None:
        chosen = (pos[:2].copy(), surface_at(pos[:2])); ctx.dest_info_extra = dict(contain_fallback=True)
    if getattr(c, "drawer_setdown", False):                             # drawer set-down: the interior spot search's numbers
        ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}), setdown=getattr(ctx, "setdown_stats", None))
    ctx.dest_info_extra = dict(getattr(ctx, "dest_info_extra", {}), contain_box=[lb.tolist(), ub.tolist()], contain_goal=chosen[0].tolist())
    if across is not None:
        ctx.dest_info_extra.update(contain_inset_mm=round(1000 * (half_x - abs(float((chosen[0] - pos[:2]) @ across))), 1))
    return chosen[0], chosen[1], (geoms or None)


def _contain_drop3d(ctx, snap, dkey, boxes0, p_end, obj0, surface_at, sag, c):
    """contain_drop3d: sd3(q) -> (lowest site height, touch height) of a drop spot q (object origin xy), the fixture `dkey`
    checked in 3-D (contain3d.contain_requirement) and everything else by the column model; sd3.req3 is the (roots, fn) the
    place plan takes as req3."""
    from ..primitives.pick_and_place.contain3d import contain_requirement
    from ..primitives.pick_and_place.place import setdown_height
    sag3 = c.contain_drop3d_sag if c.contain_drop3d_sag is not None else sag
    roots, fn = contain_requirement(ctx, snap, boxes0, ctx.tkey, dkey, c.start_zone, sag3, c.contain_drop3d_margin)
    rest = replace(boxes0, bodies={k: B for k, B in boxes0.bodies.items() if S.owner(k).split("~")[0] not in roots})

    def sd3(q):
        zr, zt = setdown_height(snap, rest, ctx.tkey, "", q, obj0, surface_at(q), p_end, ctx.prm, press=c.press, goal_zone=c.goal_zone,
                                dest_margin=c.dest_margin, sag_deg=sag)
        g = np.asarray(p_end[:2], float) + (np.asarray(q, float) - np.asarray(obj0, float))
        return max(zr, fn.lowest(g), zt), zt
    sd3.req3 = (roots, fn)
    return sd3


class _OBBClear:
    """3-D clearance of rigidly translated oriented boxes (the moving geoms) against fixed oriented boxes: the separating
    axis test (each box's 3 axes and the 9 cross products) with a margin. A geom's box is its local bounding box
    (geom_aabb) in its world pose, so the tilted wall slabs of a bowl keep its taper."""

    def __init__(self, moving, fixed):
        cm = np.array([b[0] for b in moving]); Rm = np.array([b[1] for b in moving]); hm = np.array([b[2] for b in moving])
        cf = np.array([b[0] for b in fixed]); Rf = np.array([b[1] for b in fixed]); hf = np.array([b[2] for b in fixed])
        nm, nf = len(cm), len(cf)
        A = np.repeat(Rm.transpose(0, 2, 1)[:, None], nf, 1)                 # (nm, nf, 3, 3) rows = axes
        B = np.repeat(Rf.transpose(0, 2, 1)[None], nm, 0)
        X = np.cross(A[:, :, :, None, :], B[:, :, None, :, :]).reshape(nm, nf, 9, 3)
        L = np.concatenate([A, B, X], 2)                                     # (nm, nf, 15, 3)
        n = np.linalg.norm(L, axis=3, keepdims=True); ok = n[..., 0] > 1e-8
        L = np.where(n > 1e-8, L / np.maximum(n, 1e-12), 0.0)
        ra = np.sum(np.abs(np.einsum("mfkj,mji->mfki", L, Rm)) * hm[:, None, None, :], axis=3)
        rb = np.sum(np.abs(np.einsum("mfkj,fji->mfki", L, Rf)) * hf[None, :, None, :], axis=3)
        self.L, self.r, self.ok = L, ra + rb, ok
        self.d0 = np.einsum("mfkj,mfj->mfk", L, cf[None] - cm[:, None])      # centre distance along each axis

    def clear(self, delta, mg, rows=None):
        r = slice(None) if rows is None else rows
        d = self.d0[r] - self.L[r] @ np.asarray(delta, float)
        sep = (np.abs(d) > self.r[r] + mg) & self.ok[r]
        return bool(np.all(np.any(sep, axis=2)))


def _obb(m, d, g):
    """(centre, rotation, half sizes) of geom g's local bounding box in its world pose."""
    R = d.geom_xmat[g].reshape(3, 3)
    return d.geom_xpos[g] + R @ m.geom_aabb[g, :3], R, m.geom_aabb[g, 3:].copy()


def _slide_plan(ctx, dest, snap, d, p, c, prm, boxes):
    """place_into 'slide' mode: a final pose F inside the drawer (the held object's bottom slide_gap above the floor,
    3-D clear by slide_margin_final), an entry E in front of and above F that the column model admits, and a
    straight slide E -> F that is 3-D clear by slide_margin; the hand must also rise straight up from F.
    None: no slide fits."""
    from ..primitives.pick_and_place.place import plan_place, setdown_height
    from ..common.timing import mj
    from .scenes import drawer_frame
    fr = drawer_frame(ctx.env, dest)
    if fr is None:
        return None
    lb, ub, dgeoms, o, w = fr
    m, _ = S._raw(ctx.env.sim)
    held = set(snap.bodies[ctx.tkey].geoms)
    name = lambda g: S._name(m, 7, g)                               # mjOBJ_GEOM
    bname = lambda g: S._name(m, 1, int(m.geom_bodyid[g]))          # mjOBJ_BODY
    hand = [g for g in range(m.ngeom) if S.is_collision(m, g) and (bname(g).startswith("gripper0") or bname(g) in ("robot0_link7", "robot0_right_hand"))]
    corners = lambda g: S.geom_world_box(m, d, g)
    Hb = [_obb(m, d, g) for g in hand]
    Ob = [_obb(m, d, g) for g in held]
    Oall = np.vstack([corners(g) for g in held])
    sag = c.slide_sag_deg if c.slide_sag_deg is not None else ctx._sag
    u = d.xpos[ctx._tb][:2] - p[:2]; u = np.r_[u / max(np.linalg.norm(u), 1e-9), 0.0]
    k = np.cross([0.0, 0.0, 1.0], u); th = np.radians(sag)               # the rim-held object hangs tilted about the grip:
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])  # its far side lower (rotation about z x u)
    Rt = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    Ob = [(p + Rt @ (cc - p), Rt @ R_, h_) for cc, R_, h_ in Ob]
    import mujoco
    obst = [g for g in range(m.ngeom) if S.is_collision(m, g) and g not in held and g not in hand and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
            and not S.robot_geom(name(g)) and not S.robot_geom(bname(g))]
    Bc = [corners(g) for g in obst]
    near = [i for i, C in enumerate(Bc) if np.all(C[:, :2].min(0) < ub[:2] + 0.35) and np.all(C[:, :2].max(0) > lb[:2] - 0.35)]
    Bc = [Bc[i] for i in near]; obst = [obst[i] for i in near]
    Bhi = np.array([C.max(0) for C in Bc]); Blo = np.array([C.min(0) for C in Bc])
    nh = len(Hb)
    BX = _OBBClear(Hb + Ob, [_obb(m, d, g) for g in obst])

    def clear(delta, mg, hand_only=False):
        return BX.clear(delta, mg, slice(0, nh) if hand_only else None)

    p_end = ctx.hand_ref[0]; R_end = ctx.hand_ref[1]
    rel = d.xpos[ctx._tb] - p                                       # object origin relative to the site now
    floor = max([float(Bhi[i, 2]) for i in range(len(Bhi))
                 if Blo[i, 0] <= 0.5 * (lb[0] + ub[0]) <= Bhi[i, 0] and Blo[i, 1] <= 0.5 * (lb[1] + ub[1]) <= Bhi[i, 1] and Bhi[i, 2] < lb[2] + 0.03] or [lb[2]])
    lo_rel = float(min((cc + R_ @ (np.array([sx, sy, sz]) * h_))[2] for cc, R_, h_ in Ob for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)) - p[2])
    zF = floor + c.slide_gap - lo_rel
    obj_xy0 = d.xpos[ctx._tb][:2] - (p[:2] - p_end[:2])
    best = None; cnt = dict(final=0, retreat=0, segment=0, column=0)
    ctx.slide_info = cnt
    fp_lo = Oall[:, :2].min(0) - d.xpos[ctx._tb][:2]; fp_hi = Oall[:, :2].max(0) - d.xpos[ctx._tb][:2]   # footprint about the origin
    cen = 0.5 * (lb[:2] + ub[:2]); lim_w = float(np.abs(w) @ (0.5 * (ub[:2] - lb[:2]))) - c.contain_inset
    for qx in np.linspace(lb[0], ub[0], c.slide_grid[0]):
        for qy in np.linspace(lb[1], ub[1], c.slide_grid[1]):
            if c.contain_inset > 0 and abs(float((np.r_[qx, qy] - cen) @ w)) > lim_w + 1e-9:
                continue                                            # contain_inset: away from the drawer's side walls
            if np.any(np.r_[qx, qy] + fp_lo < lb[:2] + c.slide_land_margin) or np.any(np.r_[qx, qy] + fp_hi > ub[:2] - c.slide_land_margin):
                continue                                            # it must land inside: the walls are taller than the object
            F = None                                                # site at the final pose: the lowest clear height from
            for dz in np.arange(0.0, c.slide_rise_max + 1e-9, 0.002):  # slide_gap up (the hand above the drawer's walls)
                Fz = np.array([qx - rel[0], qy - rel[1], zF + dz])
                if clear(Fz - p, c.slide_margin_final):
                    F = Fz; break
            if F is None:
                continue
            cnt["final"] += 1; cnt["min_gap_final_mm"] = min(cnt.get("min_gap_final_mm", 1e9), round(1000 * (c.slide_gap + F[2] - zF)))
            if not all(clear(F + np.array([0, 0, h]) - p, c.slide_margin_final, hand_only=True) for h in np.arange(0.01, 0.2, 0.01)):
                continue                                            # the retreat straight up
            cnt["retreat"] += 1
            if best is not None and F[2] > best[2][2] + 1e-6:
                continue                                            # the lowest release first, then the shortest slide
            for s, h in sorted(((s, h) for s in np.arange(0.0, c.slide_s_max + 1e-9, 0.01) for h in np.arange(0.01, c.slide_h_max + 1e-9, 0.01)),
                               key=lambda t: np.hypot(*t)):
                if best is not None and F[2] >= best[2][2] - 1e-6 and np.hypot(s, h) >= best[0]:
                    break
                E0 = F + np.r_[s * o, h]                            # slide start
                n = max(2, int(np.ceil(np.hypot(s, h) / 0.002)))
                if not all(clear(F + (E0 - F) * t - p, c.slide_margin) for t in np.linspace(0, 1, n)):
                    continue
                cnt["segment"] += 1; cnt["min_gap_segment_mm"] = min(cnt.get("min_gap_segment_mm", 1e9), round(1000 * (c.slide_gap + F[2] - zF)))
                E = None                                            # entry: straight up from E0 (3-D clear) to the lowest
                for up in np.arange(0.0, c.slide_up_max + 1e-9, 0.005):  # height the carry's column model admits
                    Ez = E0 + np.r_[0.0, 0.0, up]
                    if up > 0 and not clear(Ez - p, c.slide_margin):
                        break
                    obj_E = obj_xy0 + (Ez[:2] - p_end[:2])
                    zr, zt = setdown_height(snap, boxes, ctx.tkey, "", obj_E, obj_xy0, 0.0, p_end, prm, press=0.0, goal_zone=0.0,
                                            dest_margin=c.dest_margin, sag_deg=ctx._sag)
                    if zr <= Ez[2] + 1e-6:
                        E = Ez; break
                if E is None:
                    continue
                cnt["column"] += 1
                Lt = float(np.linalg.norm(E - E0) + np.linalg.norm(E0 - F))
                if best is not None and F[2] >= best[2][2] - 1e-6 and Lt >= best[0]:
                    continue
                best = (Lt, E, F, s, h, np.array([qx, qy]), E0)
                break
    if best is None:
        return None
    L, E, F, s, h, q, E0 = best
    obj_E = obj_xy0 + (E[:2] - p_end[:2])
    # the carry ends at E as a 'touch' on a virtual surface at E's height (no destination: the column model must admit E)
    from ..primitives.pick_and_place.place import held_box
    rigid = held_box(snap, ctx.tkey, snap.site_pos)
    surf = E[2] + rigid.z_lo
    pl = plan_place(snap, boxes, ctx.tkey, "", obj_E, obj_xy0, surf, p_end, R_end, prm, ctx.var, press=0.0,
                    start_zone=c.start_zone, goal_zone=0.0, dest_margin=c.dest_margin, sag_deg=ctx._sag, route_bows=c.route_bows,
                    route_gain=c.route_gain, route_gain_scaled=getattr(c, "route_gain_scaled", False), margins=(c.support_margin_z, None), path=c.place_path, corner_radius=c.corner_radius,
                    corner_sag=ctx._corner_sag, corner_lift=c.corner_lift, corner_dist=c.corner_dist, corner_an=c.corner_an,
                    corner_flat_extra=c.corner_flat_extra, profile_an=getattr(c, "profile_an", 0.0012), profile_flat_extra=getattr(c, "profile_flat_extra", 10),
                    lmove_raises=tuple(getattr(c, "lmove_raises", ()) or ()), profile_apex=getattr(c, "profile_apex", 0.0), profile_resample=getattr(c, "profile_resample", 0.0))
    if pl.mode != "touch" or np.linalg.norm(pl.p[-1] - E) > 0.003:
        return None
    # E -> E0 -> F as one quadratic Bezier (E0 its control point) when 3-D clear, else the polyline; min-jerk in arc length
    tt = np.linspace(0.0, 1.0, 201)[:, None]
    curve = (1 - tt) ** 2 * E + 2 * (1 - tt) * tt * E0 + tt ** 2 * F
    smooth = all(clear(q_ - p, c.slide_margin) for q_ in curve[::4])
    if not smooth:
        curve = np.vstack([E + (E0 - E) * tt[:101], E0 + (F - E0) * tt[1:101] / tt[100]])
    seglen = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]; Lc = float(seglen[-1])
    T_s = max(4, int(np.ceil(1.875 * Lc / c.slide_v)))
    sj = mj(np.linspace(0.0, 1.0, T_s + 1))[1:] * Lc
    seg = np.stack([np.interp(sj, seglen, curve[:, i]) for i in range(3)], 1)
    P = np.vstack([pl.p, seg]); Rr = np.concatenate([pl.R, np.repeat(pl.R[-1:], T_s, 0)])
    join = None
    if tuple(getattr(c, "slide_join", ()) or ()):                      # the carry's end at E and the slide joined (no rest at E)
        from ..common.paths import Path as _Path, blend as _blend
        A_ = _Path(pl.p, pl.R, {}); B_ = _Path(np.vstack([E, seg]), np.repeat(pl.R[-1:], T_s + 1, 0), {})
        for f in c.slide_join:
            ov = int(round(f * min(A_.T, B_.T)))
            if ov <= 0:
                continue
            J_, _ = _blend([A_, B_], [ov])
            if all(clear(q_ - p, c.slide_margin) for q_ in J_.p[max(0, A_.T - ov):]):
                P, Rr = J_.p, J_.R; join = ov; break
    obj_F = obj_xy0 + (F[:2] - p_end[:2])
    checks = dict(pl.checks, slide=dict(E=np.round(E, 4).tolist(), E0=np.round(E0, 4).tolist(), F=np.round(F, 4).tolist(), curve="bezier" if smooth else "polyline", L_mm=round(1000 * Lc), release_gap_mm=round(1000 * (c.slide_gap + F[2] - zF)), s_mm=round(1000 * s), h_mm=round(1000 * h),
                                        T_s=T_s, carry_T=pl.T, gap_mm=round(1000 * c.slide_gap), outward=np.round(o, 3).tolist(),
                                        **({"join": join} if join is not None else {})))
    return replace(pl, p=P, R=Rr, T=len(P) - 1, z_end=float(F[2]), goal_xy=F[:2].copy(), obj_goal_xy=obj_F, mode="drop",
                   t_d=len(P) - 1, checks=checks)


def _wedge_plan(ctx, dest, snap, d, p, c, prm, boxes):
    """place_into with contain_wedge: the held object set down in the drawer, pushing a narrow drawer further open on
    the way down. Path E -> Q1 -> (Q2) -> F: straight down from an entry E (the object's bottom wedge_h over the
    front panel), optionally outward by an explicit push, then to F (bottom slide_gap over the floor), corners
    rounded by wedge_corner. Checked in 3-D as contain3d: the object keeps slide_margin from everything but the
    front panel, the hand also from the panel. Wherever the object is below the panel top, the panel must already
    be pushed out past it (at most the remaining travel - wedge_lim). Taken: the path with the largest slack, then
    the shortest. The carry and the descent are joined by _wedge_join. None: no drawer joint, no path, or the carry
    cannot end at E."""
    from ..primitives.pick_and_place.place import plan_place, setdown_height, held_box
    from ..primitives.open_close.articulation import find_joints
    from ..common import posed
    from .scenes import drawer_frame
    import mujoco
    fr = drawer_frame(ctx.env, dest)
    js = [j for j in find_joints(ctx.env, dest) if j.kind == "slide"]
    if fr is None or not js:
        return None
    lb, ub, dgeoms, o, w = fr
    m, _ = S._raw(ctx.env.sim)
    jn = js[0]; jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn.name)
    lim = float(m.jnt_range[jid][0] if jn.open_sign < 0 else m.jnt_range[jid][1])
    travel = abs(lim - jn.q)
    o3, w3 = np.r_[o, 0.0], np.r_[w, 0.0]
    box = lambda g: S.geom_world_box(m, d, g)
    full = [g for g in dgeoms if np.ptp(box(g) @ w3) > 0.75 * float(np.ptp(np.array([lb, ub]) @ w3)) and np.ptp(box(g)[:, 2]) > 0.03]
    if not full:
        return None
    amax = max(float((box(g) @ o3).max()) for g in full)
    panel = [g for g in full if (box(g) @ o3).max() > amax - 0.02]           # the front panel and its inner wall
    PB = np.vstack([box(g) for g in panel]); a_in = float((PB @ o3).min()); ptop = float(PB[:, 2].max())
    held = set(snap.bodies[ctx.tkey].geoms)
    org = d.xpos[ctx._tb].copy()

    def verts(g):                                                   # a mesh geom's vertices (its box overstates a round rim)
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            return box(g)
        mid = m.geom_dataid[g]; a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        return m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    V = np.vstack([verts(g) for g in held]); zb = float(V[:, 2].min()); rel3 = V - org
    R_rim = float((rel3 @ o3).max()); r_bot = float((rel3[V[:, 2] < zb + 0.006] @ o3).max())
    fp_w = (float((rel3 @ w3).min()), float((rel3 @ w3).max()))
    sag_deg = c.slide_sag_deg if c.slide_sag_deg is not None else ctx._sag
    site0 = np.asarray(p, float)
    hand = S.refine_hand(snap, ctx.env.sim)                         # moving points relative to the site
    pts_h = np.vstack([q for _, q in posed.part_points(hand, closed=True, spacing=0.008)])
    Bh = snap.bodies[ctx.tkey]; gg = np.linspace(-1.0, 1.0, 3); pts_o = []
    for i in range(len(Bh.geoms)):
        cc, E_, H_ = posed.obb(Bh.corners[8 * i: 8 * i + 8])
        pts_o += [cc + (a * H_[0]) * E_[0] + (b * H_[1]) * E_[1] + (q * H_[2]) * E_[2] for a in gg for b in gg for q in gg]
    pts_o = np.array(pts_o) - site0
    sag = float(np.max(np.linalg.norm(pts_o[:, :2], axis=1))) * np.sin(np.radians(sag_deg))
    pts_o = np.vstack([pts_o - np.r_[0.0, 0.0, f * sag] for f in (0.0, 0.5, 1.0)])
    name = lambda g: S._name(m, 7, g)
    bname = lambda g: S._name(m, 1, int(m.geom_bodyid[g]))
    obst = [g for g in range(m.ngeom) if S.is_collision(m, g) and g not in held and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
            and not S.robot_geom(name(g)) and not S.robot_geom(bname(g)) and not bname(g).startswith("gripper0")]
    obst = [g for g in obst if np.all(box(g)[:, :2].min(0) < ub[:2] + 0.15) and np.all(box(g)[:, :2].max(0) > lb[:2] - 0.15)
            and box(g)[:, 2].min() < ub[2] + 0.35]                  # near the drawer (the descent and the retreat)

    def obs_of(gs):
        O = [posed.obb(box(g)) for g in gs]
        return np.array([x[0] for x in O]), np.array([x[1] for x in O]), np.array([x[2] for x in O]), list(gs)
    obs_n = obs_of([g for g in obst if g not in panel])             # the front panel moves (pushed)
    obs_a = obs_of(obst)
    clr = lambda P, q, obs: posed.clearance(q + P, obs)[0]
    floor = max([float(box(g)[:, 2].max()) for g in obst if np.all(box(g)[:, :2].min(0) <= 0.5 * (lb[:2] + ub[:2]))
                 and np.all(0.5 * (lb[:2] + ub[:2]) <= box(g)[:, :2].max(0)) and box(g)[:, 2].max() < lb[2] + 0.03] or [lb[2]])
    lo_rel = float(pts_o[:, 2].min())
    zF0 = floor + c.slide_gap - lo_rel                              # site height at the set-down
    zE0 = ptop + c.wedge_h - lo_rel                                 # ... and at the lowest entry
    rel = org - site0
    p_end = ctx.hand_ref[0]; R_end = ctx.hand_ref[1]
    obj_xy0 = org[:2] - (site0[:2] - p_end[:2])
    wc = float(0.5 * (lb + ub) @ w3)
    W = sorted([float(lb @ w3), float(ub @ w3)]); w_min = W[0] - fp_w[0] + c.slide_land_margin; w_max = W[1] - fp_w[1] - c.slide_land_margin
    a_lo = a_in - float(np.ptp(np.array([lb, ub]) @ o3))            # innermost centre: the region's back
    info = dict(travel_mm=round(1000 * travel, 1), R_rim_mm=round(1000 * R_rim), r_bot_mm=round(1000 * r_bot), panel_top=round(ptop, 4))
    ctx.wedge_info = info
    if w_max < w_min:
        info["reason"] = "no room across"; return None
    site = lambda a_c, w_c, z: np.r_[a_c * o + w_c * w - rel[:2], z]
    mg = c.slide_margin; cap = max(travel - c.wedge_lim, 0.0)       # the push the drawer still admits
    zlow = pts_o[:, 2] < lo_rel + 0.006                             # the foot (sag variants included)
    cache = {}

    def pose(q):                                                    # (clearance of the object without the panel, of the hand
        k_ = (round(float(q[0]), 3), round(float(q[1]), 3), round(float(q[2]), 3))   # with it, push needed, foot overhang;
        if k_ not in cache:                                         # 1 mm cells)
            q = np.array(k_)
            P = q + pts_o; below = P[:, 2] < ptop
            need = float((P[below] @ o3).max() - a_in) + c.wedge_m_rim if below.any() else -np.inf
            fb = below & zlow
            foot = float((P[fb] @ o3).max() - a_in) + c.wedge_m_foot if fb.any() else -np.inf
            cache[k_] = (clr(pts_o, q, obs_n), clr(pts_h, q, obs_a), need, foot)
        return cache[k_]

    def check(path):                                                # None or (robustness slack, push) along E -> F
        push = 0.0; slack = np.inf; wedge = 0.0; prev = None
        for q in path:
            co, ch, need, foot = pose(q)
            if co < mg or ch < mg or foot > push:                   # the foot must pass inside the (pushed) panel
                return None
            if need > push and prev is not None:                    # the push of a downward move rides the flared side
                dq = q - prev                                       # (it lifts the object in the pinch), an outward move
                if float(dq @ o3) < 0.5 * float(np.linalg.norm(dq)):   # pushes the panel
                    wedge += need - push
                    if wedge > c.wedge_push_max:
                        return None
            push = max(push, need); prev = q
            if push > cap:
                return None
            slack = min(slack, co - mg, push - foot if np.isfinite(foot) else np.inf)
        return min(slack, cap - push), push

    best = None
    A = np.arange(a_in - r_bot - c.wedge_m_foot, a_lo - 1e-9, -c.wedge_step)
    for w_c in sorted(np.linspace(w_min, w_max, 9), key=lambda v: abs(v - wc)):
        if best is not None:
            break                                                   # the centre line first, the others only without a plan
        aF = None                                                   # set-down: the rim just inside the panel (no push), else
        for a in sorted(A, key=lambda a: abs(a - (a_in - R_rim - c.wedge_m_rim))):   # the nearest clear spot
            for dz in np.arange(0.0, c.wedge_rise_max + 1e-9, 0.004):
                F = site(a, w_c, zF0 + dz); co, ch, need, _ = pose(F)
                if co >= mg and ch >= mg and need <= cap:
                    break
            else:
                continue
            if all(clr(pts_h, F + np.r_[0, 0, h], obs_n) >= c.slide_margin_final for h in np.arange(0.01, 0.2, 0.01)):
                aF = a; break
        if aF is None:
            continue
        for dp in (0.0,) + tuple(c.wedge_pushes):                   # vertical at a0 from the entry level, outward by dp
            if dp > 0 and best is not None and best[0] >= c.wedge_slack_ok:   # (an explicit push),
                break                                               # straight to F; corners rounded by wedge_corner
            for a0 in A:
                E0 = site(a0, w_c, max(zE0, F[2]))
                for z1 in np.arange(E0[2], F[2] - 1e-9, -0.008):
                    Q1 = site(a0, w_c, z1); Q2 = Q1 + np.r_[dp * o, 0.0]
                    poly = [E0, Q1] + ([Q2] if dp > 0 else []) + [F]
                    r = check(_rounded(poly, c.wedge_corner, 0.004))
                    if r is None:
                        continue
                    L = float(sum(np.linalg.norm(b_ - a_) for a_, b_ in zip(poly[:-1], poly[1:])))
                    cand = (round(r[0], 4), -L, w_c, a0, z1, aF, F, r[1], dp)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
    if best is None:
        info["reason"] = "no path"; return None
    slack, _, w_c, a0, z1, aF, F, push, dp = best
    E = None
    for up in np.arange(0.0, c.slide_up_max + 1e-9, 0.005):        # entry: the lowest height the carry's column model admits
        Ez = site(a0, w_c, max(zE0, F[2]) + up)
        if clr(pts_o, Ez, obs_a) < mg or clr(pts_h, Ez, obs_a) < mg:
            continue
        zr, zt = setdown_height(snap, boxes, ctx.tkey, "", obj_xy0 + (Ez[:2] - p_end[:2]), obj_xy0, 0.0, p_end, prm, press=0.0, goal_zone=0.0,
                                dest_margin=c.dest_margin, sag_deg=ctx._sag)
        if zr <= Ez[2] + 1e-6:
            E = Ez; break
    info.update(slack_mm=round(1000 * slack, 1), push_mm=round(1000 * push, 1), a0_mm=round(1000 * (a0 - a_in), 1), aF_mm=round(1000 * (aF - a_in), 1),
                z1_mm=round(1000 * (z1 - F[2]), 1), dp_mm=round(1000 * dp, 1), release_gap_mm=round(1000 * (c.slide_gap + F[2] - zF0), 1))
    if E is None:
        info["reason"] = "no entry the column model admits"; return None
    info["entry_up_mm"] = round(1000 * float(E[2] - max(zE0, F[2])))
    obj_E = obj_xy0 + (E[:2] - p_end[:2])
    rigid = held_box(snap, ctx.tkey, snap.site_pos)
    pl = plan_place(snap, boxes, ctx.tkey, "", obj_E, obj_xy0, E[2] + rigid.z_lo, p_end, R_end, prm, ctx.var, press=0.0,
                    start_zone=c.start_zone, goal_zone=0.0, dest_margin=c.dest_margin, sag_deg=ctx._sag, route_bows=c.route_bows,
                    route_gain=c.route_gain, route_gain_scaled=getattr(c, "route_gain_scaled", False), margins=(c.support_margin_z, None), path=c.place_path, corner_radius=c.corner_radius,
                    corner_sag=ctx._corner_sag, corner_lift=c.corner_lift, corner_dist=c.corner_dist, corner_an=c.corner_an,
                    corner_flat_extra=c.corner_flat_extra, profile_an=getattr(c, "profile_an", 0.0012), profile_flat_extra=getattr(c, "profile_flat_extra", 10),
                    lmove_raises=tuple(getattr(c, "lmove_raises", ()) or ()), profile_apex=getattr(c, "profile_apex", 0.0), profile_resample=getattr(c, "profile_resample", 0.0))
    info["carry_end_err_mm"] = round(1000 * float(np.linalg.norm(pl.p[-1] - E)), 1)
    if pl.mode != "touch" or np.linalg.norm(pl.p[-1] - E) > 0.003:
        info["reason"] = "carry"; return None
    Q1 = site(a0, w_c, z1)
    path = np.array(_rounded([E, Q1] + ([Q1 + np.r_[dp * o, 0.0]] if dp > 0 else []) + [F], c.wedge_corner, 0.0005))
    okq = lambda q: clr(pts_o, q, obs_a) >= mg and clr(pts_h, q, obs_a) >= mg
    P, Rr, T_s, info["round_mm"] = _wedge_join(pl.p, pl.R, path, max(zE0, F[2]), c, okq)
    info["round_mm"] = round(1000 * info["round_mm"])
    Lc = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    obj_F = obj_xy0 + (F[:2] - p_end[:2])
    checks = dict(pl.checks, slide=dict(E=np.round(E, 4).tolist(), F=np.round(F, 4).tolist(), curve="wedge", L_mm=round(1000 * Lc), T_s=T_s,
                                        carry_T=len(P) - 1 - T_s, gap_mm=round(1000 * c.slide_gap), outward=np.round(o, 3).tolist()), wedge=info)
    return replace(pl, p=P, R=Rr, T=len(P) - 1, z_end=float(F[2]), goal_xy=F[:2].copy(), obj_goal_xy=obj_F, mode="drop",
                   t_d=len(P) - 1, checks=checks)


def _wedge_join(P, R, path, z_slow, c, ok):
    """The carry (P, R, ending at rest at the wedge entry E = path[0]) joined to the descent `path` without the stop
    at E: the corner is rounded by a cubic Bezier over the last wedge_round of the carry and the first of the
    descent (shrunk until ok(point) holds on it), with one time law from where the carry has slowed to wedge_join_v
    to rest at the set-down (lateral limit wedge_alat, wedge_v below z_slow, accelerations within wedge_a).
    Returns the new (P, R), the steps of the retimed part and the corner radius used."""
    from ..common.rotation import log_rot, rodrigues
    T = len(P) - 1
    v = np.linalg.norm(np.diff(P, axis=0), axis=1)
    kpk = int(T // 3 + np.argmax(v[T // 3:])) if T >= 6 else 0          # the carry's last speed peak, then where it has
    kp = kpk                                                            # slowed to wedge_join_v (its own deceleration kept
    while kp < T - 1 and v[kp] > c.wedge_join_v:                       # when the corner is not rounded)
        kp += 1
    dc = np.r_[np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)[::-1])[::-1], 0.0]   # carry distance left to E
    dd = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]            # descent distance from E
    r_used = 0.0; G = None; k0 = kp
    for r in (c.wedge_round, 0.75 * c.wedge_round, 0.5 * c.wedge_round, 0.25 * c.wedge_round, 0.0):
        r = min(r, 0.9 * float(dc[0]), 0.5 * float(dd[-1]))
        if r <= 1e-4:
            k0 = kp; G = np.vstack([P[kp:], path[1:]]); RG = np.concatenate([R[kp:], np.repeat(R[-1:], len(path) - 1, 0)]); break
        kc = int(np.nonzero(dc >= r)[0][-1]); jb = int(np.argmax(dd >= r))
        A_, B_ = P[kc], path[jb]
        n = max(8, int(np.ceil((dc[kc] + dd[jb]) / 0.0005)))
        tt = np.linspace(0.0, 1.0, n + 1)[:, None]
        tA = P[kc] - P[max(kc - 1, 0)]; tA = tA / max(np.linalg.norm(tA), 1e-12)   # tangent-continuous cubic (incoming)
        tB = path[min(jb + 1, len(path) - 1)] - path[max(jb - 1, 0)]; tB = tB / max(np.linalg.norm(tB), 1e-12)
        h_ = np.linalg.norm(B_ - A_) / 3.0; C1, C2 = A_ + h_ * tA, B_ - h_ * tB
        bz = (1 - tt) ** 3 * A_ + 3 * (1 - tt) ** 2 * tt * C1 + 3 * (1 - tt) * tt ** 2 * C2 + tt ** 3 * B_
        if all(ok(q) for q in bz[::8]):
            k0 = min(kpk, kc)                                       # rounded: the time law from the speed peak (or the curve)
            G = np.vstack([P[k0:kc + 1], bz[1:], path[jb + 1:]])
            fr = np.linspace(0.0, 1.0, n + 1)[1:]                    # the turn of the carry's last part spread over the curve
            Rb = [rodrigues(f_ * log_rot(R[-1] @ R[kc].T)) @ R[kc] for f_ in fr]
            RG = np.concatenate([R[k0:kc + 1], np.array(Rb), np.repeat(R[-1:], len(path) - jb - 1, 0)]); r_used = r; break
    kp = k0; n_keep = (kc - k0 + 1) if r_used > 0 else (T - kp + 1)
    ds = np.linalg.norm(np.diff(G, axis=0), axis=1); keep = np.r_[True, ds > 1e-7]
    nc_ = int(np.count_nonzero(keep[:n_keep]))                       # carry samples kept (their own speeds stay admissible)
    G, RG = G[keep], RG[keep]; cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))]
    s_c, v_c = cum[:nc_], np.r_[v[kp:kp + nc_ - 1], v[min(kp + nc_ - 1, T - 1)]] if nc_ > 0 else (np.zeros(1), np.zeros(1))
    su = np.linspace(0.0, cum[-1], max(3, int(np.ceil(cum[-1] / 0.0005)) + 1))   # uniform 0.5 mm samples (the curvature)
    fu = np.interp(su, cum, np.arange(len(G), dtype=float)); Gu, RGu = [], []
    for f_ in fu:
        i = min(int(np.floor(f_)), len(G) - 2); u = f_ - i
        Gu.append((1 - u) * G[i] + u * G[i + 1]); RGu.append(rodrigues(u * log_rot(RG[i + 1] @ RG[i].T)) @ RG[i])
    G, RG = np.array(Gu), np.array(RGu); ds = np.linalg.norm(np.diff(G, axis=0), axis=1); cum = np.r_[0.0, np.cumsum(ds)]
    L = float(cum[-1]); N = len(G)
    vmax = np.full(N, np.inf)
    t1 = np.gradient(G, cum, axis=0); t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    kap = np.linalg.norm(np.gradient(t1, cum, axis=0), axis=1)
    kap = np.convolve(np.r_[np.full(20, kap[0]), kap, np.full(20, kap[-1])], np.ones(41) / 41, mode="same")[20:-20]   # over 2 cm
    vmax = np.minimum(vmax, np.sqrt(c.wedge_alat / np.maximum(kap, 1e-9)))
    if nc_ > 1:                                                     # the carry's own part: at least its planned speed
        inc = cum <= s_c[-1]; vmax[inc] = np.maximum(vmax[inc], np.interp(cum[inc], s_c, v_c))
    i_top = int(np.argmax(G[:, 2]))                                 # the slow part: below z_slow after the path's top
    i_s = i_top + int(np.argmax(G[i_top:, 2] <= z_slow + 1e-9))
    vmax[i_s:] = np.minimum(vmax[i_s:], c.wedge_v)
    v0 = float(v[kp]) if kp < T else c.wedge_v
    vmax = np.maximum(vmax, np.sqrt(np.maximum(v0 ** 2 - 2 * c.wedge_a * cum, 0.0)))   # never a faster slow-down than wedge_a
    vs = vmax.copy(); vs[0] = v0; vs[-1] = 0.0
    for i in range(1, N):                                           # forward: accelerations within wedge_a
        vs[i] = min(vs[i], np.sqrt(vs[i - 1] ** 2 + 2 * c.wedge_a * ds[i - 1]))
    for i in range(N - 2, -1, -1):                                  # backward
        vs[i] = min(vs[i], np.sqrt(vs[i + 1] ** 2 + 2 * c.wedge_a * ds[i]))
    vs = np.maximum(vs, 1e-5)
    t = np.r_[0.0, np.cumsum(2 * ds / (vs[1:] + vs[:-1]))]          # time at each sample (trapezoid in 1 / v)
    n_t = max(2, int(np.ceil(t[-1])))
    s_t = np.interp(np.arange(n_t + 1) * (t[-1] / n_t), t, cum)
    w = np.diff(s_t); k_ = max(1, int(c.wedge_smooth))
    for _ in range(2):                                              # smooth the per-step progress (no acceleration jumps)
        wp = np.r_[np.full(k_, w[0]), w, np.zeros(k_)]
        w = np.convolve(wp, np.ones(2 * k_ + 1) / (2 * k_ + 1), mode="same")[k_:-k_]
        w = w[w > 1e-6]
    w = w * (L / w.sum())
    cum_new = np.r_[0.0, np.cumsum(w)]; cum_new[-1] = L
    fi = np.interp(cum_new, cum, np.arange(N, dtype=float))
    Pn, Rn = [], []
    for f_ in fi:
        i = min(int(np.floor(f_)), N - 2); u = f_ - i
        Pn.append((1 - u) * G[i] + u * G[i + 1]); Rn.append(rodrigues(u * log_rot(RG[i + 1] @ RG[i].T)) @ RG[i])
    Pn[-1] = G[-1]; Rn[-1] = RG[-1]
    X = np.vstack([P[:kp], np.array(Pn)])
    sg = float(c.wedge_blur)
    if sg > 0:                                                      # positions blurred over the joined part (sigma in steps,
        h = int(np.ceil(3 * sg)); ker = np.exp(-0.5 * (np.arange(-h, h + 1) / sg) ** 2); ker /= ker.sum()   # the ends held)
        a0 = max(0, kp - 2 * h); Y = X[a0:]
        Yp = np.vstack([np.repeat(Y[:1], h, 0), Y, np.repeat(Y[-1:], h, 0)])
        Ys = np.stack([np.convolve(Yp[:, i], ker, mode="valid") for i in range(3)], 1)
        wgt = np.clip(np.arange(len(Y)) / max(2 * h, 1), 0.0, 1.0)[:, None]   # blended in from the untouched carry
        X = np.vstack([X[:a0], (1 - wgt) * Y + wgt * Ys]); X[-1] = Y[-1]
    return X, np.concatenate([R[:kp], np.array(Rn)]), len(Pn) - 1, r_used


def _rounded(poly, r, step):
    """Points every ~step along the polyline `poly` with each inner corner replaced by a quadratic Bezier from r before it to
    r after it (r clipped to 0.45 of each leg)."""
    poly = [np.asarray(q, float) for q in poly]
    lines = lambda A_, B_: [A_ + (B_ - A_) * t for t in np.linspace(0.0, 1.0, max(1, int(np.ceil(np.linalg.norm(B_ - A_) / step))) + 1)]
    if len(poly) < 3 or r <= 0:
        out = [poly[0]]
        for A_, B_ in zip(poly[:-1], poly[1:]):
            out += lines(A_, B_)[1:]
        return out
    cut = []
    for i in range(1, len(poly) - 1):
        la = np.linalg.norm(poly[i] - poly[i - 1]); lb_ = np.linalg.norm(poly[i + 1] - poly[i])
        rr = min(r, 0.45 * la, 0.45 * lb_)
        cut.append((poly[i] + (poly[i - 1] - poly[i]) * rr / max(la, 1e-12), poly[i], poly[i] + (poly[i + 1] - poly[i]) * rr / max(lb_, 1e-12)))
    out = [poly[0]]; cur = poly[0]
    for a_, m_, b_ in cut:
        out += lines(cur, a_)[1:]
        n = max(2, int(np.ceil((np.linalg.norm(m_ - a_) + np.linalg.norm(b_ - m_)) / step)))
        out += [(1 - t) ** 2 * a_ + 2 * (1 - t) * t * m_ + t ** 2 * b_ for t in np.linspace(0.0, 1.0, n + 1)[1:]]
        cur = b_
    out += lines(cur, poly[-1])[1:]
    return out
