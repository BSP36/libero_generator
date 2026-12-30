"""Skill lift_arc_drop: carry a held object from its grasp pose and drop it into a container. Vertical lift, the move
starting as early as the clearance profile allows (the corner becomes an arc), cruise at the held object's bottom plus
margin, release over the destination led by the predicted release lag (or, 'plunge', lower it into the region).
Destination: a free point beside the objects already inside, a corner when more objects will follow (pack), a
compartment's region centre; an elongated region turns the object along it. Algorithm: common.carry."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..common import scene as S
from ..common.carry import plan_transport, transport_summary
from ..common.gripper import RELEASE_A, RELEASE_B, release_lag
from ..common.timing import release_rise
from ..common.regions import contain_region, free_point
from .base import PlanningSceneParams, Skill, planning_scene


@dataclass
class LiftArcDropParams(PlanningSceneParams):
    # release: the open command leads the planned arrival by floor(release_lag - fall_after) steps, once
    # within release_window of the release pose; release_lead is the fixed lead when release_model is None
    release_model: tuple | None = (RELEASE_A, RELEASE_B)
    fall_after: float = 0.0
    release_window: float = 0.015
    release_lead: int = 5
    release_wait: int = 40        # steps to wait for the goal after opening
    release_rise: float = 0.0     # 0 = off: rise after the release (see pick_and_place CtrlParams.release_rise)
    sharp_drop: float = 0.0       # 0 = off: the carry's end retimed into a linear fall to rest (sharpen_end gain)
    release_rise_v: float = 0.004
    release_rise_ramp: int = 4
    release_rise_delay: float = 0.0
    drop_margin: float = 0.010    # occupied container: the dropped object's footprint keeps this from the objects inside
    align: str = "auto"           # turn the held object to an elongated contain region ("auto": aspect >= align_aspect) | "on" | "off"
    align_aspect: float = 1.5
    align_fit_margin: float = 0.010   # "auto": no turn when the footprint as held already fits the region with this margin per side
    # lowered release into a compartment (LIBERO-90 caddy): the held object is carried down between the walls
    # (the plunge transport, parts below the rim kept inside the region's xy box) and released there, its body origin
    # `lower_clear` above the region top, so that a tall book cannot topple onto the walls or out over a low front wall.
    # "auto" lowers where a drop over the walls lets the object topple: a well, i.e. every wall above the region top (_rim;
    # the 134 mm book bridges the right compartment's walls, 41 mm above the region top), or a compartment shallower than the
    # object's height / lower_tall (the 81 mm front compartment: the book tips out over its low front wall). The left (a low
    # front wall) and back (131 mm deep; libero_10 L-06) compartments are dropped into from above.
    # "off": never; "on": every compartment destination.
    lower: str = "auto"
    lower_clear: float = 0.010
    lower_tall: float = 1.25
    lower_a_max: float | None = 0.0009   # an episode into a lowered compartment plans with this acceleration limit (PlanParams.a_max
                                  # 0.0013; set by pick_and_drop for the approach and the carry). None: off
    lower_a_max_shallow: float | None = None   # ... instead of lower_a_max when the compartment is lowered into only because it is
                                  # shallow (not a well: the caddy's front compartment, LIBERO-90 N-74 / N-79 / N-82); None: lower_a_max.
                                  # LIBERO-90 0.00065 (runtime/suite_options.py)
    # roomy drop (LIBERO-90 tray): the destination is a body (not a compartment) with an elongated contain region
    # (aspect >= align_aspect; the square basket is not) and the held footprint fits it unturned with roomy_margin per side.
    # Then (TopGrasp) the whole episode runs with a_max x roomy_accel (ramp jerk ~ a^2), and the open command leads by
    # roomy_release_early more steps, from within roomy_release_window of the release pose (the object falls during the last
    # steps of the deceleration). None: off.
    roomy_margin: float | None = 0.030
    roomy_accel: float = 0.65
    roomy_accel_approach: float | None = None   # the approach (before the grasp) at a_max x this instead (None: roomy_accel;
                                  # LIBERO-90 option)
    roomy_release_early: int = 5
    roomy_release_window: float = 0.06


def roomy_drop(env, dest: str, snap, tkey: str, c) -> bool:
    """Is the drop into `dest` roomy (LiftArcDropParams.roomy_margin): a body's elongated contain region that the held object's
    footprint fits unturned with roomy_margin on every side."""
    if getattr(c, "roomy_margin", None) is None:
        return False
    region = contain_region(env, dest)
    if region is None:
        return False
    try:
        S.find_body(snap, dest)
    except KeyError:                                                    # a compartment (caddy): never
        return False
    lo, hi = region; ext = (hi - lo)[:2]
    if max(ext) < c.align_aspect * min(ext):                            # square (the basket): the plain drop
        return False
    from ..common.geometry import footprint
    _, axes, widths = footprint(snap.bodies[tkey].corners)
    return bool(np.all(np.abs(axes.T) @ widths + 2 * c.roomy_margin <= ext))


class LiftArcDrop(Skill):
    name = "lift_arc_drop"
    META = dict(
        does="lift the held object vertically, turn into the horizontal move on an arc, drop it over a container",
        starts="object held (grip established), hand at the grasp pose",
        ends="object released over / into the destination; done once the goal holds or release_wait steps passed",
        applies="In(obj, container): the drop height above the container is free (basket, tray, caddy compartment)",
        variation="common.variation: path bow (bulge_t), extra lift (lift_extra), move delay, speed scale",
        used_by=("pick_and_drop",),
    )

    def __init__(self, ctx, dest: str, pack: bool = False):
        super().__init__(ctx)
        self.dest, self.pack = dest, pack
        self.transport = None; self.region = None; self.lowered = False; self.lower_info = None; self.drop_goal = None; self.align_deg = None; self.release_pred = None
        self.phase = "transport"

    def start(self, k, p, R, gap):
        ctx = self.ctx
        sim = ctx.env.sim
        snap = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        self.region = contain_region(ctx.env, self.dest)
        _, d = S._raw(sim)
        tb = ctx._tb
        origin_dz = float(d.xpos[tb][2] - p[2])                                    # held object's body origin relative to the site
        base = d.xpos[ctx.body_id("robot0_base")].copy()
        dkey = S.find_body_prefix(snap, self.dest)
        goal = None
        if self.region is not None:                                  # objects already in the container: drop beside them
            lo, hi = self.region
            occ = [B for k_, B in snap.bodies.items() if k_ not in (ctx.tkey, dkey) and np.all(0.5 * (B.lo[:2] + B.hi[:2]) > lo[:2])
                   and np.all(0.5 * (B.lo[:2] + B.hi[:2]) < hi[:2]) and B.lo[2] < hi[2]]
            Bh = snap.bodies[ctx.tkey]; rad = 0.5 * float(np.max(Bh.hi[:2] - Bh.lo[:2]))
            goal = free_point(lo[:2], hi[:2], occ, rad, margin=ctx.ctrl.drop_margin)
            if goal is None and self.pack:                           # first of several: the interior corner nearest the object
                a = np.minimum(lo[:2] + rad + 0.005, 0.5 * (lo[:2] + hi[:2])); b = np.maximum(hi[:2] - rad - 0.005, 0.5 * (lo[:2] + hi[:2]))
                corners = [np.array([x, y]) for x in (a[0], b[0]) for y in (a[1], b[1])]
                goal = min(corners, key=lambda q: float(np.linalg.norm(q - d.xpos[tb][:2])))
            if goal is not None:
                goal = goal + (p[:2] - d.xpos[tb][:2])                        # site goal for the object's origin at the free point
        if goal is None and self.region is not None and self._compartment(snap):   # a compartment: its region's centre, not the body's
            lo, hi = self.region
            goal = 0.5 * (lo[:2] + hi[:2]) + (p[:2] - d.xpos[tb][:2])
        self.drop_goal = None if goal is None else goal.tolist()
        yaw_goal = self._align_yaw(snap)
        p0, R0 = ctx.hand_ref
        prm = ctx.prm
        self.lowered = self._lowered(snap)
        if self.lowered:
            fit = self._lower_fit(snap)
            if fit is None:                                          # the held object fits the compartment at no yaw: the plain drop
                self.lowered = False
            else:
                goal, yaw_goal = fit; self.drop_goal = goal.tolist()
                self.align_deg = float(np.degrees(yaw_goal)) if yaw_goal else self.align_deg
                prm = replace(prm, place="plunge", plunge_depth=-float(ctx.ctrl.lower_clear))
        region_tr = self.region
        if getattr(ctx.ctrl, "caddy_lower", False) and not self.lowered and self.region is not None and self._compartment(snap):
            from .caddy import lowered_release                          # caddy: into the compartment's real interior
            r = lowered_release(self, snap, prm)
            if r is not None:
                goal, yaw_goal, region_tr, prm, self.caddy_lower_info = r
                self.lowered = True; self.drop_goal = goal.tolist()
                self.align_deg = float(np.degrees(yaw_goal)) if yaw_goal else self.align_deg
        keep = {ctx.tkey} if self.lowered else {ctx.tkey, dkey}         # lowered: the destination's own walls (not its union box)
        tr_cl = None
        if getattr(ctx.ctrl, "caddy_level", False) and not self.lowered and self.region is not None and self._compartment(snap):
            from .caddylevel import level_transport                    # skills/caddylevel.py: level, low release into the compartment
            tr_cl, self.cl_info = level_transport(self, snap, prm, keep, p0, R0, origin_dz, base)
            if tr_cl is not None:
                self.lowered = True; self.drop_goal = tr_cl.goal_xy.tolist(); self.align_deg = self.cl_info["yaw_deg"]
        self.transport = tr_cl if tr_cl is not None else plan_transport(planning_scene(sim, snap, keep, ctx.ctrl.fine_scene), ctx.tkey, self.dest, p0, prm, ctx.var,
                                        R0=R0, region=region_tr, origin_dz=origin_dz, base_xy=base, goal_xy=goal, yaw_goal=yaw_goal,
                                        held_obb=self.lowered)
        if getattr(self, "cl_info", None) is not None:                 # level release (skills/caddylevel.py)
            self.transport.checks["caddy_level"] = self.cl_info
        if self.lower_info is not None:
            self.transport.checks["lower"] = dict(self.lower_info, lowered=bool(self.lowered))
        self.tr_scene = snap
        from .approach_pick import sharp_lift
        tr = self.transport
        P2, R2, saved = sharp_lift(ctx.ctrl, tr.p, tr.R)                # sharp carry start (FlowParams.sharp_lift)
        if saved > 0:
            tr.p, tr.R, tr.T = P2, R2, len(P2) - 1
            tr.t_h = max(0, tr.t_h - saved)
            if tr.t_d is not None:
                tr.t_d = max(0, tr.t_d - saved)
            tr.checks["sharp_lift_saved"] = int(saved)
        from .approach_pick import skew_carry
        P2, R2, tau = skew_carry(ctx.ctrl, tr.p, tr.R)                  # carry bell leaning early (FlowParams.skew_carry)
        if tau is not None:
            from ..common.timing import retimed_index as ri
            T0 = tr.T
            tr.p, tr.R, tr.T = P2, R2, len(P2) - 1
            tr.t_h = ri(tau, tr.t_h)
            if tr.t_d is not None:
                tr.t_d = ri(tau, tr.t_d)
            tr.checks["skew_carry"] = dict(c=float(ctx.ctrl.skew_carry), T0=int(T0), T=int(tr.T))
        g = float(getattr(ctx.ctrl, "sharp_drop", 0.0) or 0.0)
        if g > 0.0 and tr.mode != "plunge":                            # the carry's end falls to rest linearly (a V into the
            from ..common.timing import sharpen_end                    # release rise instead of a flat bottom; common.timing.sharpen_end)
            P2, R2, saved = sharpen_end(tr.p, tr.R, gain=g)
            if saved > 0:
                tr.p, tr.R, tr.T = P2, R2, len(P2) - 1
                tr.t_h = min(tr.t_h, tr.T)
                if tr.t_d is not None:
                    tr.t_d = min(tr.t_d, tr.T)
            tr.checks["sharp_drop_saved"] = int(saved)
        from ..common import robust
        rb = robust.place_offset(ctx.prm)
        if rb is not None:                                             # test only: robustness audit (PlanParams.rb_place): the drop
            tr.p, tr.R = robust.shift_path(tr.p, tr.R, max(0, tr.T - 3), ctx.prm.rb_lead, rb)   # point (release ~3 steps before the end)
            tr.checks["rb_place"] = [float(x) for x in ctx.prm.rb_place]
        ctx.hand_ref = (self.transport.p[-1], self.transport.R[-1])

    def _lowered(self, snap) -> bool:
        """Release inside the compartment instead of over its walls (LiftArcDropParams.lower)."""
        c = self.ctx.ctrl
        if c.lower == "off" or self.region is None or not self._compartment(snap):
            return False
        if c.lower == "on":
            return True
        ok, self.lower_info = lower_rule(snap, self.region, self.dest, self.ctx.tkey, c.lower_tall)
        return ok

    def _lower_fit(self, snap):
        """(site goal xy, yaw turn) that put the held object's footprint rectangle (carry.held_part_obb, as the transport
        checks it) centred in the region's xy box with plunge_wall to spare: the smallest turn (5 deg grid, line symmetric) at which it
        fits, None when none does."""
        from ..common.carry import held_part_obb
        from ..common.geometry import _rect_inside
        from ..common.rotation import rot2
        ctx = self.ctx; lo, hi = self.region; c = 0.5 * (lo[:2] + hi[:2])
        part = held_part_obb(snap, ctx.tkey, snap.site_pos); u0 = snap.finger_axis[:2] / max(np.linalg.norm(snap.finger_axis[:2]), 1e-9)
        wall = float(ctx.prm.plunge_wall)
        pref = self._align_yaw(snap) or 0.0                          # an elongated region keeps its alignment turn first
        for o in sorted(np.radians(np.arange(-90, 91, 5)), key=abs):     # turns beyond the alignment turn, smallest first
            d = (pref + o + np.pi / 2) % np.pi - np.pi / 2
            u = rot2(u0, d); w = np.array([-u[1], u[0]])
            off = part.du * u + part.dw * w                          # footprint centre relative to the site
            if _rect_inside(c, rot2(u, part.rot), part.eu + wall, part.ew + wall, lo, hi):
                return c - off, float(d)
        return None

    def _compartment(self, snap) -> bool:
        """Is the destination a compartment of a body (named by its contain region, e.g. desk_caddy_1_back)?"""
        try:
            S.find_body(snap, self.dest); return False
        except KeyError:
            return True

    def _align_yaw(self, snap):
        """Yaw the hand turns during the carry so that the held object's long axis lies along an elongated contain
        region's long axis (a book into a caddy compartment, L-L-06); None for square
        regions (the basket), so floor scenes are planned without it."""
        c = self.ctx.ctrl
        if c.align == "off" or self.region is None:
            return None
        lo, hi = self.region; ext = (hi - lo)[:2]
        if c.align == "auto" and max(ext) < c.align_aspect * min(ext):
            return None
        from ..common.geometry import footprint
        _, axes, widths = footprint(snap.bodies[self.ctx.tkey].corners)
        if c.align == "auto":                                           # fits as held (a bottle into the tray, N-59 / N-63: the 90 deg
            ex = np.abs(axes.T) @ widths                                 # turn doubles the rotation): no turn
            if np.all(ex + 2 * c.align_fit_margin <= ext):
                self.align_deg = 0.0
                return None
        a_obj = float(np.arctan2(axes[0][1], axes[0][0])); a_reg = 0.0 if ext[0] >= ext[1] else np.pi / 2
        d = (a_reg - a_obj + np.pi / 2) % np.pi - np.pi / 2              # line symmetric: the smaller turn
        self.align_deg = float(np.degrees(d))
        return float(d)

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx; c = ctx.ctrl; tr = self.transport
        plunging = tr.mode == "plunge" and not self.lowered      # a lowered release opens like a drop, led by the release lag
        roomy = getattr(ctx, "roomy", False) and not self.lowered        # roomy drop: open earlier (LiftArcDropParams.roomy_*)
        early, window = (c.roomy_release_early, c.roomy_release_window) if roomy else (0, c.release_window)
        if self.phase == "transport" and (
                (not plunging and k >= self.k0 + tr.T - self._release_lead(gap) - early and np.linalg.norm(p - tr.p[-1]) < window)
                or k >= self.k0 + tr.T + 5):                         # plunge: the goal ends the episode while held; release only as a fallback
            self.phase = "release"; ctx.released_at = k
        return self.phase == "release" and k >= ctx.released_at + c.release_wait

    def reference(self, k):
        Q = self.transport.p; QR = self.transport.R; j = min(k - self.k0, len(Q) - 1); j1 = min(j + 1, len(Q) - 1)
        q, q1 = Q[j], Q[j1]
        c = self.ctx.ctrl; ra = self.ctx.released_at
        if getattr(c, "release_rise", 0.0) > 0 and ra is not None and self.release_pred is not None:   # leave the dropped object
            t0 = ra + self.release_pred + c.release_rise_delay
            dz = lambda kk: release_rise(kk - t0, c.release_rise, c.release_rise_v, c.release_rise_ramp)
            q = q + np.array([0.0, 0.0, dz(k)]); q1 = q1 + np.array([0.0, 0.0, dz(k + 1)])
            self.ctx._rise_v = dz(k + 1) - dz(k)
        if getattr(self, "cl_lev", None) is not None:                 # level release: hand turned by the hanging tilt,
            from .caddylevel import center, follow_release, relevel    # footprint centred, follow-down while the pads open
            q, q1 = center(self, j, q, q1)
            q, q1 = follow_release(self, k, q, q1)
            return q, q1, relevel(self, j, QR[j]), relevel(self, j1, QR[j1])
        return q, q1, QR[j], QR[j1]

    def _release_lead(self, gap: float) -> int:
        """Open-command lead before the planned arrival, from the predicted release lag at the current grip."""
        c = self.ctx.ctrl
        if c.release_model is None:
            return int(c.release_lead)
        lag = release_lag(gap, c.release_model)
        self.release_pred = float(lag)
        return max(0, int(np.floor(lag - c.fall_after)))

    def summary(self) -> dict:
        return dict(transport=transport_summary(self.transport), drop_goal=self.drop_goal, align_deg=self.align_deg,
                    **({"caddy_lower": self.caddy_lower_info} if getattr(self, "caddy_lower_info", None) else {}),   # caddy
                    **({"caddy_level": self.cl_info} if getattr(self, "cl_info", None) else {}))   # level release


def compartment_rim(snap, region, dest: str, band: float = 0.015):
    """Lowest wall top around the contain region: for each side of its xy box, the highest top of the destination's
    collision geoms (oriented boxes) lying along that side (within `band` of it, overlapping the side's span); the minimum
    over the four sides. None when a side has no wall."""
    dkey = S.find_body_prefix(snap, dest)
    geoms = [Bg for k, Bg in S.split_large(snap, keep=(), max_extent=0.0).bodies.items() if k.startswith(dkey + "#")]
    lo, hi = region; tops = []
    for ax in (0, 1):
        o = 1 - ax
        for edge in (lo[ax], hi[ax]):
            t = [float(Bg.hi[2]) for Bg in geoms if Bg.lo[ax] < edge + band and Bg.hi[ax] > edge - band
                 and Bg.hi[o] > lo[o] + band and Bg.lo[o] < hi[o] - band and Bg.hi[2] > lo[2] + 0.02]
            if not t:
                return None
            tops.append(max(t))
    return min(tops)


def lower_rule(snap, region, dest: str, tkey: str, lower_tall: float):
    """(lower?, info) of LiftArcDropParams.lower 'auto': a well (every wall above the region top) or a compartment
    shallower than the object's height / lower_tall."""
    lo, hi = region
    B = snap.bodies[tkey]; height = float(B.hi[2] - B.lo[2])
    rim = compartment_rim(snap, region, dest)
    info = dict(rim=(None if rim is None else round(rim, 4)), region_top=round(float(hi[2]), 4), height=round(height, 4))
    well = rim is not None and rim > float(hi[2])                     # every wall above the region top: a well the object can bridge
    shallow = height > lower_tall * float(hi[2] - lo[2])              # a shallow compartment the object can tip out of
    return bool(well or shallow), info


def lowered_kind(env, target: str, dest: str, ctrl) -> str | None:
    """Will the carry of `target` to `dest` be lowered into a compartment (LiftArcDrop._lowered, before any planning), and
    why: None (not lowered), 'on' (LiftArcDropParams.lower 'on'), 'well' (every wall above
    the region top) or 'shallow' (lowered only because the compartment is shallower than the object's height / lower_tall)."""
    if ctrl.lower == "off":
        return None
    snap = S.snapshot(env.sim)
    region = contain_region(env, dest)
    if region is None:
        return None
    try:
        S.find_body(snap, dest); return None                         # a body (basket, tray): not a compartment
    except KeyError:
        pass
    if ctrl.lower == "on":
        return "on"
    if not lower_rule(snap, region, dest, S.find_body(snap, target), ctrl.lower_tall)[0]:
        return None
    rim = compartment_rim(snap, region, dest)
    return "well" if rim is not None and rim > float(region[1][2]) else "shallow"
