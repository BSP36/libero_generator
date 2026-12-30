"""Skill slide_out: after a grasp under an overhang (grasp target 'under'), take the object out by the slide reversed,
back to the pre-pose beside the grasp and `under_exit_lift` up, before any carry plans from a fresh snapshot (the reference dataset's G-04
does the same: down beside the drawer, in under it, out again). Ends at rest at the pre-pose."""
from __future__ import annotations

import numpy as np

from .base import Skill


class SlideOut(Skill):
    name = "slide_out"
    META = dict(
        does="slide the held object out from under an overhang (the approach's final slide reversed, slightly raised)",
        starts="object held under an overhang (grasp target 'under')", ends="at rest at the pre-pose beside the grasp",
        applies="only after an 'under' grasp", variation="none", used_by=("pick_and_place",),
    )

    def __init__(self, ctx, plan):
        super().__init__(ctx)
        self.plan = plan; self.path = None
        self.phase = "exit"

    def start(self, k, p, R, gap):
        from ..common.paths import linear
        ctx = self.ctx; c = ctx.ctrl; g = self.plan.grasp
        out, self.info = self._exit(np.asarray(g.bounds["pre"])[:2], c)
        if isinstance(getattr(ctx, "under_info", None), dict):
            ctx.under_info["exit"] = self.info                           # recorded in the summary's 'under'
        elif isinstance(getattr(ctx, "rim_tilt_info", None), dict):
            ctx.rim_tilt_info["exit"] = self.info                        # (tilted grasps: in 'rim_tilt')
        R_out = self.plan.R[-1]
        if g.bounds.get("relevel") is not None:                          # shelf side grasp: a tilted object (wine rack bowl) is
            from ..common.rotation import rodrigues                      # turned upright while it comes out
            R_out = rodrigues(np.asarray(g.bounds["relevel"], float)) @ R_out
        self.path = linear(self.plan.p[-1], self.plan.R[-1], out, R_out, c.under_v, ctx.prm.a_max)
        if g.bounds.get("exit_path") is not None:                        # shelf side grasp: its own checked exit
            from ..common.paths import blend                             # (back along the entry, then out of the opening)
            W = [self.plan.p[-1]] + [np.asarray(w, float) for w in g.bounds["exit_path"]]
            Rs = [self.plan.R[-1]] * (len(W) - 1) + [R_out]
            v_ = c.shelf_level_exit_v if (g.bounds.get("level") and getattr(c, "shelf_level", False)) else c.under_v   # level pinch
            if g.bounds.get("handle") and getattr(c, "mw_take_exit_v", 0.0) > 0.0:   # microwave: the handle take-out's exit speed
                v_ = float(c.mw_take_exit_v)
            segs = [linear(W[i], Rs[i], W[i + 1], Rs[i + 1], v_, ctx.prm.a_max) for i in range(len(W) - 1)]
            self.path = blend(segs, [int(round(0.5 * min(a.T, b.T))) for a, b in zip(segs[:-1], segs[1:])])[0] if len(segs) > 1 else segs[0]
            self.info = dict(self.info, shelf_exit=True)
            ctx.hand_ref = (self.path.p[-1], self.path.R[-1])
            if g.bounds.get("level") and getattr(c, "shelf_level_join", False) and c.exit_blend:   # shelf level pinch: the
                self._join_carry(k, p, blends=c.shelf_level_join_blends)  # level exit joined into the carry (a slight arc at the corner)
            return
        ctx.hand_ref = (self.path.p[-1], self.path.R[-1])
        if c.exit_blend:                                                 # the carry planned now, from the exit's end, and joined
            self._join_carry(k, p)

    def _join_carry(self, k, p, blends=None):
        """Plan the place from the exit's end (place_on._plan_place works relative to ctx.hand_ref: the object where the hand
        will have taken it) and blend the exit into it (common.paths.blend): one curve out from under the overhang and up,
        no stop between (the lift follows a curve, not sideways and then up). The overlap is the largest of
        exit_blend x the exit's steps whose joined path keeps, over the exit and as long again into the carry, the held object
        min(under_exit_margin, the unjoined chain's) and the hand min(under_margin, the chain's) - under_blend_tol from every
        other body. The place skill then runs the rest of the joined path (same length as its plan)."""
        from ..common import posed
        from ..common.paths import Path, blend
        from .place_on import PlaceInto, LiftMovePlace, LowCarryPlace, _plan_place
        ctx = self.ctx; c = ctx.ctrl
        pl = _plan_place(ctx, ctx.dest, ctx.contain, ctx.pack, p)
        cls = PlaceInto if ctx.contain else (LowCarryPlace if pl.checks.get("corner_used") else LiftMovePlace)
        E = self.path; A = Path(pl.p, pl.R, {}); p0 = E.p[0]
        pts_o, pts_h, obs_ = self._pts

        def clear(Q, a, b):
            co = min(posed.clearance(pts_o + (q - p0), obs_)[0] for q in Q[a:b])
            ch = min(posed.clearance(pts_h + q, obs_)[0] for q in Q[a:b])
            return co, ch
        win = 2 * E.T
        ro, rh = clear(np.vstack([E.p, A.p[1:]]), 0, win + 1)
        need_o = min(c.under_exit_margin, ro) - c.under_blend_tol; need_h = min(c.under_margin, rh) - c.under_blend_tol
        tried = []
        for f in (c.exit_blend if blends is None else blends):         # (a level exit's own fractions)
            ov = int(round(f * min(E.T, A.T)))
            J, starts = blend([E, A], [ov])
            co, ch = clear(J.p, 0, min(win + 1, len(J.p)))
            tried.append(dict(overlap=ov, held_mm=round(1000 * co, 1), hand_mm=round(1000 * ch, 1)))
            if co >= need_o and ch >= need_h:
                k1 = starts[1]
                self.path = Path(J.p[:k1 + 1], J.R[:k1 + 1], {}); pl.p, pl.R = J.p[k1:].copy(), J.R[k1:].copy()
                break
        self.info["carry_join"] = dict(ref_held_mm=round(1000 * ro, 1), ref_hand_mm=round(1000 * rh, 1), tried=tried)
        ctx.pre_place = cls(ctx, pl)

    def _exit(self, pre_xy, c):
        """End of the slide out: the slide reversed (to the pre-pose) when the held object and the hand keep their margins
        along it and the hand can rise at its end; else the same move turned by up to 90 deg / lengthened."""
        from ..common import posed
        from ..common import scene as S
        from ..common.rotation import rot2
        ctx = self.ctx; p_end = self.plan.p[-1]; z_out = p_end[2] + c.under_exit_lift
        sc = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        key = S.find_body(sc, ctx.target); held = sc.bodies[key].corners
        pts_o = np.vstack([held, 0.5 * (held[:-1] + held[1:])])            # held object: its geom box corners and edge midpoints
        hand = S.refine_fingers(S.refine_hand(sc, ctx.env.sim), ctx.env.sim)
        pts_h = np.vstack([q for _, q in posed.part_points(hand, closed=True)])
        if getattr(c, "tilt_exit_lens", ()) and self.plan.grasp.bounds.get("kind") in ("rim_tilt", "box_tilt"):
            pts_h = _posed_hand_points(ctx.env.sim, hand)               # a tilted / rolled hand: its mesh as posed now (the
        self._pts = (pts_o, pts_h, None)                                 # snapshot's bands are symmetric about the site)
        obs_ = posed.obstacles(S.tables_as_support(S.split_large(sc, max_extent=0.0)), skip={key, S.owner(key)})
        self._pts = (pts_o, pts_h, obs_)
        base = pre_xy - p_end[:2]; tried = []
        rise = np.arange(0.0, c.under_exit_column_h + 1e-9, 0.005)        # the held object must be able to rise straight up from the
        # exit's end (a fully open drawer's side wall is right above the bowl's edge)
        cands = [(base, scale, c.under_exit_lift) for scale in c.under_exit_scales]
        g = self.plan.grasp
        lens = tuple(getattr(c, "tilt_exit_lens", ()) or ())
        if lens and g.bounds.get("kind") in ("rim_tilt", "box_tilt") and "rim_deg" in g.bounds:
            th = np.radians(float(g.bounds["rim_deg"]))                   # tilted grasp: out along the rim direction (the exposed
            u = np.array([np.cos(th), np.sin(th)])                        # side, away from the overhang) by a fixed length first
            lifts = tuple(getattr(c, "tilt_exit_lifts", ()) or ()) or (c.under_exit_lift,)   # rising while it comes out (the
            cands = [(u * L, 1.0, h) for h in lifts for L in lens] + cands    # bowl over a low neighbour, under the drawer's floor)
        def arm_ok(ends, tilted):
            """A tilted grasp's exit (tilt_exit_lens): the wrist links keep tilt_arm_margin at the exit's middle and end."""
            if not tilted:
                return True
            from ..common.arm import arm_clearance
            Rg = self.plan.R[-1]
            return min(arm_clearance(ctx.env.sim, q, Rg, skip={key}, contacts=True)[0] for q in (ends[3], ends[-1])) >= c.tilt_arm_margin
        for ang in (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90):
            for b_, scale, lift in cands:
                d = rot2(b_, np.radians(ang)) * scale
                z_e = p_end[2] + lift                                    # (= z_out for the default lift: same floats)
                ends = [np.r_[p_end[:2] + d * s, p_end[2] + (z_e - p_end[2]) * s] for s in np.linspace(0, 1, 9)[1:]]
                co = min(posed.clearance(pts_o + (q - p_end), obs_)[0] for q in ends)
                ch = min(posed.clearance(pts_h + q, obs_)[0] for q in ends + [ends[-1] + np.r_[0, 0, c.under_exit_rise]])
                cr = min(posed.clearance(pts_o + (ends[-1] - p_end) + np.r_[0, 0, dz], obs_)[0] for dz in rise)
                tried.append((ang, scale, round(1000 * co, 1), round(1000 * ch, 1), round(1000 * cr, 1)))
                if co >= c.under_exit_margin and ch >= c.under_margin and cr >= c.under_exit_column and arm_ok(ends, b_ is not base):
                    return ends[-1], dict(exit_deg=ang, exit_scale=scale, **({"exit_len_mm": round(1000 * float(np.linalg.norm(d))), "exit_lift_mm": round(1000 * lift)} if lens else {}), held_clear_mm=tried[-1][2], hand_clear_mm=tried[-1][3],
                                          column_clear_mm=tried[-1][4])
        return np.r_[pre_xy, z_out], dict(exit_deg=None, tried=tried[:6])

    def update(self, k, p, R, gap) -> bool:
        return k >= self.k0 + self.path.T

    def reference(self, k):
        Q = self.path; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]


def _posed_hand_points(sim, hand, spacing: float = 0.006) -> np.ndarray:
    """Points of the hand as it is posed now, relative to the grip site (world axes): the vertices and face centroids of the
    hand's collision mesh(es) plus the closed fingers of posed.part_points (small, about the site). Read-only. For a tilted or
    rolled hand (under_tilt) the snapshot's hand bands (common.scene.refine_hand) are symmetric about the site in world axes and
    take the lean as a fattening on both sides (the rolled hand's far end 'under' the drawer's floor)."""
    import mujoco
    from ..common import posed
    from ..common import scene as S
    m, d = S._raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    out = [q for name, q in posed.part_points(hand, closed=True, spacing=spacing) if any(g.name == name and g.finger for g in hand.gripper)]
    for name in sorted({g.name.split(":")[0] for g in hand.gripper if not g.finger}):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0 or m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[gid]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a + k] @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid] - sp
        fa, fk = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        F = m.mesh_face[fa:fa + fk]
        out.append(V); out.append(V[F].mean(axis=1))
    return np.vstack(out)
