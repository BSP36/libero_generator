"""Drawer carry turn: the wrist turned during the carry into a drawer (CtrlParams flag `drawer_turn`, default off).

Once the ordinary place plan exists, a second plan turns the hand about the vertical so that its long side lies along the
drawer's width. The release height is the lowest at which the turned hand and the held object keep `drawer_turn_margin`
from every other body and stay inside the interior (common.enclosure). The turned plan replaces the ordinary one only
when its drop is at least `drawer_turn_gain` lower. Read-only; returns a place.Place."""
from __future__ import annotations

import numpy as np

from ...common import enclosure as EN
from ...common import posed
from ...common import scene as S
from ...common.paths import blend, linear
from ...common.rotation import rodrigues, wrap


def _held_points(Bh, site, grid: int = 3):
    g = np.linspace(-1.0, 1.0, int(grid)); out = []
    for i in range(len(Bh.geoms)):
        cc, E, H = posed.obb(Bh.corners[8 * i: 8 * i + 8])
        out += [cc + (a * H[0]) * E[0] + (b * H[1]) * E[1] + (q * H[2]) * E[2] for a in g for b in g for q in g]
    return np.array(out) - np.asarray(site, float)


def turned_place(ctx, pl, snap, dest: str, c, hang: float | None = None):
    """(Place or None, info). pl: the ordinary place plan (its start pose, goal spot, surface, cruise)."""
    from .place import Place, hang_corners
    from ...skills.scenes import drawer_frame
    info = {}
    fr = drawer_frame(ctx.env, dest)
    if fr is None:
        return None, dict(reason="no drawer frame")
    across = np.asarray(fr[4], float)[:2]
    p0 = np.asarray(pl.p[0], float); R0 = np.asarray(pl.R[0], float)
    fa = (R0 @ np.linalg.inv(quat_mat(snap.site_quat)) @ np.r_[snap.finger_axis[:2], 0.0])[:2]
    fa = fa / max(np.linalg.norm(fa), 1e-9)
    dpsi = float(wrap(np.arctan2(across[1], across[0]) - np.arctan2(fa[1], fa[0])))
    dpsi = (dpsi + np.pi / 2) % np.pi - np.pi / 2                       # the hand is symmetric under a half turn
    info["turn_deg"] = round(float(np.degrees(dpsi)), 1)
    if abs(np.degrees(dpsi)) < c.drawer_turn_min_deg:
        return None, dict(info, reason="already along the drawer's width")
    Rz = rodrigues([0.0, 0.0, dpsi]); R1 = Rz @ R0
    # the scene: every body but the held one, fixtures split into geom boxes
    boxes = S.split_large(snap, keep={ctx.tkey}, max_extent=0.0)
    obs = posed.obstacles(boxes, skip={ctx.tkey, S.owner(ctx.tkey)})
    hand = S.refine_fingers(S.refine_hand(snap, ctx.env.sim), ctx.env.sim)
    Rs0 = quat_mat(snap.site_quat)
    hand_pts = np.vstack([q for _, q in posed.part_points(hand, closed=True, spacing=0.010)])      # snapshot frame
    Bh = snap.bodies[ctx.tkey]
    held = _held_points(Bh, snap.site_pos)                               # relative to the snapshot site, world axes
    _, d = S._raw(ctx.env.sim)
    o_rel = d.xpos[ctx._tb] - snap.site_pos
    held_rigid = held.copy()                                             # (the plain plan's own model, for its drop)
    if hang is not None:                                                 # a rim-held flat object hangs from the pinch (G-06)
        held, o2 = hang_corners(held, hang, o_rel[None]); o_rel = o2[0]
    else:                                                                # a rim-held bowl tilts in the pinch: its far side up to
        sag = float(getattr(ctx, "_sag", 0.0) or 0.0)                    # reach x sin(sag) lower (as contain3d / the place plan)
        if sag > 0.0:
            reach = float(np.max(np.linalg.norm(held[:, :2], axis=1)))
            dz = reach * np.sin(np.radians(sag))
            held = np.vstack([held - np.r_[0.0, 0.0, f * dz] for f in (0.0, 0.5, 1.0)])
            info["sag_mm"] = round(1000 * dz, 1)
    # snapshot-frame points -> the frame at the place start (R0) -> turned
    M0 = (R0 @ Rs0.T)
    hand0 = hand_pts @ M0.T; held0 = held @ M0.T; o0 = M0 @ o_rel
    keys = {k for k in snap.bodies if S.owner(k).startswith(fr_fixture(dest))}
    pts1 = np.vstack([hand0, held0]) @ Rz.T                              # turned, relative to the site
    held_low = float((held0 @ Rz.T)[:, 2].min())
    o1 = (Rz @ o0)[:2]
    lb, ub = np.asarray(fr[0], float), np.asarray(fr[1], float)          # LIBERO's region box (In: the origin inside it)
    ins = c.drawer_setdown_inset
    xs = np.linspace(lb[0] + ins, ub[0] - ins, c.drawer_turn_grid[0]); ys = np.linspace(lb[1] + ins, ub[1] - ins, c.drawer_turn_grid[1])
    spots = [np.asarray(pl.obj_goal_xy, float)] + [np.array([x, y]) for x in xs for y in ys]
    enc = EN.interior_box(boxes, np.r_[0.5 * (lb[:2] + ub[:2]), float(pl.surface_z) + 0.005], skip={ctx.tkey, S.owner(ctx.tkey)},
                          keys=keys or None)
    info["interior"] = None if enc is None else enc.summary()["size_mm"]

    def clear_at(xy, z, margin):
        W = np.r_[xy, z] + pts1
        dist, j = posed.clearance(W, obs)
        if dist < margin:
            return False, obs[3][j] if j >= 0 else ""
        if enc is not None and EN.inside_margin(W, enc) < c.drawer_turn_inside:
            return False, "outside the interior"
        return True, ""
    z_top = float(max(pl.z_cruise, p0[2])) + c.drawer_turn_zsearch
    best = None; why_best = ""
    land = None
    if hang is not None and c.drawer_turn_land:                          # a hanging plate falls flat about its lowest point,
        hl = held0 @ Rz.T; i_low = int(np.argmin(hl[:, 2])); L_rel = hl[i_low, :2]   # toward the pinch side: it must end with its
        r_flat = 0.5 * float(np.max(np.ptp((held_rigid @ M0.T)[:, :2], axis=0)))       # origin in the region and its disc inside
        ring = np.c_[np.cos(np.linspace(0, 2 * np.pi, 24, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False))]

        def land(sx):
            Lw = sx + L_rel; dv = sx - Lw; n = float(np.linalg.norm(dv))
            dv = dv / n if n > 1e-4 else -(Rz @ o0)[:2] / max(float(np.linalg.norm((Rz @ o0)[:2])), 1e-9)
            f = Lw + r_flat * dv
            if not (np.all(f >= lb[:2] + ins) and np.all(f <= ub[:2] - ins)):
                return False, f
            if enc is not None:
                W = np.c_[f + r_flat * ring, np.full(len(ring), enc.origin[2] + enc.lo[2] + 0.01)]
                if EN.inside_margin(W, enc) < c.drawer_turn_land_margin:
                    return False, f
            return True, f
        info["plate_radius_mm"] = round(1000 * r_flat, 1)
    n_land = 0
    for q in spots:                                                      # the spot whose turned release is the lowest
        sx = q - o1; z = z_top; z_rel = None; why = ""
        ok_l = True
        if land is not None:                                             # a preference, not a requirement (the 139 mm plate
            ok_l, _ = land(sx)                                           # rarely fits the 152 mm drawer exactly)
            n_land += int(ok_l)
        step = 2.0 * c.drawer_turn_margin + 0.001                         # a blocked band is >= 2 margins (+ the body) thick:
        while z > float(pl.surface_z) - 0.05:                            # coarse steps skip none; then bisect to 1 mm
            ok, why_ = clear_at(sx, z, c.drawer_turn_margin)
            if not ok:
                why = why_; break
            z_rel = z; z -= step
        if z_rel is not None and z > float(pl.surface_z) - 0.05:
            lo_, hi_ = z, z_rel
            while hi_ - lo_ > 0.001:
                mid = 0.5 * (lo_ + hi_)
                if clear_at(sx, mid, c.drawer_turn_margin)[0]:
                    hi_ = mid
                else:
                    lo_ = mid
            z_rel = hi_
        if z_rel is not None and (best is None or (not ok_l, z_rel) < (not best[3], best[1] - 1e-9)):
            best = (q, z_rel, why, ok_l)
        elif z_rel is None:
            why_best = why_best or why
    if land is not None:
        info["landing_spots"] = n_land
    if best is None:
        return None, dict(info, reason="no clear release above any spot", binding=why_best)
    obj_goal, z_rel, why, ok_land = best
    info["lands_inside"] = bool(ok_land)
    site_goal_xy = obj_goal - o1
    drop = z_rel + held_low - float(pl.surface_z)
    drop0 = float(pl.z_end) + float((held_rigid @ M0.T)[:, 2].min()) - float(pl.surface_z)
    info.update(obj_goal=np.round(obj_goal, 4).tolist(), z_release=round(z_rel, 4), drop_mm=round(1000 * drop, 1),
                drop_plain_mm=round(1000 * drop0, 1), release_binding=why)
    if drop > drop0 - c.drawer_turn_gain:
        return None, dict(info, reason="no lower drop than the plain plan")
    z_top = max(float(max(pl.z_cruise, p0[2])), z_rel)
    prm = ctx.prm
    for raise_ in c.drawer_turn_raises:                                  # the carry: lift, turn-and-move, lower (joined)
      zc = z_top + raise_
      A = linear(p0, R0, np.r_[p0[:2], zc], R0, prm.v_max, prm.a_max, kind=prm.timing)
      B = linear(np.r_[p0[:2], zc], R0, np.r_[site_goal_xy, zc], R1, prm.v_max, prm.a_max, kind=prm.timing, w=prm.w_max)
      C = linear(np.r_[site_goal_xy, zc], R1, np.r_[site_goal_xy, z_rel], R1, c.drawer_turn_v_down, prm.a_max, kind=prm.timing)
      for f1, f2 in c.drawer_turn_blends:                                # corners cut less until the lowering stays clear
        ov = [int(f1 * min(A.T, B.T)), int(f2 * min(B.T, C.T))]
        J, starts = blend([A, B, C], ov)
        worst = (np.inf, "")
        for k in range(0, len(J.p), 2):
            if np.linalg.norm(J.p[k] - p0) < c.drawer_turn_start_zone:  # leaving the support (the object touches it)
                continue
            dR = J.R[k] @ R0.T
            pts = hand0 if k < starts[1] else np.vstack([hand0, held0])   # the lift: the hand only (a hanging plate's model
            W = J.p[k] + pts @ dR.T                                       # overlaps the table it is still lying on)
            dist, j = posed.clearance(W, obs)
            if dist < worst[0]:
                worst = (dist, obs[3][j] if j >= 0 else "")
        info.setdefault("tried", []).append(dict(raise_mm=round(1000 * raise_), blend=[f1, f2], clear_mm=round(1000 * worst[0], 1), binding=worst[1]))
        if worst[0] >= c.drawer_turn_path_margin:
            T = len(J.p) - 1
            out = Place(p=J.p, R=J.R, T=T, t_h=int(starts[1]), T_h=int(B.T), T_v=int(A.T), t_d=int(starts[2]), T_d=int(C.T),
                        z_cruise=float(zc), z_end=float(z_rel), goal_xy=np.asarray(site_goal_xy, float), obj_goal_xy=obj_goal,
                        surface_z=float(pl.surface_z), mode="drop", profile=pl.profile,
                        checks=dict(pl.checks, drawer_turn=dict(info, used=True, path_clear_mm=round(1000 * worst[0], 1))))
            return out, dict(info, used=True)
    return None, dict(info, reason="no clear turned carry")


def fr_fixture(dest: str) -> str:
    for suf in ("_top_region", "_middle_region", "_bottom_region", "_region"):
        if dest.endswith(suf):
            return dest[: -len(suf)]
    return dest


def quat_mat(q):
    from ...common.rotation import quat_xyzw_to_mat
    return quat_xyzw_to_mat(q)
