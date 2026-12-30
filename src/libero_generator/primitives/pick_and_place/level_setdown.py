"""Set-down after a level pinch (CtrlParams flag `shelf_level_setdown`, default off).

Once the ordinary place plan exists, a second plan turns the level hand about the vertical so that the hand body is
behind the object, seen from the goal. Over the turns (`shelf_level_sd_turns`) and spots (`shelf_level_sd_spots`), the
lowest release at which the hand and the held object keep `shelf_level_sd_margin` wins. It is taken only when its release
is at least `shelf_level_sd_gain` lower than the plain plan's. Read-only; returns a place.Place (mode 'drop')."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.paths import blend, linear
from ...common.rotation import rodrigues, wrap
from .drawer_turn import _held_points


def level_setdown(ctx, pl, snap, c):
    """(Place or None, info). pl: the ordinary place plan (start pose, goal spot, surface, cruise)."""
    from ...skills.slide_out import _posed_hand_points
    import mujoco
    info = {}
    m, d = S._raw(ctx.env.sim)
    p0 = np.asarray(pl.p[0], float); R0 = np.asarray(pl.R[0], float)
    hand = S.refine_fingers(S.refine_hand(snap, ctx.env.sim), ctx.env.sim)
    hand_pts = _posed_hand_points(ctx.env.sim, hand, spacing=0.010)       # relative to the site, world axes, as posed now
    Bh = snap.bodies[ctx.tkey]
    held = _held_points(Bh, snap.site_pos)
    o_rel = d.xpos[ctx._tb] - snap.site_pos
    hc = hand_pts[:, :2].mean(0)                                          # the hand body lies behind the pads: approach = -that
    if float(np.linalg.norm(hc)) < 1e-3:
        return None, dict(reason="no approach direction")
    a_now = -hc / float(np.linalg.norm(hc))
    base = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")][:2]
    goal = np.asarray(pl.obj_goal_xy, float)
    radial = goal - base; radial = radial / max(float(np.linalg.norm(radial)), 1e-9)
    psi0 = float(wrap(np.arctan2(radial[1], radial[0]) - np.arctan2(a_now[1], a_now[0])))
    turns = sorted({round(float(wrap(psi0 + np.radians(t))), 4) for t in c.shelf_level_sd_turns}, key=lambda x: abs(x))
    info["radial_turn_deg"] = round(float(np.degrees(psi0)), 1)
    boxes = S.split_large(snap, keep={ctx.tkey}, max_extent=0.0)
    tables = {k for k in boxes.bodies if "table" in S.owner(k)}              # the table (a plane under the release) vs every other body
    obs = posed.obstacles(boxes, skip={ctx.tkey, S.owner(ctx.tkey)} | tables)
    obs_t = posed.obstacles(boxes, skip={k for k in boxes.bodies if k not in tables})
    surface = float(pl.surface_z)
    sp = float(c.shelf_level_sd_spot)
    spots = [goal] + [goal + sp * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    z_top = float(max(pl.z_cruise, p0[2])) + 0.05
    z_floor = float(min(Bh.lo[2], p0[2] - 0.30))
    cand = []

    def clear_at(pts, xy, z):                                           # (the plant runs up to ~1 cm off the plan: a wide margin to
        W = np.r_[xy, z] + pts                                           # the neighbours, a small one to the table under the release)
        return (posed.clearance(W, obs)[0] >= c.shelf_level_sd_side_margin
                and (not len(obs_t[0]) or posed.clearance(W, obs_t)[0] >= c.shelf_level_sd_margin))

    region = _goal_region(ctx, snap)
    for dpsi in turns:
        Rz = rodrigues([0.0, 0.0, dpsi])
        pts = np.vstack([hand_pts, held]) @ Rz.T
        o1 = (Rz @ o_rel)[:2]
        held_low = float((held @ Rz.T)[:, 2].min())
        for q in spots:
            if region is not None and not (np.all(q >= region[0]) and np.all(q <= region[1])):
                continue
            sx = q - o1; z = z_top; z_rel = None
            step = 2.0 * c.shelf_level_sd_margin + 0.001
            while z > z_floor:
                if not clear_at(pts, sx, z):
                    break
                z_rel = z; z -= step
            if z_rel is None:
                continue
            lo_, hi_ = z, z_rel
            while hi_ - lo_ > 0.001:
                mid = 0.5 * (lo_ + hi_)
                if clear_at(pts, sx, mid):
                    hi_ = mid
                else:
                    lo_ = mid
            z_rel = hi_
            drop = z_rel + held_low - surface
            cand.append((round(drop, 3), abs(dpsi), dpsi, q, z_rel, sx))
    if not cand:
        return None, dict(info, reason="no clear release")
    drop0 = float(pl.z_end) + float(held[:, 2].min()) - surface
    info["drop_plain_mm"] = round(1000 * drop0, 1)
    cand.sort(key=lambda r: (r[0], r[1]))                                # the lowest release first (3 mm bins), then the smaller turn
    for drop, _, dpsi, obj_goal, z_rel, site_goal_xy in cand[:c.shelf_level_sd_tries]:
        if drop > drop0 - c.shelf_level_sd_gain:
            break
        info.update(turn_deg=round(float(np.degrees(dpsi)), 1), drop_mm=round(1000 * drop, 1), obj_goal=np.round(obj_goal, 4).tolist())
        out = _carry(ctx, c, pl, p0, R0, dpsi, obj_goal, z_rel, site_goal_xy, np.vstack([hand_pts, held]), obs, obs_t, surface, info)
        if out is not None:
            return out, dict(info, used=True)
    return None, dict(info, reason="no clear turned carry" if cand[0][0] <= drop0 - c.shelf_level_sd_gain else "no lower release than the plain plan")


def _carry(ctx, c, pl, p0, R0, dpsi, obj_goal, z_rel, site_goal_xy, pts0, obs, obs_t, surface, info):
    """lift -> turn-and-move -> lower, joined and checked posed; a place.Place or None."""
    from .place import Place
    Rz = rodrigues([0.0, 0.0, dpsi]); R1 = Rz @ R0
    prm = ctx.prm
    for raise_ in c.shelf_level_sd_raises:
        zc = max(float(pl.z_cruise), z_rel + 0.02, float(p0[2])) + raise_
        A = linear(p0, R0, np.r_[p0[:2], zc], R0, prm.v_max, prm.a_max, kind=prm.timing)
        B = linear(np.r_[p0[:2], zc], R0, np.r_[site_goal_xy, zc], R1, prm.v_max, prm.a_max, kind=prm.timing, w=prm.w_max)
        C = linear(np.r_[site_goal_xy, zc], R1, np.r_[site_goal_xy, z_rel], R1, c.shelf_level_sd_v_down, prm.a_max, kind=prm.timing)
        for f1, f2 in c.shelf_level_sd_blends:
            ov = [int(f1 * min(A.T, B.T)), int(f2 * min(B.T, C.T))]
            J, starts = blend([A, B, C], ov)
            worst = np.inf
            for k in range(0, len(J.p), 2):
                if np.linalg.norm(J.p[k] - p0) < c.shelf_level_sd_start_zone:   # the start: next to the shelf it came out of
                    continue
                dR = J.R[k] @ R0.T; W = J.p[k] + pts0 @ dR.T
                worst = min(worst, posed.clearance(W, obs)[0],
                            (posed.clearance(W, obs_t)[0] if len(obs_t[0]) else np.inf) + c.shelf_level_sd_path_margin - c.shelf_level_sd_margin)
            info.setdefault("tried", []).append(dict(turn=round(float(np.degrees(dpsi))), raise_mm=round(1000 * raise_), blend=[f1, f2], clear_mm=round(1000 * worst, 1)))
            if worst >= c.shelf_level_sd_path_margin:
                T = len(J.p) - 1
                return Place(p=J.p, R=J.R, T=T, t_h=int(starts[1]), T_h=int(B.T), T_v=int(A.T), t_d=int(starts[2]), T_d=int(C.T),
                             z_cruise=float(zc), z_end=float(z_rel), goal_xy=np.asarray(site_goal_xy, float), obj_goal_xy=np.asarray(obj_goal, float),
                             surface_z=surface, mode="drop", profile=pl.profile,
                             checks=dict(pl.checks, level_setdown=dict(info, used=True, path_clear_mm=round(1000 * worst, 1))))
    return None


def _goal_region(ctx, snap):
    """(lo, hi) of the destination's table region (LIBERO's site box, as _plan_place resolves it) shrunk by 1 cm, or None."""
    try:
        from ...skills.place_on import resolve_destination
        from ...skills.scenes import inner_env
        e = inner_env(ctx.env, "object_sites_dict")
        dkey, xy, _, kind = resolve_destination(ctx.env, snap, ctx.dest)
        if kind != "region" or dkey is not None:
            return None
        size = np.asarray(e.object_sites_dict[ctx.dest].size, float)[:2]
        return np.asarray(xy, float)[:2] - size + 0.01, np.asarray(xy, float)[:2] + size - 0.01
    except Exception:  # noqa: BLE001
        return None
