"""Rim grasp of an object lying inside an open drawer (pick_and_place grasp target 'drawer').

The gripper is checked in 3-D (common.posed) over the rim angle, the finger-axis offset from the radial direction
(`drawer_yaws`), the tilt about the rim tangent at the grasp and at the pre-pose (`drawer_tilts`, `drawer_tilts_pre`) and
the pre-pose height (`drawer_rises`). The approach is common.approach's plan to the pre-pose joined to a straight move
down into the grasp. Admissible: the joined path keeps `drawer_margin` to every other body and the wrist links keep
`drawer_arm_margin`. Applies only when the target rests on a drawer (`drawer_support`)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import Grasp, Plan, orientation_target, plan_grasp
from ...common.grasp_rim import rim_points, wall_radius
from ...common.paths import Path, blend, linear
from ...common.rotation import quat_xyzw_to_mat, rodrigues, rot2, wrap
from ...common.timing import axis_limits
from .rim_pitch import _finger_points, _gaps, pitched
from .under import _rim_clear


def drawer_support(sim, key: str):
    """The drawer the target rests on: {body, joint, axis} of the first body with a slide joint (the body or an ancestor) whose
    geoms touch the target's geoms in the current contacts, or None (read-only)."""
    import mujoco
    m, d = S._raw(sim)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, S.owner(key))
    if tb < 0:
        return None
    root = int(m.body_rootid[tb])
    mine = {g for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == root}
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 in mine) == (c.geom2 in mine):
            continue
        b = int(m.geom_bodyid[c.geom2 if c.geom1 in mine else c.geom1])
        while b > 0:
            for j in range(int(m.body_jntadr[b]), int(m.body_jntadr[b]) + int(m.body_jntnum[b])):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                    a = d.xmat[b].reshape(3, 3) @ m.jnt_axis[j]
                    return dict(body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), joint=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j),
                                axis=np.round(a, 3).tolist(), q=round(float(d.qpos[m.jnt_qposadr[j]]), 4))
            b = int(m.body_parentid[b])
    return None


def plan_drawer(ctx, key: str, prm, c, var):
    """(Plan, info) or (None, info)."""
    import time
    t0 = time.perf_counter()
    sim = ctx.env.sim; sc = ctx.scene
    boxes = S.tables_as_support(S.split_large(sc, keep={key}, max_extent=0.0))
    hand = S.refine_fingers(S.refine_hand(sc, sim), sim)
    R0 = quat_xyzw_to_mat(sc.site_quat)
    B = boxes.bodies[key]; top = float(B.hi[2])
    ang, rad, centre, handles = rim_points(B, top)
    if len(ang) < 6:
        return None, dict(reason="no rim")
    palm = min((p.z_lo for p in boxes.gripper if not p.finger), default=0.06)
    z = float(max(top + c.rim_palm_clear - palm, top - c.rim_depth - boxes.pad_center_dz, boxes.support_z + prm.floor_clear - boxes.tip_dz))
    obs_all = posed.obstacles(boxes, skip={key})
    sel = np.linalg.norm(obs_all[0][:, :2] - centre, axis=1) - np.linalg.norm(obs_all[2], axis=1) < c.drawer_near   # the candidate
    obs = (obs_all[0][sel], obs_all[1][sel], obs_all[2][sel], [k for k, f in zip(obs_all[3], sel) if f])   # scan: boxes near the target
    hand_pts = np.vstack([q for name, q in posed.part_points(hand, closed=False, spacing=0.006)
                          if not any(g.name == name and g.finger for g in hand.gripper)])
    gap_open = hand.pad_gap + 2 * max(0.0, S.Q_OPEN - hand.finger_q)
    open_pts = np.vstack([hand_pts, _finger_points(hand, gap_open, spacing=0.006)])
    tips = [q for q in hand.gripper if q.finger and ("tip" in q.name or "pad" in q.name)] or [q for q in hand.gripper if q.finger]
    fin = (0.5 * hand.pad_gap, max(q.eu for q in tips), max(q.ew for q in tips))
    ring = centre + float(np.median(rad)) * np.c_[np.cos(np.radians(np.arange(360.0))), np.sin(np.radians(np.arange(360.0)))]
    need_r = c.under_wall_half + c.under_rim_margin
    fa0 = hand.finger_axis[:2]; a0 = float(np.arctan2(fa0[1], fa0[0]))
    base = np.asarray(ctx._base_xy(), float)
    enc, zs, yaws = None, [(z, 0.0)], c.drawer_yaws
    if getattr(c, "drawer_interior", False):                             # drawer_interior: fingers inside the interior, wide
        from .drawer_interior import enclosure_at, grasp_heights         # wrist search, a grasp raised over the walls
        enc = enclosure_at(boxes, key)
        zs = grasp_heights(z, enc, hand, top, palm, c); yaws = c.drawer_yaws_wide

    coarse_hand = np.vstack([q for name, q in posed.part_points(hand, closed=False, spacing=0.012)
                             if not any(g.name == name and g.finger for g in hand.gripper)])
    coarse_pts = np.vstack([coarse_hand, _finger_points(hand, gap_open, spacing=0.012)])

    def posed_clear(p, R):
        """Clearance of the open gripper at (p, R); the coarse point grid first (its clearance is never smaller than the
        fine grid's, so a coarse rejection is a fine one)."""
        M = (R @ R0.T).T
        Wc = p + coarse_pts @ M
        if min(posed.clearance(Wc, obs)[0], float(Wc[:, 2].min()) - boxes.support_z) < c.drawer_margin:
            return -1.0, "coarse"
        W = p + open_pts @ M
        clr, j = posed.clearance(W, obs)
        if enc is not None and clr >= c.drawer_margin:                     # drawer_interior: both fingers (and the hand below
            from ...common.enclosure import inside_margin                  # the rim) inside the drawer's interior
            if inside_margin(W, enc) < c.drawer_inside_margin:
                return -3.0, "inside"
        return min(clr, float(W[:, 2].min()) - boxes.support_z), (obs[3][j] if j >= 0 else "support")

    tb = boxes.bodies[key]                                               # the hand (not the fingers) against the target itself: a
    obs_t = posed.obstacles(replace(boxes, bodies={key: tb}))            # tilt dips one end of the 21 cm hand
    def target_clear(p, R):
        return posed.clearance(p + hand_pts @ (R @ R0.T).T, obs_t)[0]

    combos = []                                                          # every candidate with its cost (known before any check)
    for deg in range(0, 360, 5):
        th = np.radians(deg); u = np.array([np.cos(th), np.sin(th)])
        if len(handles) and np.min(np.abs(wrap(handles - th))) < np.radians(35):
            continue
        near = np.abs(wrap(ang - th)) < np.radians(25)
        if not near.any():
            continue
        for zg, zr in zs:                                                # (drawer_interior: raised heights; off: (z, 0) only)
          r_w = wall_radius(B, centre, u, zg + boxes.pad_center_dz, top)
          r = r_w if r_w is not None and abs(r_w - float(np.median(rad[near]))) < 0.01 else float(np.median(rad[near]))
          xy = centre + r * u
          reach = max(0.0, float(np.linalg.norm(xy - base) - np.linalg.norm(centre - base)))
          far = max(0.0, float(np.linalg.norm(xy - base)) - c.rim_reach_soft)
          for dy in yaws:
            uf = rot2(u, np.radians(dy))
            if dy != 0 and _rim_clear(ring, fin, uf, [xy]) < need_r:
                continue                                                 # a finger would come down onto the rim
            d = float(wrap(np.arctan2(uf[1], uf[0]) - a0)); d = (d + np.pi / 2) % np.pi - np.pi / 2   # half-turn symmetric
            for beta in c.drawer_tilts:
                for alpha in c.drawer_tilts_pre:
                    for rise in c.drawer_rises:
                        cost = (abs(np.degrees(d)) + c.drawer_w_tilt * abs(beta) + c.drawer_w_tilt_pre * abs(alpha) + c.drawer_w_rise * 1000 * rise
                                + c.rim_w_reach * 1000 * reach + c.rim_w_far * 1000 * far)
                        if zr > 0.0:
                            cost += c.drawer_w_raise * 1000 * zr
                        combos.append((cost, deg, dy, beta, alpha, rise, xy, uf, d, zg))
    combos.sort(key=lambda q: q[0])                                      # stable: ties in enumeration order
    t_scan = time.perf_counter() - t0
    tried = []; rej = {}; best = (-1.0, None); memo_g = {}; memo_d = {}; memo_t = {}; n_ok = 0
    prm_g = replace(prm, palm_clear=c.rim_palm_clear)
    from ...common.arm import arm_clearance
    for cost, deg, dy, beta, alpha, rise, xy, uf, d, z in combos:
        Ry = orientation_target(R0, d, prm.level)
        ax = np.cross([0.0, 0.0, 1.0], np.r_[uf, 0.0]); ax = ax / np.linalg.norm(ax)
        Rg = rodrigues(ax * np.radians(beta)) @ Ry; Rp = rodrigues(ax * np.radians(alpha)) @ Ry
        pg = np.r_[xy, z]; pre = pg + np.r_[0.0, 0.0, rise]
        kg = (deg, dy, beta) if enc is None else (deg, dy, beta, z)
        kt = kg[:2] if enc is None else (deg, dy, z)
        if kt not in memo_t:                                             # the upright grasp's palm sits at the rim (clearance ~0):
            memo_t[kt] = min(target_clear(pg, Ry), 0.0) - c.drawer_target_tol   # a tilt may not bring the hand lower
        need_t = memo_t[kt]
        if kg not in memo_g:
            memo_g[kg] = posed_clear(pg, Rg)
            sh = np.r_[uf, 0.0] * c.drawer_target_shift                   # ... also with the hand that far toward the object's centre
            if memo_g[kg][0] >= c.drawer_margin and min(target_clear(pg, Rg), target_clear(pg - sh, Rg)) < need_t:
                memo_g[kg] = (-2.0, "target")                          # (tracking error at the arrival)
            if memo_g[kg][0] > best[0]:
                best = (memo_g[kg][0], (deg, dy, beta, memo_g[kg][1]))
        if memo_g[kg][0] < c.drawer_margin:
            rej["grasp"] = rej.get("grasp", 0) + 1; continue
        kd = kg + (alpha, rise)
        if kd not in memo_d:
            down = linear(pre, Rp, pg, Rg, c.drawer_v, prm.a_max)
            memo_d[kd] = min(posed_clear(q, Rq)[0] if target_clear(q, Rq) >= need_t else -2.0 for q, Rq in zip(down.p, down.R))
        if memo_d[kd] < c.drawer_margin:
            rej["down"] = rej.get("down", 0) + 1; continue
        n_ok += 1
        if n_ok > c.drawer_tries:
            break
        rec = dict(rim_deg=int(deg), yaw_off=float(dy), tilt=float(beta), tilt_pre=float(alpha), rise_mm=round(1000 * rise), cost=round(float(cost), 1))
        if enc is not None:
            rec["grasp_z"] = round(float(z), 4)
        arm = min(arm_clearance(sim, q, Rq, skip={key}, contacts=True)[0] for q, Rq in ((pre, Rp), (pg, Rg)))
        rec["arm_mm"] = round(1000 * arm, 1)
        if arm < c.drawer_arm_margin:
            tried.append(rec); continue
        g_pre = Grasp(target=key, xy=xy, z=float(pre[2]), z_pre=float(pre[2]), finger_axis=np.r_[uf, 0.0], width=0.0,
                      height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d)
        if c.drawer_approach == "line":                                  # straight to the pre-pose (yaw and tilt on the way),
            p0 = sc.site_pos.copy(); vh, ah = axis_limits(prm, pre - p0)  # the 3-D check below decides how early the down starts
            A = linear(p0, R0, pre, Rp, vh, ah, kind=prm.timing, w=prm.w_max)
            n = A.T + 1
            p1 = Plan(p=A.p, R=A.R, T_h=A.T, T=A.T, stages=[(0, A.T, float(pre[2] - p0[2]))], grasp=g_pre,
                      profile=dict(t=np.arange(n, dtype=float), s=np.linalg.norm(A.p[:, :2] - p0[:2], axis=1), xy=A.p[:, :2],
                                   req=np.full(n, np.nan), ground=np.full(n, np.nan), binding=[""] * n), checks=dict(approach="line"))
        else:                                                            # common.approach to the pre-pose (column model)
            p1 = plan_grasp(boxes, key, prm_g, var, grasp=g_pre)
            A = Path(p1.p, pitched(p1.R, uf, np.radians(alpha)) if alpha != 0 else p1.R, {})
        D = linear(A.p[-1], A.R[-1], pg, Rg, c.drawer_v, prm.a_max)
        gaps_fn = lambda T: _gaps(T, gap_open, 0.01, c.close_profile, c.close_rate)
        ok = None
        for f in c.drawer_blend:
            J, starts = blend([A, D], [int(round(f * min(A.T, D.T)))])
            gaps = gaps_fn(J.T)
            cl, where = np.inf, None
            hand_c = coarse_pts[: len(coarse_hand)]
            for lag in sorted({0, int(c.drawer_lag)}):                   # coarse grid first: a coarse rejection is a fine one
                for k in range(len(J.p)):
                    q = np.r_[J.p[max(k - lag, 0), :2], J.p[k, 2]]
                    W = q + np.vstack([hand_c, _finger_points(hand, float(gaps[k]), spacing=0.012)]) @ (J.R[k] @ R0.T).T
                    dd = min(posed.clearance(W, obs_all)[0], float(W[:, 2].min()) - boxes.support_z)
                    if dd < c.drawer_margin and dd < cl:
                        cl, where = dd, (k, lag, "coarse")
            for lag in (sorted({0, int(c.drawer_lag)}) if cl >= c.drawer_margin else ()):   # the hand's horizontal lag behind its vertical motion
                for k in range(len(J.p)):                                # (xy ~5 steps behind, z ~1: the joined corner
                    q = np.r_[J.p[max(k - lag, 0), :2], J.p[k, 2]]       # is cut and the hand meets the drawer's wall top)
                    pts = np.vstack([hand_pts, _finger_points(hand, float(gaps[k]), spacing=0.006)])
                    W = q + pts @ (J.R[k] @ R0.T).T
                    dd, j = posed.clearance(W, obs_all); dd = min(dd, float(W[:, 2].min()) - boxes.support_z)
                    if dd < cl:
                        cl, where = dd, (k, lag, obs_all[3][j] if j >= 0 else "support")
                    if target_clear(q, J.R[k]) < need_t:
                        cl, where = -1.0, (k, lag, "target")
            if cl >= c.drawer_margin:
                ok = (J, starts, f, cl, where); break
            rec.setdefault("blend_rej", []).append(dict(f=f, clear_mm=round(1000 * cl, 1), where=str(where)))
        if ok is None:
            tried.append(rec); continue
        J, starts, f, cl, where = ok
        rec.update(blend=f, path_clear_mm=round(1000 * cl, 1), binding=str(where))
        g = Grasp(target=key, xy=xy, z=z, z_pre=float(pre[2]), finger_axis=np.r_[uf, 0.0], width=0.01, contact_width=0.01,
                  height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d,
                  bounds=dict(kind="rim_drawer", feasible=True, **rec))
        plan = Plan(p=J.p, R=J.R, T_h=p1.T_h, T=len(J.p) - 1, stages=p1.stages + [(int(starts[1]), int(D.T), float(z - pre[2]))], grasp=g, profile=p1.profile,
                    checks=dict(p1.checks, drawer=True, T_down=D.T, starts=starts))
        tried.append(rec)
        return plan, dict(rec, combos=len(combos), passed=n_ok, tried=len(tried), rejected=rej, tilt_deg=float(beta),
                          t_scan_s=round(t_scan, 1), t_plan_s=round(time.perf_counter() - t0, 1))
    info = dict(reason="no admissible drawer rim grasp", combos=len(combos), passed=n_ok, tried=tried[:10], rejected=rej,
                best_grasp_mm=round(1000 * best[0], 1), best_grasp=best[1])
    if enc is not None:                                                  # drawer_interior
        info.update(interior=enc.summary(), heights=[round(float(q), 4) for q, _ in zs])
    return None, info


def carry_requirement(ctx, snap, boxes, held: str, start_zone: float, sag_deg: float, c):
    """(roots, fn) for place.plan_place's req3 (the lift out of the drawer and the turn toward the plate as
    one smooth curve). The drawer's fixture (every body of its root, e.g. the whole wooden cabinet) leaves the column model,
    which makes each of its boxes a column to the floor: the held bowl has to be at the cabinet top + margin before it can
    move 12 mm sideways, so the place lifts 12 cm straight up, slows to ~2 mm/step and only then turns. Here the held
    object (its geom boxes posed with the hand's translation, hanging lower by up to reach x sin(sag_deg), the place's sag
    allowance) and the hand keep `drawer_carry_margin` from the fixture's oriented geom boxes in 3-D; fn(xy) gives the lowest
    site height that does so at each route point (bisection, every `drawer_carry_every`-th point, the max of the
    neighbours in between; the start zone is free as in the column model)."""
    import mujoco
    m, _ = S._raw(ctx.env.sim)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ctx.drawer["body"])
    root = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b]))
    roots = {S.owner(k).split("~")[0] for k in boxes.bodies if S.owner(k).split("~")[0].startswith(root)} or {root}
    fix = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k).split("~")[0] in roots})
    obs = posed.obstacles(fix)
    if len(obs[0]) == 0:
        return roots, lambda xy: (np.full(len(xy), -np.inf), "")
    site = np.asarray(snap.site_pos, float)
    hand = S.refine_hand(snap, ctx.env.sim)
    pts_h = np.vstack([q for _, q in posed.part_points(hand, closed=True, spacing=0.012)])
    Bh = snap.bodies[held]; g = np.linspace(-1.0, 1.0, int(c.drawer_carry_grid))
    pts_o = []
    for i in range(len(Bh.geoms)):                                      # each geom box of the held object: a 3x3x3 point grid
        cc, E, H = posed.obb(Bh.corners[8 * i: 8 * i + 8])
        pts_o += [cc + (a * H[0]) * E[0] + (bb * H[1]) * E[1] + (q * H[2]) * E[2] for a in g for bb in g for q in g]
    pts_o = np.array(pts_o) - site
    reach = float(np.max(np.linalg.norm(pts_o[:, :2], axis=1)))
    sag = reach * np.sin(np.radians(sag_deg))
    pts = np.vstack([pts_h] + [pts_o - np.r_[0.0, 0.0, f * sag] for f in (0.0, 0.5, 1.0)])
    mg = c.drawer_carry_margin

    def clear(q, z):
        return posed.clearance(np.r_[q, z] + pts, obs)[0] >= mg

    cache = {}
    step = 2.0 * mg                                                     # a blocked band is >= 2 margins thick: none is skipped

    def fn(xy):
        xy = np.asarray(xy, float); n = len(xy); out = np.full(n, -np.inf)
        idx = sorted(set(range(0, n, max(int(c.drawer_carry_every), 1))) | {n - 1})
        z0 = float(site[2]); val = {}
        for i in idx:
            q = xy[i]
            if np.linalg.norm(q - xy[0]) < start_zone:
                val[i] = -np.inf; continue
            key = (round(float(q[0]), 3), round(float(q[1]), 3))         # routes share points (1 mm cells)
            if key in cache:
                val[i] = cache[key]; continue
            hi = z0 + c.drawer_carry_hmax                              # down from the top until blocked (the space under the
            if not clear(q, hi):                                         # drawer's protruding part is free but not reachable)
                val[i] = cache[key] = hi; continue
            lo = None
            for zz in np.arange(hi - step, z0 - c.drawer_carry_hmin - 1e-9, -step):
                if not clear(q, zz):
                    lo = zz; break
                hi = zz
            if lo is None:
                val[i] = cache[key] = -np.inf; continue
            for _ in range(5):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if clear(q, mid) else (mid, hi)
            val[i] = cache[key] = hi
        for a, bb in zip(idx[:-1], idx[1:]):
            out[a: bb + 1] = np.maximum(out[a: bb + 1], max(val[a], val[bb]))
        return out, "drawer3d"
    return roots, fn


def carry_curve(pl, prm, c, var=None):
    """The place path after a drawer grasp as one curve (a sharp lift-to-carry corner decelerates to ~2 mm/step):
    a vertical lift h_v, a quarter circle of radius R1 into the cruise at zc, the cruise, a quarter circle of radius R2 down
    into a vertical set-down over the goal, along the place plan's route; timed along the 3-D path with one speed law
    (place.corner_timing: acceleration and speed limits, at most sqrt(corner_an R) in the arcs), so the speed along the path
    does not fall at the corners. For each (R1, R2) on a grid the lowest h_v / zc that keeps the curve above the place
    plan's requirement profile (drawer.carry_requirement + the column model for the rest) is taken; the cruise may rise
    above the place plan's (the reference dataset carries 3-9 cm higher). The fastest pair wins, ties to the larger radii. None when nothing fits."""
    from .place import _fillet, corner_timing
    from ...common.timing import peak_speed
    if var is not None:                                                  # the variation as in the place plan: speed scale and
        from ...common.variation import scaled                           # extra lift (the route bow is the plan's own)
        prm = scaled(prm, var["speed"])
    extra = float(var.get("lift_extra", 0.0)) if var is not None else 0.0
    xy = np.asarray(pl.profile["xy"], float); req = np.asarray(pl.profile["req"], float)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1); s = np.r_[0.0, np.cumsum(seg)]; L = float(s[-1])
    z0 = float(pl.p[0, 2]); z_end = float(pl.z_end); fin = np.isfinite(req)
    if L < 0.05:
        return None, dict(reason="short")
    best = None; tried = 0
    for R1 in c.drawer_curve_radii:
        for R2 in c.drawer_curve_radii:
            if R1 + R2 > L - 1e-6:
                continue
            f1 = _fillet(R1); rise = np.interp(s, f1[:, 0], f1[:, 1], right=R1)
            h_v = max(0.0, float(np.max(np.where(fin & (s > 1e-9), req - z0 - rise, -np.inf)))) + extra
            zc = z0 + h_v + R1
            if zc - z0 > c.drawer_curve_hmax or zc - R2 < z_end - 1e-9:
                continue
            s2 = L - R2                                                  # down fillet ends vertical over the goal
            f2 = _fillet(R2); drop = np.interp(L - s, f2[:, 0], f2[:, 1], right=R2)   # height over (zc - R2) by distance to goal
            zdn = (zc - R2) + drop
            z = np.minimum(z0 + h_v + rise, zdn)
            if fin.any() and float(np.min(z[fin & (s > 1e-9)] - req[fin & (s > 1e-9)])) < -1e-6:
                continue
            at = lambda d: np.array([np.interp(d, s, xy[:, 0]), np.interp(d, s, xy[:, 1])])
            pts = [np.r_[xy[0], z0]] + [np.r_[at(px), z0 + h_v + pz] for px, pz in f1]
            pts += [np.r_[at(px), zc] for px in np.linspace(R1, s2, 40)[1:-1]]
            pts += [np.r_[at(L - px), zc - R2 + pz] for px, pz in f2[::-1]] + [np.r_[xy[-1], z_end]]
            P3 = np.array(pts); keep = np.r_[True, np.linalg.norm(np.diff(P3, axis=0), axis=1) > 1e-7]; P3 = P3[keep]
            l3 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P3, axis=0), axis=1))]; L3 = float(l3[-1])
            a1 = (h_v, h_v + 0.5 * np.pi * R1); d_v = zc - R2 - z_end; a2 = (L3 - d_v - 0.5 * np.pi * R2, L3 - d_v)
            q = corner_timing(L3, (a1, a2), np.sqrt(c.corner_an * min(R1, R2)), prm.v_max, prm.a_max,
                              (pl.T if c.drawer_curve_T == "place" else 2), 5,
                              c.corner_flat_extra)
            P = np.c_[[np.interp(q, l3, P3[:, i]) for i in range(3)]].T
            tried += 1
            key = (len(P) - 1, -(R1 + R2))
            if best is None or key < best[0]:
                t_d = int(np.argmax(q >= a2[0] - 1e-9))                  # the set-down fillet starts
                best = (key, P, t_d, dict(R1_mm=round(1000 * R1), R2_mm=round(1000 * R2), h_v_mm=round(1000 * h_v, 1), cruise_mm=round(1000 * (zc - z0), 1),
                                          T=int(len(P) - 1), v_mm=round(1000 * float(np.max(np.diff(q))), 1), place_T=int(pl.T)))
    if best is None:
        return None, dict(reason="no curve", tried=tried)
    _, P, t_d, rec = best
    from dataclasses import replace as _rep
    rec["tried"] = tried
    return _rep(pl, p=P, R=np.repeat(pl.R[:1], len(P), 0), T=int(len(P) - 1), t_h=0, t_d=int(t_d),
                checks=dict(pl.checks, drawer_curve=rec, v_peak=float(peak_speed(P, prm)))), rec
