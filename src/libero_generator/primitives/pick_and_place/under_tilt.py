"""Tilted rim grasp from outside an overhang (pick_and_place grasp kind 'rim_tilt'; ctrl.under_tilt, set per suite in
runtime/suite_options.py).

Searched in 3-D (common.posed): rim angle, finger-axis offset (`tilt_yaws`), tilt about the rim tangent (`tilt_tilts`,
+ = the hand's top away from the object's centre), grasp raise (`tilt_dzs`) and a straight move into the grasp from a
pre-pose `tilt_rises` higher, at the elevations `tilt_elevs` and directions `tilt_dirs`. Admissible: the hand and the open
fingers keep `tilt_margin`, the fingers keep clear of the wall below the rim and the wrist links keep `tilt_arm_margin`.
After the grasp the object goes out by skills.slide_out."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import Grasp, Plan, orientation_target
from ...common.grasp_rim import rim_points, wall_radius
from ...common.paths import blend, linear
from ...common.rotation import quat_xyzw_to_mat, rodrigues, rot2, wrap
from ...common.timing import axis_limits
from .rim_pitch import _finger_points, _gaps
from .under import _rim_clear


def _clr(P, ob, cr):
    """posed.clearance with a per-box credit cr (m) added to each box's distance (smaller margin to fixtures)."""
    C, E, H, _ = ob
    if len(C) == 0:
        return np.inf, -1
    d = np.einsum("pok,ojk->poj", P[:, None, :] - C[None], E)
    dist = np.linalg.norm(np.maximum(np.abs(d) - H[None], 0.0), axis=2) + cr[None]
    i = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return float(dist[i]), int(i[1])


_FAILED: dict = {}                                                      # scene states without a plan (this process)


def overhang(scene: S.Scene, key: str, height: float, xy: float = 0.0, sim=None) -> str | None:
    """Name of a body box (scene split into geom boxes) whose footprint overlaps the target's grown by `xy` and whose bottom is
    above the target's top by less than `height`, else None. With `sim`, only boxes of a fixture with a slide joint (a cabinet
    with drawers: N-09's opened top drawer; shelves, microwaves, ... keep their grasps)."""
    B = scene.bodies[key]; top = float(B.hi[2])
    slide_roots = _slide_roots(sim) if sim is not None else None
    for k, O in scene.bodies.items():
        if k == key or S.owner(k) == S.owner(key):
            continue
        if slide_roots is not None and S.owner(k).split("~")[0] not in slide_roots:
            continue
        if top + 0.005 < float(O.lo[2]) < top + height and np.all(O.lo[:2] < B.hi[:2] + xy) and np.all(B.lo[:2] - xy < O.hi[:2]):
            return k
    return None


def plan_tilt(ctx, key: str, prm, c, var, box=None):
    """(Plan, info) or (None, info). box: the profile planner's box grasp (common.approach.Grasp) of a box-like object (no rim,
    LIBERO-90 N-06: the pudding under the opened drawer); the same search with that grasp's point, height and finger axis, the
    fingers kept clear of the object itself (instead of the wall check) and approached from either end of the finger axis."""
    import time
    t0 = time.perf_counter()
    sim = ctx.env.sim; sc = ctx.scene
    boxes = S.tables_as_support(S.split_large(sc, keep={key}, max_extent=0.0))
    hand = S.refine_fingers(S.refine_hand(sc, sim), sim)
    R0 = quat_xyzw_to_mat(sc.site_quat)
    B = boxes.bodies[key]; top = float(B.hi[2])
    memo_key = (key, box is None, tuple(np.round(B.lo, 3)), tuple(np.round(B.hi, 3)), tuple(np.round(sc.site_pos, 3)))
    if memo_key in _FAILED:                                              # the same scene state failed before in this process (a fail
        return None, dict(_FAILED[memo_key], cached=True)               # retry: only the speed differs)
    if box is None:
        ang, rad, centre, handles = rim_points(B, top)
        if len(ang) < 6:
            return None, dict(reason="no rim")
        palm = min((p.z_lo for p in boxes.gripper if not p.finger), default=0.06)
        z0 = float(max(top + c.rim_palm_clear - palm, top - c.rim_depth - boxes.pad_center_dz, boxes.support_z + prm.floor_clear - boxes.tip_dz))
    else:
        centre = np.asarray(box.xy, float)[:2]; z0 = float(box.z); rad = np.array([0.0]); ang = np.array([]); handles = np.array([])
    obs_all = posed.obstacles(boxes, skip={key})
    sel = np.linalg.norm(obs_all[0][:, :2] - centre, axis=1) - np.linalg.norm(obs_all[2], axis=1) < c.drawer_near
    obs = (obs_all[0][sel], obs_all[1][sel], obs_all[2][sel], [k for k, f in zip(obs_all[3], sel) if f])
    hand_pts = np.vstack([q for name, q in posed.part_points(hand, closed=False, spacing=0.006)
                          if not any(g.name == name and g.finger for g in hand.gripper)])
    gap_open = hand.pad_gap + 2 * max(0.0, S.Q_OPEN - hand.finger_q)
    fing_open = _finger_points(hand, gap_open, spacing=0.006)
    open_pts = np.vstack([hand_pts, fing_open])
    coarse_hand = np.vstack([q for name, q in posed.part_points(hand, closed=False, spacing=0.012)
                             if not any(g.name == name and g.finger for g in hand.gripper)])
    coarse_pts = np.vstack([coarse_hand, _finger_points(hand, gap_open, spacing=0.012)])
    tips = [q for q in hand.gripper if q.finger and ("tip" in q.name or "pad" in q.name)] or [q for q in hand.gripper if q.finger]
    fin = (0.5 * hand.pad_gap, max(q.eu for q in tips), max(q.ew for q in tips))
    Rm = float(np.median(rad))
    ring = centre + Rm * np.c_[np.cos(np.radians(np.arange(360.0))), np.sin(np.radians(np.arange(360.0)))]
    need_r = c.under_wall_half + c.under_rim_margin
    fa0 = hand.finger_axis[:2]; a0 = float(np.arctan2(fa0[1], fa0[0]))
    base = np.asarray(ctx._base_xy(), float)
    zs = top - np.arange(0.0, float(top - B.lo[2]) + 1e-9, 0.004)       # the wall's mid-surface radius by height (round object:
    prof = [(zq, wall_radius(B, centre, np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]), zq, top, band=top - zq + 0.012))
            for zq in zs for a in (0.0, 90.0, 180.0, 270.0)] if box is None else []   # median over four directions)
    zr = {}
    for zq, r in prof:
        if r is not None:
            zr.setdefault(round(float(zq), 4), []).append(r)
    wz = np.array(sorted(zr)); wr = np.array([float(np.median(zr[k])) for k in sorted(zr)]) if len(zr) else np.array([Rm])
    if len(wz) == 0:
        wz = np.array([top])

    from ...skills.scenes import inner_env
    e_ = inner_env(ctx.env, "fixtures_dict")
    root = lambda k: S.owner(k).split("~")[0]
    fixt = {root(S.find_body(boxes, n)) for n in getattr(e_, "fixtures_dict", {}) if _has(boxes, n)}
    is_fx = np.array([root(k) in fixt for k in obs[3]], bool); is_fx_all = np.array([root(k) in fixt for k in obs_all[3]], bool)
    st = dict(cr=np.zeros(len(obs[3])), cr_all=np.zeros(len(obs_all[3])))

    def posed_clear(p, R, pts=open_pts, coarse=coarse_pts):
        M = (R @ R0.T).T
        Wc = p + coarse @ M
        cc, jc = _clr(Wc, obs, st["cr"]); fc = float(Wc[:, 2].min()) - boxes.support_z
        if min(cc, fc) < c.tilt_margin:
            return min(cc, fc), ("coarse", obs[3][jc] if cc <= fc and jc >= 0 else "support")
        W = p + pts @ M
        clr, j = _clr(W, obs, st["cr"])
        return min(clr, float(W[:, 2].min()) - boxes.support_z), (obs[3][j] if j >= 0 else "support")

    obs_t = posed.obstacles(replace(boxes, bodies={key: B}))

    def target_clear(p, R, pts=hand_pts):
        return posed.clearance(p + pts @ (R @ R0.T).T, obs_t)[0]

    def wall_clear(p, R):
        """Smallest distance (m) of the open fingers' points below the rim (+ margin) from the wall's mid-surface minus its
        half thickness (points above the rim: their height over it)."""
        W = p + fing_open @ (R @ R0.T).T
        rho = np.linalg.norm(W[:, :2] - centre, axis=1)
        rw = np.interp(W[:, 2], wz, wr)
        d = np.maximum(W[:, 2] - top, np.abs(rho - rw) - c.under_wall_half)
        return float(np.min(d))

    def solid_clear(p, R):
        """The fingers against the target: the wall check (rim), or the open fingers' clearance to the object's boxes (box)."""
        if box is None:
            return wall_clear(p, R)
        return posed.clearance(p + fing_open @ (R @ R0.T).T, obs_t)[0]

    combos = []
    rolls = tuple(getattr(c, "tilt_rolls", (0.0,)) or (0.0,))           # roll about the finger axis (G-04 task option; default (0.0,))
    for deg in (range(0, 360, 5) if box is None else ()):
        th = np.radians(deg); u = np.array([np.cos(th), np.sin(th)])
        if len(handles) and np.min(np.abs(wrap(handles - th))) < np.radians(35):
            continue
        near = np.abs(wrap(ang - th)) < np.radians(25)
        if not near.any():
            continue
        r_w = wall_radius(B, centre, u, z0 + boxes.pad_center_dz, top)
        r = r_w if r_w is not None and abs(r_w - float(np.median(rad[near]))) < 0.01 else float(np.median(rad[near]))
        xy = centre + r * u
        reach = max(0.0, float(np.linalg.norm(xy - base) - np.linalg.norm(centre - base)))
        far = max(0.0, float(np.linalg.norm(xy - base)) - c.rim_reach_soft)
        for dy in c.tilt_yaws:
            uf = rot2(u, np.radians(dy))
            if dy != 0 and _rim_clear(ring, fin, uf, [xy]) < need_r:
                continue
            d = float(wrap(np.arctan2(uf[1], uf[0]) - a0)); d = (d + np.pi / 2) % np.pi - np.pi / 2
            if abs(np.degrees(d)) > c.tilt_max_yaw + 1e-6:
                continue                                                 # a large wrist turn: the other grasps do as well
            for beta, roll in [(b_, r_) for b_ in c.tilt_tilts for r_ in rolls]:
                for dz in c.tilt_dzs:
                    for elev in c.tilt_elevs:
                        for rise in c.tilt_rises:
                            for dd in (c.tilt_dirs if elev < 90 else (0.0,)):
                                for sl in c.tilt_slides:
                                    cost = (abs(np.degrees(d)) + c.tilt_w_tilt * abs(beta) + c.tilt_w_dz * 1000 * dz + c.tilt_w_rise * 1000 * rise
                                            + c.tilt_w_dir * abs(dd) + c.tilt_w_elev * (90.0 - elev) + c.tilt_w_slide * 1000 * sl
                                            + c.rim_w_reach * 1000 * reach + c.rim_w_far * 1000 * far)
                                    if roll:
                                        cost += c.tilt_w_roll * abs(roll)
                                    combos.append((cost, deg, dy, beta, dz, elev, rise, dd, sl, xy, u, uf, d, roll))
    if box is not None:                                                  # the box grasp, approached from either end of its finger axis
        fa = np.asarray(box.finger_axis, float)[:2]; fa = fa / np.linalg.norm(fa)
        d = float(wrap(np.arctan2(fa[1], fa[0]) - a0)); d = (d + np.pi / 2) % np.pi - np.pi / 2
        xy = centre.copy()
        dzs = [dz for dz in c.tilt_dzs if z0 + dz + boxes.tip_dz <= top - prm.min_overlap + 1e-9] or [0.0]   # the fingers keep
        for sgn in (1.0, -1.0):                                          # min_overlap on the box
            u = sgn * fa; deg = int(round(np.degrees(np.arctan2(u[1], u[0])))) % 360
            reach = 0.0; far = max(0.0, float(np.linalg.norm(xy - base)) - c.rim_reach_soft)
            off_max = max(0.0, 0.5 * (gap_open - float(box.width)) - c.tilt_box_off_clear)
            for off in [o for o in c.tilt_box_offs if o <= off_max + 1e-9]:   # the site moved away from the approach side: the far
                xo = xy - off * u                                        # finger comes down farther from the box (closing pushes
                for beta in [b for b in c.tilt_tilts if abs(b) <= c.tilt_box_max + 1e-9]:   # the box that far)
                    for dz in dzs:
                        for elev in c.tilt_elevs:
                            for rise in c.tilt_rises:
                                for dd in (c.tilt_dirs if elev < 90 else (0.0,)):
                                    for sl in c.tilt_slides:
                                        cost = (abs(np.degrees(d)) + c.tilt_w_tilt * abs(beta) + c.tilt_w_dz * 1000 * dz + c.tilt_w_rise * 1000 * rise
                                                + c.tilt_w_dir * abs(dd) + c.tilt_w_elev * (90.0 - elev) + c.tilt_w_slide * 1000 * sl
                                                + c.tilt_w_off * 1000 * off + c.rim_w_far * 1000 * far)
                                        combos.append((cost, deg, round(1000 * off), beta, dz, elev, rise, dd, sl, xo, u, u, d, 0.0))
    combos.sort(key=lambda q: q[0])
    t_scan = time.perf_counter() - t0
    from ...common.arm import arm_clearance
    passes = [c.tilt_margin] + ([c.tilt_fixture_margin] if c.tilt_fixture_margin is not None and c.tilt_fixture_margin < c.tilt_margin else [])
    rej_all = []
    for fm in passes:                                                    # a second pass with a smaller margin to the fixtures (the oracle's
        st["cr"] = np.where(is_fx, c.tilt_margin - fm, 0.0)               # collision rule tracks only the movable objects)
        st["cr_all"] = np.where(is_fx_all, c.tilt_margin - fm, 0.0)
        rej = {}; memo_g = {}; memo_t = {}; tried = []; n_down = 0; n_ok = 0; best = (-9.0, None); dead = set()
        for cost, deg, dy, beta, dz, elev, rise, dd, sl, xy, u, uf, d, roll in combos:
            Ry = orientation_target(R0, d, prm.level)
            ax = np.cross([0.0, 0.0, 1.0], np.r_[uf, 0.0]); ax = ax / np.linalg.norm(ax)
            Rg = rodrigues(ax * np.radians(beta)) @ Ry
            if roll:                                                     # roll about the finger axis: the hand's top leans sideways
                Rg = rodrigues(np.r_[uf, 0.0] * np.radians(roll)) @ Rg   # (out from under an overhang beside the finger axis)
            pg = np.r_[xy, z0 + dz]
            kt = (deg, dy)
            if kt not in memo_t:
                memo_t[kt] = min(target_clear(np.r_[xy, z0], Ry), 0.0) - c.drawer_target_tol
            need_t = memo_t[kt]
            kg = (deg, dy, beta, dz) if not roll else (deg, dy, beta, dz, roll)
            if kg not in memo_g:
                g_c = posed_clear(pg, Rg)
                if g_c[0] >= c.tilt_margin and target_clear(pg, Rg) < need_t:
                    g_c = (-2.0, "target")
                memo_g[kg] = g_c
                if g_c[0] > best[0]:
                    best = (g_c[0], (deg, dy, beta, dz, g_c[1]))
            if memo_g[kg][0] < c.tilt_margin:
                rej["grasp"] = rej.get("grasp", 0) + 1; continue
            vo = rot2(u, np.radians(dd))
            p1 = pg + np.r_[u * sl, 0.0]                                     # end of the level piece (slid out along the rim direction)
            pre = p1 + np.r_[0.0, 0.0, rise] + (np.r_[vo * rise / np.tan(np.radians(elev)), 0.0] if elev < 90 else 0.0)
            if (kg, sl) in dead or (kg, sl, elev, dd) in dead:          # failed where a cheaper variant (same grasp, same level
                rej["pruned"] = rej.get("pruned", 0) + 1; continue         # slide / same line) already failed
            n_down += 1
            if n_down > c.tilt_budget:
                rej["budget"] = 1; break
            D = linear(pre, Rg, pg, Rg, c.drawer_v, prm.a_max)
            if sl > 0:                                                       # down to the level piece's start, then the level slide in,
                D1 = linear(pre, Rg, p1, Rg, c.drawer_v, prm.a_max); D2 = linear(p1, Rg, pg, Rg, c.drawer_v, prm.a_max)   # joined
                D, _ = blend([D1, D2], [int(round(c.tilt_slide_blend * min(D1.T, D2.T)))])
            bad = None; where = None; s_f = None
            Pr = D.p[::-1]; arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Pr, axis=0), axis=1))]
            for fine, Q, A_ in ((False, Pr[::2], arc[::2]), (True, Pr, arc)):   # from the grasp outward (fails early near the overhang);
                for q, s_q in zip(Q, A_):                                    # a coarse pass over every 2nd point first
                    s_f = float(s_q)
                    if solid_clear(q, Rg) < c.under_rim_margin:
                        bad = "wall"; break
                    pc_ = posed_clear(q, Rg) if fine else posed_clear(q, Rg, coarse_pts, coarse_pts)
                    if pc_[0] < c.tilt_margin:
                        bad = "down"; where = (round(float(np.linalg.norm(q - pg)) * 1000), pc_[1]); break
                    if target_clear(q, Rg, hand_pts if fine else coarse_hand) < need_t:
                        bad = "target"; break
                if bad is not None:
                    break
            if bad is not None:
                rej[bad] = rej.get(bad, 0) + 1
                if sl > 0 and s_f < 0.7 * sl:
                    dead.add((kg, sl))
                elif s_f < sl + 0.7 * min(c.tilt_rises):
                    dead.add((kg, sl, elev, dd))
                continue
            rec = dict(rim_deg=int(deg), **({'yaw_off': float(dy)} if box is None else {'offset_mm': float(dy)}), tilt=float(beta), dz_mm=round(1000 * dz), elev=float(elev), rise_mm=round(1000 * rise), slide_mm=round(1000 * sl),
                       dir=float(dd), cost=round(float(cost), 1))
            if roll:
                rec["roll"] = float(roll)
            arm = min(arm_clearance(sim, q, Rg, skip={key}, contacts=True)[0] for q in (pre, 0.5 * (pre + pg), pg))
            rec["arm_mm"] = round(1000 * arm, 1)
            if arm < c.tilt_arm_margin:
                rej["arm"] = rej.get("arm", 0) + 1; tried.append(rec); continue
            n_ok += 1
            if n_ok > c.tilt_tries:
                break
            p0 = sc.site_pos.copy(); vh, ah = axis_limits(prm, pre - p0)
            apps = [("line", linear(p0, R0, pre, Rg, vh, ah, kind=prm.timing, w=prm.w_max))]
            for up in c.tilt_L_up:                                           # "L": over to above the pre-pose at the start's height (+ up),
                w_ = np.r_[pre[:2], max(float(p0[2]), float(pre[2])) + up]    # then down (the start is the Open's lift-out, right over the
                if float(np.linalg.norm(w_ - p0)) > 0.01 and float(w_[2] - pre[2]) > 0.01:   # drawer's handle)
                    vh1, ah1 = axis_limits(prm, w_ - p0); vh2, ah2 = axis_limits(prm, pre - w_)
                    L1 = linear(p0, R0, w_, Rg, vh1, ah1, kind=prm.timing, w=prm.w_max); L2 = linear(w_, Rg, pre, Rg, vh2, ah2, kind=prm.timing)
                    for fl in c.tilt_L_blend:
                        apps.append((f"L{fl}+{round(1000 * up)}", blend([L1, L2], [int(round(fl * min(L1.T, L2.T)))])[0]))
            for e in c.tilt_out:                                             # "O" (last): over to beyond the pre-pose along the rim
                w1 = np.r_[pre[:2] + u * e, max(float(p0[2]), float(pre[2]))]  # direction, down to its height, then in under the
                w2 = np.r_[pre[:2] + u * e, float(pre[2])]                   # overhang (the hand's far end is under it at the pre-pose)
                if float(w1[2] - w2[2]) < 0.01:
                    continue
                L1 = linear(p0, R0, w1, Rg, *axis_limits(prm, w1 - p0), kind=prm.timing, w=prm.w_max)
                L2 = linear(w1, Rg, w2, Rg, *axis_limits(prm, w2 - w1), kind=prm.timing)
                L3 = linear(w2, Rg, pre, Rg, *axis_limits(prm, pre - w2), kind=prm.timing)
                for fl in c.tilt_L_blend:
                    apps.append((f"O{round(1000 * e)}-{fl}", blend([L1, L2, L3], [int(round(fl * min(L1.T, L2.T))), int(round(fl * min(L2.T, L3.T)))])[0]))
            ok = None
            n_o = sum(1 for a in apps if a[0].startswith("O"))
            apps = apps[1:len(apps) - n_o] + apps[:1] + apps[len(apps) - n_o:]   # the "L" approaches first (the start is the Open's lift-out
            for app, A in apps:                                          # right above the handle: the straight line rarely passes)
                for f in c.drawer_blend:
                    J, starts = blend([A, D], [int(round(f * min(A.T, D.T)))])
                    gaps = _gaps(J.T, gap_open, 0.01, c.close_profile, c.close_rate)
                    cl, where = np.inf, None
                    for lag in sorted({0, int(c.drawer_lag)}):
                        for k in range(len(J.p)):
                            q = np.r_[J.p[max(k - lag, 0), :2], J.p[k, 2]]
                            M = (J.R[k] @ R0.T).T
                            W = q + np.vstack([coarse_hand, _finger_points(hand, float(gaps[k]), spacing=0.012)]) @ M
                            cc_, jj_ = _clr(W, obs_all, st["cr_all"]); fz_ = float(W[:, 2].min()) - boxes.support_z
                            dd_ = min(cc_, fz_)
                            if dd_ < cl:
                                cl, where = dd_, (k, lag, "coarse", obs_all[3][jj_] if cc_ <= fz_ and jj_ >= 0 else "support")
                            if cl < c.tilt_margin:
                                break
                            if solid_clear(q, J.R[k]) < c.under_rim_margin:
                                cl, where = -1.0, (k, lag, "wall"); break
                            if target_clear(q, J.R[k]) < need_t:
                                cl, where = -1.0, (k, lag, "target"); break
                        if cl < c.tilt_margin:
                            break
                    if cl >= c.tilt_margin:
                        for lag in sorted({0, int(c.drawer_lag)}):              # fine grid
                            for k in range(len(J.p)):
                                q = np.r_[J.p[max(k - lag, 0), :2], J.p[k, 2]]
                                W = q + np.vstack([hand_pts, _finger_points(hand, float(gaps[k]), spacing=0.006)]) @ (J.R[k] @ R0.T).T
                                dd_, j = _clr(W, obs_all, st["cr_all"]); dd_ = min(dd_, float(W[:, 2].min()) - boxes.support_z)
                                if dd_ < cl:
                                    cl, where = dd_, (k, lag, obs_all[3][j] if j >= 0 else "support")
                                if cl < c.tilt_margin:
                                    break
                            if cl < c.tilt_margin:
                                break
                    if cl >= c.tilt_margin:
                        ok = (J, starts, f, cl, where, app, A); break
                    rec.setdefault("blend_rej", []).append(dict(app=app, f=f, clear_mm=round(1000 * cl, 1), where=str(where)))
                if ok is not None:
                    break
            if ok is None:
                rej["joined"] = rej.get("joined", 0) + 1; tried.append(rec); continue
            J, starts, f, cl, where, app, A = ok
            rec.update(approach=app, blend=f, path_clear_mm=round(1000 * cl, 1), binding=str(where))
            g = Grasp(target=key, xy=xy, z=float(pg[2]), z_pre=float(pre[2]), finger_axis=np.r_[uf, 0.0],
                      width=(0.01 if box is None else box.width), contact_width=(0.01 if box is None else box.contact_width),
                      height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d,
                      bounds=dict(kind=("rim_tilt" if box is None else "box_tilt"), feasible=True, pre=pre.tolist(), **rec))
            n = A.T + 1
            plan = Plan(p=J.p, R=J.R, T_h=A.T, T=len(J.p) - 1, stages=[(0, A.T, float(pre[2] - p0[2])), (int(starts[1]), int(D.T), float(pg[2] - pre[2]))],
                        grasp=g, profile=dict(t=np.arange(n, dtype=float), s=np.linalg.norm(A.p[:, :2] - p0[:2], axis=1), xy=A.p[:, :2],
                                              req=np.full(n, np.nan), ground=np.full(n, np.nan), binding=[""] * n),
                        checks=dict(approach=app, tilt=True, T_down=D.T, starts=starts))
            tried.append(rec)
            return plan, dict(rec, fixture_margin_mm=round(1000 * fm, 1), combos=len(combos), down_checks=n_down, rejected=rej,
                              t_scan_s=round(t_scan, 1), t_plan_s=round(time.perf_counter() - t0, 1), earlier=rej_all)
        rej_all.append(dict(fixture_margin_mm=round(1000 * fm, 1), down_checks=n_down, rejected=rej, best_grasp_mm=round(1000 * best[0], 1)))

    out = dict(reason="no admissible tilted rim grasp", combos=len(combos), passes=rej_all, tried=tried[:8],
               best_grasp=best[1], t_plan_s=round(time.perf_counter() - t0, 1))
    _FAILED[memo_key] = out
    return None, out


def _has(sc, name):
    try:
        S.find_body(sc, name); return True
    except Exception:
        return False


def _slide_roots(sim) -> set:
    """Names of the root bodies whose subtree has a slide joint (read-only)."""
    import mujoco
    m, _ = S._raw(sim)
    out = set()
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
            r = int(m.body_rootid[int(m.jnt_bodyid[j])])
            out.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, r))
    return out
