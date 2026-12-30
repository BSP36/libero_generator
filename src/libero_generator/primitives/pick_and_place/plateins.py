"""Plate into a drawer: a rim-held plate put into a drawer that sits under an overhang (CtrlParams flag `plateins`,
default off).

The plate is carried tilted, far side down: the hand comes in obliquely along the plate's own plane, so that the far side
slides in under the overhang while the near side passes over the front wall, and releases it with its far edge just above
the floor. The mode applies only when the free opening between the front wall and the nearest overhang is shorter than
the plate + plateins_slack. The plate is modelled at the tilt plateins_tilt (+-plateins_tilt_band); the path (lift, yaw +
pitch + move, oblique insertion) is joined without stops and checked posed. Read-only; returns a place.Place (mode
'drop').
"""
from __future__ import annotations

import numpy as np

from ...common import enclosure as EN
from ...common import posed
from ...common import scene as S
from ...common.paths import blend, linear
from ...common.rotation import rodrigues, wrap
from .drawer_turn import _held_points, fr_fixture, quat_mat


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _q7(env) -> float | None:
    import mujoco
    m, d = S._raw(env.sim)
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_joint7")
    return None if j < 0 else float(d.qpos[m.jnt_qposadr[j]])


def _overhangs(obs, enc_w, o, wv, c0, z_rim, h_over):
    """(depth of the front-most overhang face over the interior, names) of the boxes above the interior's footprint whose
    bottom lies between the rim - 5 mm and the rim + h_over."""
    C, E, H, K = obs
    s_lo, s_hi, w_lo, w_hi = enc_w
    best, names = None, []
    for i in range(len(C)):
        cor = np.array([C[i] + E[i].T @ (np.array([a, b, q]) * H[i]) for a in (-1, 1) for b in (-1, 1) for q in (-1, 1)])
        zb = float(cor[:, 2].min())
        if not (z_rim - 0.005 <= zb <= z_rim + h_over):
            continue
        s = (cor[:, :2] - c0) @ o; w = (cor[:, :2] - c0) @ wv
        if s.max() <= s_lo or s.min() >= s_hi or w.max() <= w_lo or w.min() >= w_hi:
            continue
        f = float(min(s.max(), s_hi))
        if best is None or f > best:
            best = f
        names.append(K[i])
    return best, sorted(set(names))


def _longest_still(P, v: float) -> int:
    """Longest run of reference steps slower than v (m/step) between the path's first and last 5 steps (a stop between moves)."""
    sp = np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1)[5:-5]
    best = cur = 0
    for x in sp:
        cur = cur + 1 if x < v else 0
        best = max(best, cur)
    return int(best)


def tilted_insert(ctx, pl, snap, dest: str, c):
    """(Place or None, info). pl: the ordinary place plan (its start pose and surface)."""
    from .place import Place
    from ...skills.scenes import drawer_frame
    info = {}
    if getattr(ctx, "grasp_kind", None) not in ("rim", "rim_under"):
        return None, dict(reason="not a rim grasp")
    Bh = snap.bodies[ctx.tkey]; ext = np.asarray(Bh.hi, float) - np.asarray(Bh.lo, float)
    if not (float(ext[2]) < c.rim_hang_flat * float(min(ext[0], ext[1]))):
        return None, dict(reason="not a flat object")
    D = float(max(ext[0], ext[1]))
    fr = drawer_frame(ctx.env, dest)
    if fr is None:
        return None, dict(reason="no drawer frame")
    lb, ub = np.asarray(fr[0], float), np.asarray(fr[1], float)
    o = _unit(fr[3]); wv = _unit(fr[4])
    boxes = S.split_large(snap, keep={ctx.tkey}, max_extent=0.0)
    obs = posed.obstacles(boxes, skip={ctx.tkey, S.owner(ctx.tkey)})
    keys = {k for k in snap.bodies if S.owner(k).startswith(fr_fixture(dest))}
    enc = EN.interior_box(boxes, np.r_[0.5 * (lb[:2] + ub[:2]), float(pl.surface_z) + 0.005], skip={ctx.tkey, S.owner(ctx.tkey)},
                          keys=keys or None)
    if enc is None:
        return None, dict(reason="no interior")
    q = np.array([[enc.lo[0] if a else enc.hi[0], enc.lo[1] if b else enc.hi[1], enc.lo[2] if g else enc.hi[2]]
                  for a in (0, 1) for b in (0, 1) for g in (0, 1)])
    Wc = enc.origin + q @ np.asarray(enc.axes, float)
    c0 = Wc[:, :2].mean(0)
    s_all = (Wc[:, :2] - c0) @ o; w_all = (Wc[:, :2] - c0) @ wv
    s_front, s_back = float(s_all.max()), float(s_all.min()); w_lo, w_hi = float(w_all.min()), float(w_all.max())
    z_floor, z_rim = float(Wc[:, 2].min()), float(Wc[:, 2].max())
    s_ov, ov_names = _overhangs(obs, (s_back, s_front, w_lo, w_hi), o, wv, c0, z_rim, c.plateins_over_h)
    info.update(interior_mm=[round(1000 * (s_front - s_back), 1), round(1000 * (w_hi - w_lo), 1), round(1000 * (z_rim - z_floor), 1)],
                plate_mm=round(1000 * D, 1))
    if s_ov is None:
        return None, dict(info, reason="no overhang")
    opening = s_front - s_ov
    info.update(opening_mm=round(1000 * opening, 1), overhang=ov_names[:6])
    if opening >= D + c.plateins_slack:
        return None, dict(info, reason="the plate fits the opening")
    # the hand and the plate relative to the site, in the place start orientation (as drawer_turn)
    p0 = np.asarray(pl.p[0], float); R0 = np.asarray(pl.R[0], float); Rs0 = quat_mat(snap.site_quat); M0 = R0 @ Rs0.T
    hand = S.refine_fingers(S.refine_hand(snap, ctx.env.sim), ctx.env.sim)
    hand_c = np.vstack([qq for _, qq in posed.part_points(hand, closed=True, spacing=0.010)]) @ M0.T
    hand_o = np.vstack([qq for _, qq in posed.part_points(hand, closed=False, spacing=0.010)]) @ M0.T
    held = _held_points(Bh, snap.site_pos) @ M0.T
    _, d = S._raw(ctx.env.sim)
    o_rel = M0 @ (d.xpos[ctx._tb] - snap.site_pos)
    cen = 0.5 * (held.min(0) + held.max(0))
    r0 = _unit(np.r_[cen[:2], 0.0]); a0 = _unit(np.cross([0.0, 0.0, 1.0], r0))
    # the wrist yaw that points the plate's centre toward the back (-o), the direction joint 7 can take
    dpsi0 = float(wrap(np.arctan2(-o[1], -o[0]) - np.arctan2(r0[1], r0[0])))
    q7 = _q7(ctx.env)
    cands = [x for x in (dpsi0, dpsi0 - 2 * np.pi, dpsi0 + 2 * np.pi) if abs(x) <= np.radians(c.plateins_turn_max)]
    if q7 is not None:
        cands = [x for x in cands if abs(q7 - x) <= c.plateins_q7_max]
    info.update(turn_deg=round(float(np.degrees(dpsi0)), 1), q7=None if q7 is None else round(q7, 3))
    if not cands:
        return None, dict(info, reason="wrist range")
    dpsi = min(cands, key=abs); info["turn_used_deg"] = round(float(np.degrees(dpsi)), 1)
    Rz = rodrigues([0.0, 0.0, dpsi]); a1 = Rz @ a0
    beta = np.radians(c.plateins_pitch)
    Rh = rodrigues(-beta * a1) @ Rz                                     # far end of the hand up: the plate's far side comes up
    R1 = Rh @ R0
    hand_c1 = hand_c @ Rh.T; hand_o1 = hand_o @ Rh.T

    def plate(tau_deg):
        Rt = Rz @ rodrigues(np.radians(tau_deg) * a0)
        r = Rt @ r0
        return held @ Rt.T + c.plateins_slip * r, Rt @ o_rel + c.plateins_slip * r

    tau = float(c.plateins_tilt); band = float(c.plateins_tilt_band)
    P_nom, org_nom = plate(tau); P_lo, _ = plate(tau - band); P_hi, _ = plate(tau + band); P_hang, _ = plate(c.plateins_hang_deg)
    i_low = int(np.argmin(P_nom[:, 2])); L = P_nom[i_low]
    cen1 = 0.5 * (P_nom.min(0) + P_nom.max(0))
    tops = obs[0][:, 2] + np.einsum("ij,ij->i", np.abs(obs[1][:, :, 2]), obs[2])
    keep_nf = np.nonzero(tops > z_floor + 0.004)[0]                      # every box but the floor (the steepest plate may touch it)
    obs_nf = (obs[0][keep_nf], obs[1][keep_nf], obs[2][keep_nf], [obs[3][i] for i in keep_nf])
    g = np.radians(c.plateins_in_deg if c.plateins_in_deg is not None else tau)
    u = np.array([-o[0] * np.cos(g), -o[1] * np.cos(g), -np.sin(g)])
    w_c = 0.5 * (w_lo + w_hi)

    def clr(W, ob=obs):
        dist, j = posed.clearance(W, ob)
        return dist, (ob[3][j] if j >= 0 else "")

    def pose_ok(F):
        out = {}
        for name, pts, ob, m in (("plate", P_nom, obs, c.plateins_plate_margin), ("plate_lo", P_lo, obs, 0.0),
                                 ("plate_hi", P_hi, obs_nf, 0.0), ("hand", hand_c1, obs, c.plateins_margin),
                                 ("hand_open", hand_o1, obs, 0.002)):
            dist, who = clr(F + pts, ob)
            out[name] = round(1000 * dist, 1)
            if dist < m:
                return False, dict(out, binding=f"{name}:{who}")
        dist, who = clr(F + np.r_[0.0, 0.0, c.release_rise] + hand_o1)
        out["rise"] = round(1000 * dist, 1)
        if dist < 0.002:
            return False, dict(out, binding=f"rise:{who}")
        return True, out

    tried = []; best = None
    for dep in c.plateins_depths:
        s_t = s_back + float(dep)
        F = np.r_[c0 + o * (s_t - float(L[:2] @ o)) + wv * (w_c - float(cen1[:2] @ wv)), z_floor + c.plateins_floor_gap - float(L[2])]
        ok, why = pose_ok(F)
        lands = s_t + D <= s_front - c.plateins_land_margin
        tried.append(dict(dep_mm=round(1000 * float(dep), 1), ok=ok, lands_inside=bool(lands), **why))
        if ok:
            best = (F, float(dep), bool(lands))
            break
    info["release_search"] = tried[-6:]
    if best is None:
        return None, dict(info, reason="no clear release pose")
    F, dep, lands = best
    info.update(depth_mm=round(1000 * dep, 1), lands_inside=lands)
    E = F - c.plateins_in_len * u
    prm = ctx.prm
    for raise_ in c.plateins_raises:
        zc = max(float(pl.z_cruise), float(p0[2]), float(E[2])) + raise_
        A = linear(p0, R0, np.r_[p0[:2], zc], R0, prm.v_max, prm.a_max, kind=prm.timing)
        B = linear(np.r_[p0[:2], zc], R0, E, R1, prm.v_max, prm.a_max, kind=prm.timing, w=prm.w_max)
        C = linear(E, R1, F, R1, c.plateins_in_v, prm.a_max, kind=prm.timing)
        for f1, f2 in c.plateins_blends:
            ov = [int(f1 * min(A.T, B.T)), int(f2 * min(B.T, C.T))]
            J, starts = blend([A, B, C], ov)
            worst = (np.inf, "")
            for k in range(0, len(J.p), 2):
                if np.linalg.norm(J.p[k] - p0) < c.plateins_start_zone:
                    continue
                dR = J.R[k] @ R0.T
                W = [("hand", J.p[k] + hand_c @ dR.T, obs, c.plateins_margin)]
                if k < starts[1] or J.p[k][2] < p0[2] + c.plateins_plate_lift:   # the lift: the hand only (the plate still
                    pass                                                     # leaves the table / swings into its hang)
                elif k >= starts[2]:                                           # the insertion: the plate rigid at its tilts
                    W += [("plate", J.p[k] + P_nom, obs, c.plateins_plate_margin), ("plate_lo", J.p[k] + P_lo, obs, 0.0),
                          ("plate_hi", J.p[k] + P_hi, obs_nf, 0.0)]
                else:                                                        # the turn: rigid with the hand, or still hanging
                    yaw = float(np.arctan2(dR[1, 0], dR[0, 0])); Ry = rodrigues([0.0, 0.0, yaw]) @ Rz.T
                    W += [("plate", J.p[k] + P_nom @ (dR @ np.linalg.inv(Rh)).T, obs, c.plateins_margin),
                          ("plate_hang", J.p[k] + P_hang @ Ry.T, obs, c.plateins_margin)]
                for name, pts, ob, m in W:
                    dist, who = clr(pts, ob)
                    if dist - m < worst[0]:
                        worst = (dist - m, f"{name}:{who}", k)
            info.setdefault("tried", []).append(dict(raise_mm=round(1000 * raise_), blend=[f1, f2], slack_mm=round(1000 * worst[0], 1),
                                                     binding=worst[1], at=worst[2] if len(worst) > 2 else None))
            still = _longest_still(J.p, c.plateins_still_v)
            info["tried"][-1]["still"] = still
            if worst[0] >= 0.0 and still <= c.plateins_still_max:
                T = len(J.p) - 1
                goal = (F + org_nom)[:2]
                out = Place(p=J.p, R=J.R, T=T, t_h=int(starts[1]), T_h=int(B.T), T_v=int(A.T), t_d=int(starts[2]), T_d=int(C.T),
                            z_cruise=float(zc), z_end=float(F[2]), goal_xy=np.asarray(F[:2], float), obj_goal_xy=np.asarray(goal, float),
                            surface_z=float(pl.surface_z), mode="drop", profile=pl.profile,
                            checks=dict(pl.checks, plateins=dict(info, used=True)))
                return out, dict(info, used=True, F=np.round(F, 4).tolist(), E=np.round(E, 4).tolist())
    return None, dict(info, reason="no clear carry")
