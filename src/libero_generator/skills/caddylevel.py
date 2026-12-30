"""caddylevel: level, low release of a held object into a fixture compartment (desk caddy).

1. `fit_yaw`: the yaw about the grip site at which the held body's footprint has the largest side clearance in the
   compartment's interior (at least cl_wall per side).
2. `level_transport`: the ordinary drop carry to the fitted goal, then a min-jerk descent between the walls to the
   release height (body origin cl_clear above the contain region's top).
3. `relevel`: during the carry the hand turns by the held body's measured tilt (at most cl_level_max).

Gate: ctrl.caddy_level (off by default) and a compartment destination. Returns None (the ordinary drop) when nothing fits.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..common import scene as S


def _rot(d: float) -> np.ndarray:
    c, s = np.cos(d), np.sin(d)
    return np.array([[c, -s], [s, c]])


def wall_top(snap, interior, dkey: str, band: float = 0.015) -> float:
    """Highest top of the destination's collision geoms touching the interior's xy box (expanded by `band`) and rising above
    its floor by 20 mm: the walls the held object has to pass."""
    lo, hi = interior
    sc = S.split_large(snap, keep=set(), max_extent=0.0)
    tops = [float(B.hi[2]) for k, B in sc.bodies.items() if S.owner(k) == S.owner(dkey)
            and np.all(B.lo[:2] < hi[:2] + band) and np.all(B.hi[:2] > lo[:2] - band) and B.hi[2] > lo[2] + 0.02]
    return max(tops) if tops else float(hi[2])


def fit_yaw(corners: np.ndarray, site_xy: np.ndarray, interior, c) -> dict | None:
    """Yaw turn about the site (rad), site goal xy and per-side clearance that put the footprint of `corners` (world (k, 3),
    upright) centred in the interior's xy box; None when no yaw leaves cl_wall."""
    lo, hi = interior; ext = hi[:2] - lo[:2]; ctr = 0.5 * (lo[:2] + hi[:2])
    rel = corners[:, :2] - site_xy
    best = []
    for deg in np.arange(-90.0, 90.0 + 1e-9, float(c.cl_yaw_step)):
        d = np.radians(deg); q = rel @ _rot(d).T
        a, b = q.min(0), q.max(0)
        cl = 0.5 * (ext - (b - a))
        best.append((float(cl.min()), float(d), ctr - 0.5 * (a + b), cl))
    top = max(r[0] for r in best)
    if top < c.cl_wall:
        return None
    cl, d, goal, cls = min((r for r in best if r[0] >= top - c.cl_yaw_tol), key=lambda r: abs(r[1]))
    return dict(yaw=d, goal=goal, clear=cl, clear_xy=cls.tolist(), best=top)


def _slow_run(P, v: float = 0.001) -> int:
    """Longest run of reference steps moving less than v (m/step) after the first motion."""
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); k0 = int(np.argmax(d >= v)) if np.any(d >= v) else len(d)
    best = cur = 0
    for x in d[k0:]:
        cur = cur + 1 if x < v else 0; best = max(best, cur)
    return best


def _inside(xy, lo, hi, m) -> bool:
    return bool(np.all(xy >= lo[:2] + m) and np.all(xy <= hi[:2] - m))


def level_transport(skill, snap, prm, keep, p0, R0, origin_dz, base):
    """(Transport, info) of the level low release (module doc), or (None, info)."""
    from ..common.carry import plan_transport
    from ..common.timing import mj, mj_duration
    from .base import planning_scene
    from .caddy import compartment_interior
    ctx = skill.ctx; c = ctx.ctrl; sim = ctx.env.sim
    dkey = S.find_body_prefix(snap, skill.dest)
    interior = compartment_interior(snap, skill.region, dkey)
    if interior is None:
        return None, dict(reason="no interior")
    lo, hi = interior
    B = snap.bodies[ctx.tkey]; site = np.asarray(snap.site_pos, float)
    f = fit_yaw(B.corners, site[:2], interior, c)
    info = dict(interior=[np.round(lo, 4).tolist(), np.round(hi, 4).tolist()])
    if f is None:
        info["reason"] = "does not fit"; return None, info
    wt = wall_top(snap, interior, dkey)
    info.update(yaw_deg=round(float(np.degrees(f["yaw"])), 1), clear_mm=round(1000 * f["clear"], 1), wall_top=round(wt, 4))
    # release height: body origin cl_clear above the region top; gripper parts (tilted by up to cl_level_max) above the walls
    z_rel = float(skill.region[1][2]) + float(c.cl_clear) - float(origin_dz)
    tilt = np.radians(float(c.cl_level_max)) if c.cl_level_passes > 0 else 0.0
    g_lo = min(q.z_lo - q.radius * np.sin(tilt) for q in snap.gripper)
    depth = float(c.cl_follow_v) * (float(c.cl_follow_after) + 8.0) if c.cl_follow_v > 0 else 0.0   # follow-down below z_rel
    z_rel = max(z_rel, wt + float(c.cl_margin_z) - g_lo + depth)
    tr = plan_transport(planning_scene(sim, snap, keep, c.fine_scene), ctx.tkey, skill.dest, p0, replace(prm, place="drop"), ctx.var,
                        R0=R0, region=skill.region, origin_dz=origin_dz, base_xy=base, goal_xy=f["goal"], yaw_goal=f["yaw"])
    if tr.checks.get("fallback"):
        info["reason"] = "carry fallback"; return None, info
    if _slow_run(tr.p) >= int(c.cl_slow_max) and ctx.var.get("delay", 0.0) > 0:     # the delayed move start makes the lift-to-move
        var = dict(ctx.var, delay=0.0)                              # corner a near stop (a lift out of a compartment): no delay
        tr = plan_transport(planning_scene(sim, snap, keep, c.fine_scene), ctx.tkey, skill.dest, p0, replace(prm, place="drop"), var,
                            R0=R0, region=skill.region, origin_dz=origin_dz, base_xy=base, goal_xy=f["goal"], yaw_goal=f["yaw"])
        info["no_delay"] = True
        if tr.checks.get("fallback"):
            info["reason"] = "carry fallback"; return None, info
    P = tr.p; T = int(tr.T); z_c = float(P[-1, 2])
    if z_rel >= z_c - 0.005:
        info["reason"] = "no descent"; return None, info
    a_d = prm.a_max * (float(c.cl_internal_descent) if getattr(ctx, "caddy_internal", False) else 1.0)   # internal grasp: gentler
    T_d = max(mj_duration(z_c - z_rel, prm.v_max, a_d), 1)              # descent (the object slides off the fingers as it stops)
    rel0 = B.corners - site                                            # held body corners relative to the site (upright, at the grasp)
    yaw = np.array([np.arctan2(Rk[1, 0], Rk[0, 0]) for Rk in tr.R]); yaw = yaw - np.arctan2(R0[1, 0], R0[0, 0])
    lev_end = 0
    if c.cl_level_passes > 0:
        lev_end = int(c.cl_level_at) + int(c.cl_level_passes) * (int(c.cl_level_ramp) + int(c.cl_level_gap))

    def path(t_d):
        n = max(T, t_d + T_d)
        Q = np.array([P[min(t, T)] for t in range(n + 1)], float)
        Q[:, 2] = Q[:, 2] + (z_rel - z_c) * mj(np.clip((np.arange(n + 1) - t_d) / T_d, 0.0, 1.0))
        return Q

    def ok(Q, t_d):
        for t in range(t_d, len(Q)):                                   # before t_d: the drop carry, checked by plan_transport
            cor = rel0.copy(); cor[:, :2] = cor[:, :2] @ _rot(yaw[min(t, T)]).T; cor = cor + Q[t]
            low = cor[cor[:, 2] < wt + c.cl_margin_z]
            if len(low) and (t < T + int(c.cl_settle) or (c.cl_center and t <= j_c + int(c.cl_center_ramp))
                             or not all(_inside(x[:2], lo, hi, c.cl_wall_margin) for x in low)):
                return False                                           # below the wall tops only once the horizontal move has ended
        return True

    j_c = max(lev_end, T - int(c.cl_center_ramp))                      # centring: measured here, done before the body goes below the walls
    t_d = None
    for t in range(max(lev_end, int(tr.t_h)), T + 1):
        if ok(path(t), t):
            t_d = t; break
    if t_d is None:
        info["reason"] = "descent blocked"; return None, info
    Q = path(t_d); n = len(Q) - 1
    Rs = np.stack([tr.R[min(t, T)] for t in range(n + 1)])
    tr.p, tr.R, tr.T = Q, Rs, n
    tr.mode = "plunge"; tr.t_d = int(t_d); tr.T_d = int(T_d); tr.z_end = float(z_rel)
    tr.checks["caddy_level"] = info
    info.update(t_d=int(t_d), T_d=int(T_d), z_release=round(z_rel, 4), z_cruise=round(z_c, 4), lev_end=int(lev_end))
    skill.cl_lev = []                                                  # relevel passes (filled in reference)
    skill.cl_ctr = dict(ctr=0.5 * (lo[:2] + hi[:2]), goal=Q[-1, :2].copy(), t_d=int(j_c))
    return tr, info


def center(skill, j: int, q: np.ndarray, q1: np.ndarray):
    """LiftArcDrop.reference (ctrl.cl_center): at the end of the levelling (or cl_center_ramp steps before the horizontal move
    ends), the held body's measured footprint (its collision-geom box corners, xy box) relative to the measured grip site gives
    the site goal that centres it in the interior; the rest of the path is shifted there (min-jerk over cl_center_ramp steps, at
    most cl_center_max), done before any part of the body goes below the wall tops (level_transport). A held object slips in the hand
    during the carry (8 mm toward the side wall is enough for its rim to land on the wall top as it falls)."""
    ctx = skill.ctx; c = ctx.ctrl; st = getattr(skill, "cl_ctr", None)
    if st is None or not c.cl_center:
        return q, q1
    if "shift" not in st and j >= st["t_d"]:
        sn = S.snapshot(ctx.env.sim); B = sn.bodies[ctx.tkey]
        o = 0.5 * (B.corners[:, :2].min(0) + B.corners[:, :2].max(0)) - sn.site_pos[:2]
        d = (st["ctr"] - o) - st["goal"]; n = float(np.linalg.norm(d))
        if n > c.cl_center_max:
            d = d * (c.cl_center_max / n)
        st.update(shift=d, j0=int(j))
        info = getattr(skill, "cl_info", None)
        if info is not None:
            info["center_mm"] = [round(1000 * float(x), 1) for x in d]
        from ..common.timing import mj                                 # the path itself is shifted (the release test uses its end)
        P = skill.transport.p; T = max(int(c.cl_center_ramp), 1)
        f = mj(np.clip((np.arange(len(P)) - j) / T, 0.0, 1.0))
        P[:, :2] = P[:, :2] + f[:, None] * d[None, :]
        q1 = q1 + np.r_[d * float(f[min(j + 1, len(P) - 1)]), 0.0]    # this step's q was read before the shift (f = 0 there)
    return q, q1


def follow_release(skill, k: int, q: np.ndarray, q1: np.ndarray):
    """LiftArcDrop.reference after the release (ctrl.cl_follow_v > 0): the hand keeps going down at cl_follow_v (ramped in over
    3 steps) while the pads open and starts the release rise only cl_follow_after steps after the predicted release lag,
    instead of rising during the opening (a pad still touching the object's rim lifts one side and the object wedges
    between the walls). Returns (q, q1) with the rise replaced."""
    ctx = skill.ctx; c = ctx.ctrl; ra = ctx.released_at; v = float(c.cl_follow_v)
    if ra is None or v <= 0.0:
        return q, q1
    from ..common.timing import release_rise
    pred = float(skill.release_pred or 0.0)
    t_old = ra + pred + c.release_rise_delay; t_new = ra + pred + float(c.cl_follow_after)
    on = getattr(c, "release_rise", 0.0) > 0

    def old(kk):
        return release_rise(kk - t_old, c.release_rise, c.release_rise_v, c.release_rise_ramp) if on else 0.0

    def new(kk):
        t = float(np.clip(kk - ra, 0.0, t_new - ra)); n = 3.0
        down = v * (t * t / (2 * n) if t <= n else (t - n / 2))
        return -down + (release_rise(kk - t_new, c.release_rise, c.release_rise_v, c.release_rise_ramp) if on else 0.0)

    q = q + np.array([0.0, 0.0, new(k) - old(k)]); q1 = q1 + np.array([0.0, 0.0, new(k + 1) - old(k + 1)])
    ctx._rise_v = new(k + 1) - new(k)
    return q, q1


def relevel(skill, j: int, R: np.ndarray) -> np.ndarray:
    """LiftArcDrop.reference: R turned by the measured tilt of the held body (module doc, 3)."""
    ctx = skill.ctx; c = ctx.ctrl
    lev = getattr(skill, "cl_lev", None)
    if lev is None:
        return R
    from ..common.rotation import rodrigues
    from ..common.timing import mj
    p = len(lev)
    if p < c.cl_level_passes:
        j0 = int(c.cl_level_at) + p * (int(c.cl_level_ramp) + int(c.cl_level_gap))
        if j >= j0 and (p == 0 or j >= lev[-1][0] + lev[-1][3]):
            _, d = S._raw(ctx.env.sim); zp = d.xmat[ctx._tb].reshape(3, 3)[:, 2].copy()
            ax = np.cross(zp, np.array([0.0, 0.0, 1.0])); n = float(np.linalg.norm(ax))
            ang = min(float(np.arcsin(np.clip(n, 0.0, 1.0))), np.radians(c.cl_level_max) - sum(L[2] for L in lev))
            Rh = R                                                     # the hand at the measurement: reference + earlier passes
            for L in lev:
                Rh = Rh @ rodrigues(L[1] * L[2])
            loc = Rh.T @ ((ax / n) if n > 1e-9 else np.zeros(3))
            lev.append((int(j), loc, max(0.0, ang), int(c.cl_level_ramp)))
            info = getattr(skill, "cl_info", None) or {}
            info.setdefault("passes", []).append(dict(at=int(j), tilt_deg=round(float(np.degrees(np.arcsin(np.clip(n, 0, 1)))), 2),
                                                      turn_deg=round(float(np.degrees(max(0.0, ang))), 2)))
            skill.cl_info = info
    info = getattr(skill, "cl_info", None)
    if info is not None:                                               # record the held body's tilt at the descent and the release
        tr = skill.transport
        for key, due in (("tilt_descent_deg", j >= int(tr.t_d)), ("tilt_release_deg", ctx.released_at is not None)):
            if due and key not in info:
                _, d = S._raw(ctx.env.sim); zz = float(d.xmat[ctx._tb].reshape(3, 3)[2, 2])
                info[key] = round(float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0)))), 2)
    out = R
    for j0, loc, ang, T in lev:
        if ang <= 0.0 or j <= j0:
            continue
        out = out @ rodrigues(loc * ang * float(mj(np.clip((j - j0) / T, 0.0, 1.0))))
    g = float(c.cl_level_track)                                        # tracking: the residual tilt fed back, rate-limited, from the
    if g > 0.0 and len(lev) >= c.cl_level_passes:                     # end of the passes until the release
        C = getattr(skill, "cl_trk", None)
        if C is None:
            C = skill.cl_trk = np.eye(3); skill.cl_trk_j = -1; skill.cl_trk_sum = 0.0
        if j > skill.cl_trk_j and ctx.released_at is None and (not lev or j >= lev[-1][0] + lev[-1][3]):
            skill.cl_trk_j = j
            _, d = S._raw(ctx.env.sim); zp = d.xmat[ctx._tb].reshape(3, 3)[:, 2].copy()
            ax = np.cross(zp, np.array([0.0, 0.0, 1.0])); n = float(np.linalg.norm(ax))
            room = np.radians(c.cl_level_max) - sum(L[2] for L in lev) - skill.cl_trk_sum
            inc = min(g * float(np.arcsin(np.clip(n, 0.0, 1.0))), np.radians(c.cl_level_rate), max(0.0, room))
            if n > 1e-9 and inc > 0.0:
                loc = (out @ C).T @ (ax / n)
                C = skill.cl_trk = C @ rodrigues(loc * inc); skill.cl_trk_sum += inc
            if getattr(skill, "cl_info", None) is not None:
                skill.cl_info.setdefault("track", []).append([int(j), round(float(np.degrees(np.arcsin(np.clip(n, 0, 1)))), 2), round(float(np.degrees(inc)), 3)])
        out = out @ C
    return out
