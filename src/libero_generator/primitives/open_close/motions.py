"""Motion plans of open_close: an approach to a pre-contact pose
checked with the posed gripper (common.posed, the hand may be tilted), and the contact motions (drawer
hook + pull, drawer push, door push along the arc). Plans are site position / orientation sequences per
env step."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common.paths import Path, blend, concat, linear, retime, slerp  # noqa: F401  (re-exported for this primitive)
from ...common.rotation import log_rot, rodrigues
from ...common.timing import Law, axis_limits, mj, peak_speed


def approach(p0, R0, p1, R1, prm, parts, obs, margin: float, n_check: int = 2, rises=(0.03, 0.06, 0.09, 0.12), budget: int = 0,
             lifts=(), lift_hold: int = 0, lift_dirs=((0.0, 0.0, 1.0),)) -> Path:
    """Start -> pre-contact pose. Horizontal S-curve, orientation interpolated with the horizontal progress, vertical
    rise or descent overlapped with the move: the descent start is the earliest whose posed clearance stays
    >= margin. When no descent timing keeps the margin, a rise of `rises` from t = 0 is added and the descent
    searched again; only then a sharp L. budget > 0 caps the number of posed path checks of the rise search
    (info["budget_spent"]). lifts: when the start itself is within the margin, first straight up (or along the next
    of lift_dirs) by the smallest of these that clears it."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1[:2] - p0[:2]; D = float(np.linalg.norm(d))
    vh, ah = axis_limits(prm, d)
    law = Law(D, vh, ah, prm.timing) if D > 1e-4 else None
    ang = float(np.linalg.norm(log_rot(R1 @ R0.T)))
    T_rot = int(np.ceil(1.875 * ang / prm.w_max)) if ang > 1e-4 else 0
    T_h = max(law.T if law else 0, T_rot, 1)
    if law is not None and law.T < T_h:
        law = Law(D, D * 1.875 / T_h, ah, "minjerk")
    dz = float(p1[2] - p0[2]); law_v = Law(abs(dz), prm.v_max, prm.a_max, prm.timing_v) if abs(dz) > 1e-4 else None
    T_v = law_v.T if law_v else 0

    def build(t_d):
        T = max(T_h, t_d + T_v)
        t = np.arange(T + 1, dtype=float)
        uh = law(t) if law else np.ones_like(t)
        ur = mj(t / T_h) if T_rot > (law.T if law else 0) else uh
        z = p0[2] + dz * (law_v(t - t_d) if law_v else 0.0)
        P = np.c_[p0[:2] + np.outer(uh, d), z]
        return P, slerp(R0, R1, np.clip(ur, 0, 1))

    starts = range(0, T_h + 1) if dz < 0 else [0]                    # a rise starts at once, a descent as early as clear
    best = None
    c0, _w0 = posed.path_clearance(np.asarray(p0, float)[None], np.asarray(R0)[None], R0, parts, obs, every=1)
    blocked = c0 < margin                                             # every candidate path starts at p0 (always checked): when the
    if blocked:
        for h, u in [(h, u) for u in lift_dirs for h in lifts]:
            q0 = np.asarray(p0, float) + h * np.asarray(u, float) / np.linalg.norm(u)
            if posed.path_clearance(q0[None], np.asarray(R0)[None], R0, parts, obs, every=1)[0] >= margin:
                hold = Path(np.repeat(np.asarray(p0, float)[None], lift_hold + 1, 0), np.repeat(np.asarray(R0)[None], lift_hold + 1, 0), {})
                up = concat(hold, linear(p0, R0, q0, R0, prm.v_max, prm.a_max))      # the fingers open first (lift_hold steps)
                rest = approach(q0, R0, p1, R1, prm, parts, obs, margin, n_check, rises, budget)
                J = concat(up, rest)
                return Path(J.p, J.R, dict(rest.info, lift=h, lift_dir=list(u), lift_T=len(up.p) - 1, start_blocked_mm=round(1000 * c0, 1)))
    for t_d in ([] if blocked else starts):                           # start itself is within the margin (the hand just let go of an
        # object, N-05) no search can succeed; skipping it returns the same sharp L
        P, Rs = build(t_d)
        if peak_speed(P, prm) > 1.05 * max(prm.v_max, vh):
            continue
        c, where = posed.path_clearance(P, Rs, R0, parts, obs, every=n_check)
        if c >= margin:
            best = (t_d, P, Rs, c, where); break
    fallback = None; spent = False
    if best is None:                                                  # an obstacle between start and pose (the open microwave door):
        left = [budget] if budget > 0 else None                       # rise first (overlapped with the move), descend once past it
        for rise in ([] if blocked else rises):
            r = _rise_plan(p0, R0, p1, R1, prm, parts, obs, margin, n_check, law, d, T_h, T_rot, rise, left)
            if r is not None:
                P, Rs, c, where, t_d, T_v2 = r
                return Path(P, Rs, dict(T_h=T_h, T_v=T_v2, t_d=t_d, T_rot=T_rot, clearance=c, binding=where, fallback=None, rise=rise))
            if left is not None and left[0] <= 0:
                spent = True; break
        t_d = T_h; P, Rs = build(t_d); c, where = posed.path_clearance(P, Rs, R0, parts, obs, every=n_check); fallback = "sharp_L"
        best = (t_d, P, Rs, c, where)
    t_d, P, Rs, c, where = best
    info = dict(T_h=T_h, T_v=T_v, t_d=t_d, T_rot=T_rot, clearance=c, binding=where, fallback=fallback)
    if spent:
        info["budget_spent"] = budget
    if blocked:
        info["start_blocked_mm"] = round(1000 * c0, 1)
    return Path(P, Rs, info)


def _rise_plan(p0, R0, p1, R1, prm, parts, obs, margin, n_check, law, d, T_h, T_rot, rise, left=None):
    """Approach with a rise of `rise` from t = 0, the horizontal move starting t_h0 steps later and the descent to
    p1 starting at t_d; the first (t_h0, t_d) in increasing order that keeps the margin. left: [checks still allowed]
    (decremented; None: unlimited); None is returned once it reaches 0."""
    law_u = Law(rise, prm.v_max, prm.a_max, prm.timing_v)
    dz = float(p1[2] - p0[2] - rise); law_v = Law(abs(dz), prm.v_max, prm.a_max, prm.timing_v) if abs(dz) > 1e-4 else None
    T_v = law_v.T if law_v else 0
    for t_h0 in range(0, law_u.T + 1, 2):
        for t_d in range(t_h0, t_h0 + T_h + 1):
            T = max(t_h0 + T_h, t_d + T_v, law_u.T)
            t = np.arange(T + 1, dtype=float)
            uh = law(t - t_h0) if law else np.ones_like(t)
            uh = np.where(t < t_h0, 0.0, uh)
            ur = mj(np.clip((t - t_h0) / T_h, 0, 1)) if T_rot > (law.T if law else 0) else uh
            z = p0[2] + rise * law_u(t) + dz * (law_v(t - t_d) if law_v else 0.0)
            P = np.c_[p0[:2] + np.outer(uh, d), z]
            if peak_speed(P, prm) > 1.05 * prm.v_max * 1.4:
                continue
            Rs = slerp(R0, R1, np.clip(ur, 0, 1))
            if left is not None:
                if left[0] <= 0:
                    return None
                left[0] -= 1
            c, where = posed.path_clearance(P, Rs, R0, parts, obs, every=n_check)
            if c >= margin:
                return P, Rs, c, where, t_d, T_v
    return None


def arc(p0, R0, anchor, axis, dtheta: float, w: float, a: float, rotate_hand: bool = False) -> Path:
    """Site moved along a circle about an axis (door push); the hand keeps its orientation unless rotate_hand."""
    law = Law(abs(dtheta), w, a, "scurve"); T = max(law.T, 2)
    u = law(np.arange(T + 1, dtype=float))
    Rs = [rodrigues(np.asarray(axis) * dtheta * x) for x in u]
    P = np.stack([anchor + Rk @ (np.asarray(p0) - anchor) for Rk in Rs]); P[:, 2] = p0[2]
    RR = np.stack([(Rk @ R0) if rotate_hand else R0 for Rk in Rs])
    return Path(P, RR, dict(T=T, dtheta=dtheta))


def follow(c0, o0, R0, anchor, axis, dtheta: float, k: float, w: float, a: float, tilt=None, press=None) -> Path:
    """Hand following a point of a turning door: the door-fixed point c0 moves on its circle about the axis, the
    hand's yaw turns by k times the door angle and the site keeps the offset o0 from that point, turned with the
    hand (k = 1: rigid with the door). tilt = (base_xy, deg, u0): from progress u0 on, the hand tilts about the site
    so that its approach axis leans away from the robot base. press = (vector, steps): the site starts that much
    short of o0 and closes it with a min-jerk ramp over the first `steps` steps."""
    law = Law(abs(dtheta), w, a, "scurve"); T = max(law.T, 2)
    u = law(np.arange(T + 1, dtype=float))
    c0, o0, anchor, axis = (np.asarray(x, float) for x in (c0, o0, anchor, axis))
    P, RR = [], []
    ramp = np.ones(T + 1) if press is None else mj(np.clip(np.arange(T + 1) / max(press[1], 1), 0.0, 1.0))
    for x, r in zip(u, ramp):
        Rd = rodrigues(axis * dtheta * x); Rh = rodrigues(axis * dtheta * x * k)
        extra = np.zeros(3) if press is None else Rd @ (np.asarray(press[0], float) * (1.0 - r))
        P.append(anchor + Rd @ (c0 - anchor) + Rh @ o0 + extra); RR.append(Rh @ R0)
    P = np.array(P); P[:, 2] = c0[2] + o0[2]; RR = np.array(RR)
    if tilt is not None and tilt[1] > 0:
        base, deg, u0, rise = (tuple(tilt) + (0.0,))[:4]
        d = np.r_[P[-1][:2] - np.asarray(base, float), 0.0]; d /= np.linalg.norm(d)
        n = np.cross(RR[-1][:, 2], d); n /= max(np.linalg.norm(n), 1e-9)
        s = mj(np.clip((u - u0) / max(1.0 - u0, 1e-6), 0.0, 1.0))
        RR = np.stack([rodrigues(n * np.radians(deg) * si) @ Rk for si, Rk in zip(s, RR)])
        P[:, 2] += rise * s                                             # and rises with it (the hand box clears the door's top)
    return Path(P, RR, dict(T=T, dtheta=dtheta, k=k, u=u))


def line_arc(p_start, p_contact, R0, anchor, axis, dtheta: float, v: float, a: float, n: int = 400) -> Path:
    """The straight move to the door (along the arc's tangent at the contact point) and the push along the arc as one curve, timed
    by one S-curve law on its length (no stop at the door: the push continues at the arrival speed)."""
    p_start, p_contact, anchor = (np.asarray(x, float) for x in (p_start, p_contact, anchor))
    L = np.linspace(0.0, 1.0, n)[:, None] * (p_contact - p_start) + p_start
    A = np.stack([anchor + rodrigues(np.asarray(axis) * dtheta * x) @ (p_contact - anchor) for x in np.linspace(0.0, 1.0, n)])
    A[:, 2] = p_contact[2]
    Q = np.vstack([L, A[1:]]); s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    law = Law(float(s[-1]), v, a, "scurve"); T = max(law.T, 2)
    u = law(np.arange(T + 1, dtype=float)) * s[-1]
    P = np.stack([np.interp(u, s, Q[:, i]) for i in range(3)], 1)
    return Path(P, np.repeat(np.asarray(R0)[None], T + 1, 0), dict(T=T, L=float(s[-1]), line=float(s[n - 1])))


def ray_hit(points, obs, direction) -> tuple[float, int, np.ndarray]:
    """How far the points can move along `direction` (unit) before the first of them enters one of the boxes `obs`
    (posed.obstacles format): (distance, box index, the hitting point's position at contact); (inf, -1, None) when none
    is hit. Slab test per point and box."""
    C, E, H, _ = obs
    if len(C) == 0 or len(points) == 0:
        return np.inf, -1, None
    u = np.asarray(direction, float)
    d = np.einsum("pok,ojk->poj", points[:, None, :] - C[None], E)          # (points, boxes, 3) local coordinates
    v = np.einsum("ojk,k->oj", E, u)[None].repeat(len(points), 0)           # direction in the box frames
    small = np.abs(v) < 1e-12
    vs = np.where(small, 1.0, v)
    t1, t2 = (-H[None] - d) / vs, (H[None] - d) / vs
    lo = np.where(small, np.where(np.abs(d) <= H[None], -np.inf, np.inf), np.minimum(t1, t2))
    hi = np.where(small, np.where(np.abs(d) <= H[None], np.inf, -np.inf), np.maximum(t1, t2))
    t_in, t_out = lo.max(axis=2), hi.min(axis=2)
    t = np.where((t_in <= t_out) & (t_out >= 0.0), np.maximum(t_in, 0.0), np.inf)
    i = np.unravel_index(int(np.argmin(t)), t.shape)
    if not np.isfinite(t[i]):
        return np.inf, -1, None
    return float(t[i]), int(i[1]), points[i[0]] + u * float(t[i])


def touch_line(p0, p_touch, p1, R, v_touch: float, v: float, a: float, extra: float = 0.004) -> Path:
    """Straight move p0 -> p1 (rest to rest) that passes p_touch (a contact on the way) slowly: speed up to v_touch, kept until
    `extra` past p_touch, then up to v and down to rest at p1. Each speed change is a min-jerk step whose peak acceleration is a
    (LIBERO-90 palm / gap pushes)."""
    p0, p_touch, p1 = (np.asarray(x, float) for x in (p0, p_touch, p1))
    L = float(np.linalg.norm(p1 - p0)); u = (p1 - p0) / max(L, 1e-9)
    d_t = min(float((p_touch - p0) @ u) + extra, L)

    def ramp(v_a, v_b):
        T = max(int(np.ceil(1.875 * abs(v_b - v_a) / a)), 1)
        return v_a + (v_b - v_a) * mj(np.arange(1, T + 1) / T)
    while True:
        up1 = ramp(0.0, v_touch); s1 = float(up1.sum())
        n_t = max(int(np.ceil((d_t - s1) / v_touch)), 0)
        up2 = ramp(v_touch, v); dn = ramp(v, 0.0)
        s_fix = s1 + n_t * v_touch + float(up2.sum()) + float(dn.sum())
        if s_fix <= L or v <= v_touch + 1e-4:
            break
        v = max(v_touch, 0.8 * v)                                           # short push: lower cruise speed
    n_c = max(int(np.ceil((L - s_fix) / v)), 0) if s_fix <= L else 0
    vel = np.concatenate([up1, np.full(n_t, v_touch), up2, np.full(n_c, v), dn])
    s = np.r_[0.0, np.cumsum(vel)]; s *= L / s[-1]
    return Path(p0 + np.outer(s, u), np.repeat(np.asarray(R)[None], len(s), 0), dict(T=len(s) - 1, v_touch=v_touch, v=v))
