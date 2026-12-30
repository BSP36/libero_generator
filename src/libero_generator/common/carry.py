"""Skill: carry a held object from its grasp pose to a destination (vertical lift, cruise height
from the held object's bottom plus margin, horizontal move, rounded corner); optional end
modes 'drop' (stop above the destination) and 'plunge' (lower into the goal region), optional
yaw twist."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import footprint, hpath
from .params import PlanParams
from .profile import required_z_hollow, required_z_parts
from .rotation import rodrigues, rot2, wrap
from .scene import GripperPart, Scene, find_body, find_body_prefix
from .timing import Law, mj, mj_duration
from .variation import Variation, scaled

@dataclass
class Transport:
    p: np.ndarray                 # (T+1, 3) grip site reference from the grasp pose to the release / plunge end pose
    R: np.ndarray                 # (T+1, 3, 3) orientation reference (yaw twist applied)
    T: int
    t_h: int                      # horizontal move start
    T_h: int
    T_v: int
    z_cruise: float
    goal_xy: np.ndarray
    held_part: GripperPart
    profile: dict                 # progress-indexed: u, xy, req, binding
    checks: dict
    mode: str = "drop"
    t_d: int | None = None        # plunge: descent start
    T_d: int | None = None
    z_end: float | None = None


def held_part(scene: Scene, held: str, p_site: np.ndarray) -> GripperPart:
    """The held object as one more gripper part: its box in the finger frame, centred on the object (du, dw from the site),
    not on the site (a box symmetric about the site doubles the grasp offset: the 8 cm cream cheese becomes 14 cm long)."""
    B = scene.bodies[held]; fa = scene.finger_axis[:2]; fw = np.array([-fa[1], fa[0]])
    cor = B.corners - p_site
    pu, pw = cor[:, :2] @ fa, cor[:, :2] @ fw
    return GripperPart("held:" + held, float(cor[:, 2].min()), float(cor[:, 2].max()), float(np.max(np.linalg.norm(cor[:, :2], axis=1))),
                       False, float(0.5 * (pu.max() - pu.min())), float(0.5 * (pw.max() - pw.min())),
                       float(0.5 * (pu.max() + pu.min())), float(0.5 * (pw.max() + pw.min())))


def held_part_obb(scene: Scene, held: str, p_site: np.ndarray) -> GripperPart:
    """held_part with the object's own footprint rectangle (principal axes, `rot` from the finger axis) instead of its box in the
    finger frame: a book held 14 deg askew is 57 mm thick in the finger frame and 29 mm in its own (the 55 mm front compartment)."""
    B = scene.bodies[held]; fa = scene.finger_axis[:2] / max(np.linalg.norm(scene.finger_axis[:2]), 1e-9); fw = np.array([-fa[1], fa[0]])
    c, axes, widths = footprint(B.corners)
    cor = B.corners - p_site; off = c - p_site[:2]
    rot = float(np.arctan2(axes[0][1], axes[0][0]) - np.arctan2(fa[1], fa[0]))
    return GripperPart("held:" + held, float(cor[:, 2].min()), float(cor[:, 2].max()), float(np.max(np.linalg.norm(cor[:, :2], axis=1))),
                       False, float(0.5 * widths[0]), float(0.5 * widths[1]), float(off @ fa), float(off @ fw), rot)


def plan_transport(scene: Scene, held: str, dest: str, p0: np.ndarray, prm: PlanParams = PlanParams(), var: dict | None = None,
                   n_u: int = 801, R0: np.ndarray | None = None, region: tuple | None = None, origin_dz: float = 0.0,
                   base_xy: np.ndarray | None = None, goal_xy: np.ndarray | None = None, yaw_goal: float | None = None,
                   held_obb: bool = False) -> Transport:
    """Vertical lift, cruise at the height the profile of the line grasp -> destination requires (the held object as
    a gripper part), horizontal move at that height, the corner rounded by an early horizontal start.
    mode 'drop' (prm.place): release over the destination at the cruise height.
    mode 'plunge': the object is carried into the destination region without stopping: a third min-jerk component
    lowers it to `z_end` (origin `plunge_depth` below the region top, or the deepest safe height for 'deep').
    held_obb: the held object as its own footprint rectangle (held_part_obb).
    Twist (prm.twist = alpha): the gripper yaw follows alpha x the change of the hand's azimuth about the robot base."""
    var = var or Variation().draw()
    prm = scaled(prm, var["speed"])
    held = find_body(scene, held); dkey = find_body_prefix(scene, dest)
    part = (held_part_obb if held_obb else held_part)(scene, held, scene.site_pos)
    parts = list(scene.gripper) + [part]
    plunge = prm.place == "plunge" and region is not None
    if goal_xy is None:                                            # default: the region / destination centre
        goal_xy = (0.5 * (region[0][:2] + region[1][:2])) if plunge else footprint(scene.bodies[dkey].corners)[0]
    goal_xy = np.asarray(goal_xy, float)
    inner = (np.array(region[0], float), np.array(region[1], float)) if plunge else None
    z0 = float(p0[2]); u0 = scene.finger_axis[:2]
    D_h = float(np.linalg.norm(goal_xy - p0[:2]))
    law = Law(D_h, prm.v_max, prm.a_max, prm.timing); T_h = max(law.T, 1)
    bxy = np.zeros(2) if base_xy is None else np.asarray(base_xy, float)[:2]
    az0 = np.arctan2(*(p0[:2] - bxy)[::-1])

    def twist(xy):
        if yaw_goal is not None:                                    # align the held object: the yaw follows the path progress
            prog = np.clip(((np.asarray(xy) - p0[:2]) @ (goal_xy - p0[:2])) / max(D_h ** 2, 1e-12), 0.0, 1.0)
            return yaw_goal * prog
        az = np.arctan2(xy[..., 1] - bxy[1], xy[..., 0] - bxy[0])
        return prm.twist * wrap(az - az0)

    if getattr(prm, "carry_path", "arc") == "profile" and not plunge:
        return _profile_transport(scene, held, dkey, part, parts, p0, goal_xy, prm, var, n_u, R0, twist, u0)
    sub = prm.substeps
    best = None; fallback = None
    for bulge in (var["bulge_t"], var["bulge_t"] / 2, var["bulge_t"] / 4, 0.0):
        ug = np.linspace(0.0, 1.0, n_u); xy = hpath(p0[:2], goal_xy, ug, bulge); psi = twist(xy)
        rq = [required_z_hollow(scene, parts, {held}, xy[i], rot2(u0, psi[i]), prm, dkey, inner) for i in range(n_u)]
        req = np.array([r[0] for r in rq]); who = [r[1] for r in rq]
        z_cruise = float(max(np.max(req), z0 + prm.min_lift) + var["lift_extra"])
        law_v = Law(z_cruise - z0, prm.v_max, prm.a_max, prm.timing_v); T_v = max(law_v.T, 1)
        if plunge:
            z_top = float(inner[1][2])
            if prm.plunge_depth == "deep":
                z_end = float(req[-1]) + 0.005                         # as low as the hollow profile allows at the centre
            else:
                z_end = z_top - float(prm.plunge_depth) - origin_dz     # origin this far below the region top
            z_end = float(max(z_end, req[-1]))
            T_d = max(mj_duration(z_cruise - z_end, prm.v_max, prm.a_max), 1)
        found = None
        for t_h in range(0, T_v + 1):
            d_range = range(t_h, t_h + T_h + 1) if plunge else [None]
            for t_d in d_range:
                T = t_h + T_h if not plunge else max(t_h + T_h, t_d + T_d)
                t = np.arange(0, T * sub + 1) / sub
                uh = law(t - t_h); zt = z0 + (z_cruise - z0) * law_v(t)
                if plunge:
                    zt = zt + (z_end - z_cruise) * mj((t - t_d) / T_d)
                idx = np.clip(np.round(uh * (n_u - 1)).astype(int), 0, n_u - 1)
                lo = np.minimum(idx, np.r_[idx[:1], idx[:-1]]); hi = np.maximum(idx, np.r_[idx[1:], idx[-1:]])
                need = np.array([req[a:b + 1].max() for a, b in zip(lo, hi)])
                need[uh <= 1e-9] = -np.inf                             # still straight above the grasp: the lift itself is free (a
                # neighbour within the margin puts the start column above the grasp height, which would fail every rounded corner)
                margin = float(np.min(zt - need))
                if margin < -1e-6:
                    continue
                tk = np.arange(T + 1, dtype=float)
                z_k = z0 + (z_cruise - z0) * law_v(tk) + ((z_end - z_cruise) * mj((tk - t_d) / T_d) if plunge else 0.0)
                P = np.c_[hpath(p0[:2], goal_xy, law(tk - t_h), bulge), z_k]
                vpk = float(np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)))
                if vpk <= 1.05 * prm.v_max:
                    found = (t_h, T, P, margin, vpk, t_d); break
            if found is not None:
                break
        if found is not None:
            best = (bulge, found, req, who, xy, ug, z_cruise, T_v); break
    if best is None:                                               # sharp L at the cruise height (lift, then move), no plunge
        plunge = False; fallback = "sharp_L"
        bulge = 0.0; ug = np.linspace(0, 1, n_u); xy = hpath(p0[:2], goal_xy, ug)
        rq = [required_z_parts(scene, parts, {held}, xy[i], u0, prm.margin_xy, prm.tr_margin_z) for i in range(n_u)]
        req = np.array([r[0] for r in rq]); who = [r[1] for r in rq]
        z_cruise = float(max(np.max(req), z0 + prm.min_lift) + var["lift_extra"])
        law_v = Law(z_cruise - z0, prm.v_max, prm.a_max, prm.timing_v); T_v = max(law_v.T, 1)
        t_h = T_v; T = t_h + T_h; tk = np.arange(T + 1, dtype=float)
        P = np.c_[hpath(p0[:2], goal_xy, law(tk - t_h)), z0 + (z_cruise - z0) * law_v(tk)]
        best = (0.0, (t_h, T, P, 0.0, float(np.max(np.linalg.norm(np.diff(P, axis=0), axis=1))), None), req, who, xy, ug, z_cruise, T_v)
    bulge, (t_h, T, P, margin, vpk, t_d), req, who, xy, ug, z_cruise, T_v = best
    if var["delay"] > 0 and fallback is None and not plunge:       # variation: start the move later (higher, still checked by construction)
        d_ = int(round(var["delay"] * T_h * 0.5)); t_h2 = min(t_h + d_, T_v); T = t_h2 + T_h; tk = np.arange(T + 1, dtype=float)
        P = np.c_[hpath(p0[:2], goal_xy, law(tk - t_h2), bulge), z0 + (z_cruise - z0) * law_v(tk)]; t_h = t_h2
    R0 = np.eye(3) if R0 is None else R0
    Rs = np.stack([rodrigues([0.0, 0.0, float(twist(q[:2]))]) @ R0 for q in P])
    checks = dict(min_margin=float(margin), v_peak=float(vpk), bulge=float(bulge), D_h=D_h, held_bottom_dz=part.z_lo,
                  held_box=dict(eu=part.eu, ew=part.ew), dest=dkey, fallback=fallback, binding=max(zip(req, who))[1], timing=law.kind,
                  twist_deg=float(np.degrees(twist(P[-1, :2]))), mode=("plunge" if plunge else "drop"))
    return Transport(p=P, R=Rs, T=int(T), t_h=int(t_h), T_h=int(T_h), T_v=int(T_v), z_cruise=z_cruise, goal_xy=goal_xy, held_part=part,
                     profile=dict(u=ug, xy=xy, req=req, binding=who), checks=checks, mode=("plunge" if plunge else "drop"),
                     t_d=(int(t_d) if plunge else None), T_d=(int(T_d) if plunge else None), z_end=(float(z_end) if plunge else None))


def transport_summary(tr: Transport) -> dict:
    return dict(T=tr.T, t_h=tr.t_h, T_h=tr.T_h, T_v=tr.T_v, z_cruise=tr.z_cruise, goal_xy=tr.goal_xy.tolist(), checks=tr.checks,
                mode=tr.mode, t_d=tr.t_d, T_d=tr.T_d, z_end=tr.z_end)


def rise_curve(s, z0: float, h0: float, H: float, L: float, n: float, family: str = "superellipse") -> np.ndarray:
    """Height over horizontal travel s: a straight lift of h0 at s = 0, then a rise of H over L, flat beyond.
    'superellipse': (1 - s/L)^n + ((z - z0 - h0) / H)^n = 1 (vertical tangent at its start, horizontal at its end).
    'power': z - z0 - h0 = H (1 - (1 - s/L)^n) (a diagonal start, slope n H / L)."""
    x = np.clip(np.asarray(s, float) / max(L, 1e-9), 0.0, 1.0)
    if family == "power":
        return z0 + h0 + H * (1.0 - (1.0 - x) ** n)
    return z0 + h0 + H * (1.0 - (1.0 - x) ** n) ** (1.0 / n)


def path_timing(P: np.ndarray, v_max: float, a: float, a_n: float, smooth: int = 5, flat_extra: int = 10, resample: float = 0.0) -> np.ndarray:
    """Per-step positions along a dense 3-D path P: constant acceleration a, speed at most v_max and at most
    sqrt(a_n / curvature), from rest to rest. One constant cruise speed (the lowest cap) is preferred while it costs
    at most `flat_extra` steps. The speed row is box-smoothed over `smooth` steps.
    resample > 0: the time law runs on a grid refined to that arc-length spacing (m)."""
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]; P = P[keep]   # repeated points (a zero straight lift)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); g = np.r_[0.0, np.cumsum(d)]; L = float(g[-1])
    if L < 1e-6:
        return P[[0, -1]]
    t1 = np.gradient(P, g, axis=0); t2 = np.gradient(t1, g, axis=0); kap = np.linalg.norm(t2, axis=1)
    kap = np.convolve(kap, np.ones(9) / 9, mode="same")
    cap = np.minimum(v_max, np.sqrt(a_n / np.maximum(kap, 1e-9)))

    def run(c):
        v = c.copy(); v[0] = 0.0; v[-1] = 0.0
        for i in range(1, len(g)):
            v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a * (g[i] - g[i - 1])))
        for i in range(len(g) - 2, -1, -1):
            v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a * (g[i + 1] - g[i])))
        t = np.r_[0.0, np.cumsum(2 * np.diff(g) / np.maximum(v[1:] + v[:-1], 1e-9))]
        return t
    v_flat = float(np.min(cap[(g > 0.02 * L) & (g < 0.98 * L)])) if len(g) > 10 else float(cap.min())
    if resample > 0:                                                    # the time law on a refined grid (same polyline)
        gf = np.unique(np.r_[g, np.linspace(0.0, L, max(int(np.ceil(L / resample)), 2) + 1)])
        cap = np.interp(gf, g, cap); P = np.stack([np.interp(gf, g, P[:, k]) for k in range(3)], axis=1); g = gf
    t = run(cap)
    tf = run(np.full(len(g), v_flat))
    if tf[-1] <= t[-1] + flat_extra:
        t = tf
    n = max(int(np.ceil(t[-1] - 1e-6)), 2)
    l = np.interp(np.linspace(0.0, t[-1], n + 1), t, g)
    ds = np.convolve(np.diff(l), np.ones(smooth) / smooth); l = np.r_[0.0, np.cumsum(ds)]
    return np.stack([np.interp(l, g, P[:, k]) for k in range(3)], axis=1)


def _profile_transport(scene, held, dkey, part, parts, p0, goal_xy, prm, var, n_u, R0, twist, u0):
    """Carry shaped by the height profile along the route: a straight lift of h0, then one rise curve (rise_curve)
    reaching the cruise height at horizontal travel L, flat beyond. For each h0 (carry_h0_step steps) the longest L
    whose curve stays above the profile; each candidate is timed along its 3-D length (path_timing) and the one
    with the fewest steps kept (ties: the longer L)."""
    z0 = float(p0[2]); bulge = var["bulge_t"]
    ug = np.linspace(0.0, 1.0, n_u); xy = hpath(p0[:2], goal_xy, ug, bulge); psi = twist(xy)
    rq = [required_z_hollow(scene, parts, {held}, xy[i], rot2(u0, psi[i]), prm, dkey, None) for i in range(n_u)]
    req = np.array([r[0] for r in rq]); who = [r[1] for r in rq]
    sxy = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]; D = float(sxy[-1])
    z_cruise = float(max(np.max(req), z0 + prm.min_lift) + var["lift_extra"])
    need = np.where(sxy > 1e-9, req, -np.inf)                       # s = 0: the straight lift out of the grasp is free
    Htot = z_cruise - z0
    fams = [("superellipse", float(prm.carry_n))] + [("power", float(m)) for m in prm.carry_power]
    cands = []
    for fam, n in fams:
        for h0 in (np.arange(0.0, Htot - 0.01 + 1e-9, prm.carry_h0_step) if fam == "superellipse" else [0.0]):
            H = Htot - h0; Lbest = None
            for L in np.arange(D, prm.carry_L_step - 1e-9, -prm.carry_L_step):
                if np.all(rise_curve(sxy, z0, h0, H, L, n, fam) >= need - 1e-6):
                    Lbest = float(L); break
            if Lbest is None:
                continue
            cands.append((fam, n, h0, Lbest))
            if Lbest >= D - 1e-9:
                break
    if not cands:
        cands = [("superellipse", float(prm.carry_n), Htot, D)]       # lift fully, then move
    timed = []
    for fam, n, h0, L in cands:
        sd = np.linspace(0.0, D, max(int(np.ceil(D / 0.0005)), 2) + 1)
        zs = rise_curve(sd, z0, h0, Htot - h0, L, n, fam)
        m_ = max(int(np.ceil(h0 / 0.0005)), 1) + 1
        lift = np.c_[np.tile(p0[:2], (m_, 1)), np.linspace(z0, z0 + h0, m_)]
        Pd = np.vstack([lift, np.c_[np.stack([np.interp(sd, sxy, xy[:, 0]), np.interp(sd, sxy, xy[:, 1])], 1), zs][1:]])
        P = path_timing(Pd, prm.v_max, prm.a_max, prm.carry_an, prm.carry_smooth)
        jerk = float(np.mean(np.linalg.norm(np.diff(P, 3, axis=0), axis=1))) if len(P) > 4 else 0.0
        timed.append((len(P), jerk, P, fam, n, h0, L))
    n_min = min(x[0] for x in timed)                                 # fewest steps; within one step of it, the lowest jerk
    _, _, P, fam, n, h0, L = min((x for x in timed if x[0] <= n_min + 1), key=lambda x: x[1])
    T = len(P) - 1
    Rs = np.stack([rodrigues([0.0, 0.0, float(twist(q[:2]))]) @ (np.eye(3) if R0 is None else R0) for q in P])
    margin = float(np.min(rise_curve(sxy, z0, h0, Htot - h0, L, n, fam) - need))     # on the checked grid (s = 0 exempt)
    vpk = float(np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    t_h = int(np.argmax(np.linalg.norm(P[:, :2] - p0[:2], axis=1) > 1e-6))
    checks = dict(min_margin=margin, v_peak=vpk, bulge=float(bulge), D_h=D, held_bottom_dz=part.z_lo, held_box=dict(eu=part.eu, ew=part.ew),
                  dest=dkey, fallback=None, binding=max(zip(req, who))[1], timing="profile", twist_deg=float(np.degrees(twist(P[-1, :2]))),
                  mode="drop", path="profile", family=fam, h0=float(h0), L=float(L), n=float(n), candidates=len(cands))
    return Transport(p=P, R=Rs, T=int(T), t_h=t_h, T_h=int(T - t_h), T_v=0, z_cruise=z_cruise, goal_xy=goal_xy, held_part=part,
                     profile=dict(u=ug, xy=xy, req=req, binding=who), checks=checks, mode="drop")
