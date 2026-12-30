"""Skill: approach and grasp an object resting on a support (grasp pose search, deformed-L
approach with the descent shifted as early as the height profile allows). Used by every
primitive that starts by picking something up."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import footprint, hpath, rect_hits_box
from .params import PlanParams
from .profile import ground_z, required_z
from .rotation import log_rot, quat_xyzw_to_mat, rodrigues, rot2, wrap
from .scene import Q_OPEN, Scene, find_body
from .timing import Law, axis_limits, descent, mj_duration, peak_speed, ramp_steps, vertical_law
from .variation import Variation, scaled

@dataclass
class Grasp:
    target: str
    xy: np.ndarray                # grasp point (footprint centre)
    z: float                      # grip site height at the grasp
    z_pre: float                  # pre-grasp height (finger tips margin_z above the object top)
    finger_axis: np.ndarray       # desired unit horizontal finger axis
    width: float                  # object width along the finger axis (whole footprint; used for the fit check)
    height: float                 # object box height
    top: float
    yaw_delta: float              # rotation about world z from the current finger axis (rad)
    bounds: dict = field(default_factory=dict)
    contact_width: float = 0.0    # width along the finger axis of the geoms at the pads' height band (close timing)


@dataclass
class Plan:
    p: np.ndarray                 # (T+1, 3) grip site reference, p[0] = start
    R: np.ndarray                 # (T+1, 3, 3) orientation reference
    T_h: int                      # horizontal move duration
    T: int                        # arrival step (= len(p) - 1)
    stages: list                  # [(start step, duration, dz)] of the descent components
    grasp: Grasp
    profile: dict                 # time-indexed: t, s, xy, req (required site z), ground, binding
    checks: dict


def low_box_depth(prm, height: float, widths) -> tuple | None:
    """PlanParams.low_box_depth (h_max, tip, tip_lo, tip_hi) when it applies to a box footprint of this height, else None."""
    v = tuple(getattr(prm, "low_box_depth", ()) or ())
    if len(v) < 4 or float(v[0]) <= 0.0 or height >= float(v[0]) or abs(widths[0] - widths[1]) < 0.1 * max(widths):
        return None
    return tuple(float(x) for x in v[:4])


MESH_TIP_ABOVE_BOX = 0.0035   # the finger mesh tip lies this far above the finger box bottom (common.scene.refine_hand)


def true_tip_dz(scene) -> float:
    """Height of the fingers' lowest real point below the grip site: scene.tip_dz when the hand was refined to its mesh
    (parts named '...:tip'), else the finger box bottom raised by MESH_TIP_ABOVE_BOX."""
    refined = any(str(p.name).endswith(":tip") for p in scene.gripper if p.finger)
    return float(scene.tip_dz) if refined else float(scene.tip_dz) + MESH_TIP_ABOVE_BOX


LOW_BOX_FLOOR_GUARD = 0.001   # low_box_depth never puts the real fingertips closer than this to the object's bottom


def depth_draw(var) -> float | None:
    """The varied plan's grasp-height draw u in [-1, 1] (the same stream as PlaceGrasp._grasp_u), None for the nominal plan."""
    seed = (var or {}).get("seed")
    if seed is None:
        return None
    return float(np.random.default_rng([int(seed), 0x6A5]).uniform(-1.0, 1.0))


def grasp_pose(scene: Scene, target: str, prm: PlanParams, yaw_pref: float = 0.0, depth_u: float | None = None) -> Grasp:
    """Grasp point, height and finger axis. Yaw (5 deg grid, half-turn symmetric) and the grasp point's offset along
    the footprint's major axis (5 mm grid) are searched.
    Admissible = the footprint width along the finger axis fits the open gripper, the gripper parts clear every
    other body at the grasp pose, (elongated footprints) the finger axis is within max_skew of a principal axis and
    the footprint turned into alignment stays margin_xy clear of every other body.
    Cost = |yaw - preferred| [deg] + w_offset * offset [mm] + w_square * skew [deg]
           + w_clear * (comfort_xy - slack) [mm], slack = the extra horizontal margin at which the pose stays free.
    A circular footprint fits at every yaw if it fits at its narrowest. A grasp blocked only by a neighbour's top
    may go up to raise_max higher (+ w_raise per mm) instead of turning."""
    key = find_body(scene, target); B = scene.bodies[key]
    centre, axes, widths = footprint(B.corners)
    fa0 = scene.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    gap_open = prm.open_gap or (scene.pad_gap + 2 * max(0.0, Q_OPEN - scene.finger_q))
    height = float(B.hi[2] - B.lo[2]); top = float(B.hi[2])
    palm = min((p.z_lo for p in scene.gripper if not p.finger), default=0.06)
    fc = prm.floor_clear
    h_low, c_low = (tuple(getattr(prm, "floor_clear_low", ()) or ()) + (0.0, 0.0))[:2]
    if h_low > 0.0 and height < h_low and abs(widths[0] - widths[1]) >= 0.1 * max(widths):
        fc = float(c_low)                                              # PlanParams.floor_clear_low (box footprints only)
    z_floor = scene.support_z + fc - scene.tip_dz                      # lower bound: tips above the support
    z_palm = top + prm.palm_clear - palm                               # lower bound: palm above the object top
    z_mid = 0.5 * (B.lo[2] + B.hi[2]) - scene.pad_center_dz            # preferred: pads at the object's mid height
    lbd = low_box_depth(prm, height, widths)
    lbd_tip = None
    if lbd is not None:                                                # PlanParams.low_box_depth: tips at a set height over the
        lbd_tip = lbd[1] if depth_u is None else lbd[2] + 0.5 * (float(depth_u) + 1.0) * (lbd[3] - lbd[2])   # object's bottom
        lbd_tip = max(lbd_tip, LOW_BOX_FLOOR_GUARD)                    # (real tips: the finger mesh, true_tip_dz)
        z_floor = float(B.lo[2]) + lbd_tip - true_tip_dz(scene)
        z_mid = z_floor
    z = float(max(z_mid, z_floor, z_palm))
    z_pre = float(max(z, top + prm.margin_z - scene.tip_dz))
    round_fp = abs(widths[0] - widths[1]) < 0.1 * max(widths)
    xy_c = B.corners[:, :2] - centre
    w_yaw = [float(np.ptp(xy_c @ np.array([np.cos(yaw0 + np.radians(a)), np.sin(yaw0 + np.radians(a))]))) for a in range(-90, 90, 5)]
    circle = round_fp and max(w_yaw) <= 1.08 * min(w_yaw)             # a cylinder (can: 62.5-64.7 mm), not a square carton (diagonal 1.41 x)
    w_round = min(w_yaw) if circle else 0.0
    raises = [0.0] + [r for r in np.arange(0.002, prm.raise_max + 1e-9, 0.002) if top - (z + r + scene.tip_dz) >= prm.min_overlap]
    probe = Grasp(target=key, xy=centre, z=z, z_pre=z_pre, finger_axis=np.r_[fa0, 0.0], width=0.0, height=height, top=top, yaw_delta=0.0)
    pad_half = 0.012                                                    # keep the pads this far inside the object's ends
    reach = max(0.0, 0.5 * widths[0] - pad_half) if not round_fp else 0.0
    offsets = [0.0] + [s * d for d in np.arange(0.005, reach + 1e-9, 0.005) for s in (1, -1)]
    strip = float(getattr(prm, "fit_strip", 0.0) or 0.0) if not round_fp else 0.0
    if strip > 0.0:                                                     # the footprint sampled every 2 mm (strip fit check)
        ga, gb = np.meshgrid(np.linspace(-0.5, 0.5, max(2, int(widths[0] / 0.002) + 1)), np.linspace(-0.5, 0.5, max(2, int(widths[1] / 0.002) + 1)))
        fp_pts = centre + (ga.reshape(-1, 1) * widths[0]) * axes[0] + (gb.reshape(-1, 1) * widths[1]) * axes[1]
    rows = []
    off0 = None
    if getattr(prm, "yaw_neutral", None) is not None:              # current hand yaw relative to the neutral one (signed, full turn)
        Rq = quat_xyzw_to_mat(scene.site_quat); off0 = float(np.degrees(wrap(np.arctan2(Rq[1, 0], Rq[0, 0]) - prm.yaw_neutral)))
    for deg in range(-90, 90, 5):
        yaw = wrap(yaw0 + np.radians(deg)); u = np.array([np.cos(yaw), np.sin(yaw)])
        proj = xy_c @ u; width = float(proj.max() - proj.min())
        fits = (w_round if circle else width) + prm.width_margin <= gap_open
        fold = lambda x: min(x % np.pi, np.pi - x % np.pi)              # angle between two undirected axes, in [0, pi/2]
        skew = 0.0 if round_fp else np.degrees(min(fold(abs(np.arctan2(u[1], u[0]) - np.arctan2(a[1], a[0]))) for a in axes))
        aligned = round_fp or skew <= prm.max_skew + 1e-6
        for d in offsets:
            c = centre + axes[0] * d
            probe.xy = c
            if strip > 0.0:                                             # extent along u of the footprint inside the fingers' strip,
                q = fp_pts - c; a_ = q @ u; s_ = np.abs(q @ np.array([-u[1], u[0]])) <= strip   # both pads must meet it
                width = float(2.0 * max(a_[s_].max(), -a_[s_].min())) if s_.any() and min(a_[s_].max(), -a_[s_].min()) >= 0.25 * widths[1] else np.inf
                fits = width + prm.width_margin <= gap_open
            for zr in raises:                                           # lowest grasp height (up to raise_max over z) that clears
                probe.z = z + zr
                clear, who = required_z(scene, probe, c, u, prm)
                free = clear <= z + zr + 1e-6
                if free:
                    break
            zg = z + zr
            if free and not round_fp and skew > 1.0:
                free = not any(_turned_hits(B, centre, axes, widths, c, sgn * np.radians(skew), scene, key, prm.margin_xy,
                                            getattr(prm, "turn_clear_z", None)) for sgn in (1, -1))
            slack = 0.0
            if free and fits and aligned:
                for ex in np.linspace(prm.comfort_xy / 3, prm.comfort_xy, 3):
                    if required_z(scene, probe, c, u, replace(prm, margin_xy=prm.margin_xy + ex))[0] <= zg + 1e-6:
                        slack = ex
                    else:
                        break
            comfy = slack >= prm.comfort_xy - 1e-9
            cost = abs(deg - yaw_pref) + prm.w_offset * abs(d) * 1000 + prm.w_square * skew + prm.w_clear * 1000 * (prm.comfort_xy - slack)
            if zg > z:
                cost += prm.w_raise * 1000 * (zg - z)
            if off0 is not None:
                cost += prm.w_wrist * abs(off0 + deg)
            rows.append((not (fits and free and aligned), 0, round(cost, 3), deg, u, width, who, clear, c, comfy, slack, skew, zg))
    rows.sort(key=lambda r: (r[0], r[2], r[11], abs(r[3] - yaw_pref)))      # equal cost: the smaller skew, then the smaller turn
    bad, _, _, deg, axis, width, who, clear, centre, comfy, slack, skew, zg = rows[0]
    raised = zg - z
    if raised > 0:
        z = zg
        z_pre = float(max(z, top + prm.margin_z - scene.tip_dz))
    by_deg = {}
    for r in rows:                                                     # best row per yaw, for the record
        by_deg.setdefault(r[3], r)
    by_deg = {k: v for k, v in by_deg.items()}
    cand = [dict(deg=int(r[3]), ok=not r[0], slack_mm=round(1000 * r[10]), cost=float(r[2]), width_mm=round(1000 * r[5]), blocked_by=(r[6] if r[7] > r[12] + 1e-6 else ""),
                 **({"raise_mm": round(1000 * (r[12] - (z - raised)))} if r[12] > z - raised + 1e-9 else {}))
            for r in sorted(by_deg.values(), key=lambda r: (r[0], r[2], r[11], abs(r[3] - yaw_pref)))[:8]]
    overlap = top - (z + scene.tip_dz)
    # contact width: only the target geoms that reach into the pads' height band at the grasp height
    pads = [p for p in scene.gripper if p.finger and p.radius < 0.04] or [p for p in scene.gripper if p.finger]
    band = (z + min(p.z_lo for p in pads), z + max(p.z_hi for p in pads))
    sel = [B.corners[8 * i: 8 * i + 8] for i in range(len(B.geoms))
           if B.corners[8 * i: 8 * i + 8, 2].max() >= band[0] and B.corners[8 * i: 8 * i + 8, 2].min() <= band[1]]
    cw = width
    if sel:
        pr = (np.vstack(sel)[:, :2] - centre) @ axis; cw = float(min(width, pr.max() - pr.min()))
    g = Grasp(target=key, xy=centre, z=z, z_pre=z_pre, finger_axis=np.r_[axis, 0.0], width=width, contact_width=cw, height=height, top=top,
                 yaw_delta=float(np.radians(deg)),
                 bounds=dict(z_floor=float(z_floor), z_palm=float(z_palm), z_mid=float(z_mid), finger_overlap=float(overlap), gap_open=float(gap_open),
                             widths=widths.tolist(), yaw_admissible=int(sum(1 for r in rows if not r[0])), grasp_clear=not bad, comfortable=bool(comfy), clear_slack_mm=round(1000 * slack), skew_deg=round(float(skew), 1), yaw_candidates=cand,
                             offset_mm=float(1000 * np.linalg.norm(centre - footprint(B.corners)[0])),
                             **({"raise_mm": round(1000 * raised)} if raised > 0 else {}),
                             grasp_binding=(who if bad else ""), feasible=bool(not bad and overlap >= prm.min_overlap),
                             **({"low_box_depth_mm": round(1000 * lbd_tip, 2), "z_obj_lo": float(B.lo[2])} if lbd_tip is not None else {})))
    if any(getattr(prm, "grasp_perturb", ()) or ()):
        g = _perturbed(g, prm.grasp_perturb, scene, prm)
    return g


def _turned_hits(B, centre, axes, widths, pivot, ang, scene, key, margin, clear_z=None) -> bool:
    """Does the target footprint (rectangle centre/axes/widths) turned by ang about pivot overlap another body? clear_z (not
    None): bodies whose bottom is at least clear_z above the target's top are skipped (PlanParams.turn_clear_z)."""
    c2 = pivot + rot2(centre - pivot, ang); u2 = rot2(axes[0], ang)
    for k, O in scene.bodies.items():
        if k == key:
            continue
        if clear_z is not None and O.lo[2] >= B.hi[2] + clear_z:
            continue
        if rect_hits_box(c2, u2, widths[0] / 2 + margin, widths[1] / 2 + margin, O.lo, O.hi):
            return True
    return False


def orientation_target(R0: np.ndarray, yaw: float, level: bool) -> np.ndarray:
    R = R0
    if level:                                                          # approach axis (site z) straight down
        z = R0[:, 2]; tgt = np.array([0.0, 0.0, -1.0]); ax = np.cross(z, tgt); s = np.linalg.norm(ax)
        if s > 1e-9:
            R = rodrigues(ax / s * np.arctan2(s, float(z @ tgt))) @ R0
    return rodrigues([0.0, 0.0, yaw]) @ R


def capped_bulge(bulge: float, dist: float, rel_max: float) -> float:
    """The variation's approach bow limited to rel_max x the horizontal distance (rel_max <= 0: no limit)."""
    if rel_max <= 0:
        return bulge
    cap = rel_max * dist
    return float(min(max(bulge, -cap), cap))


def plan_grasp(scene: Scene, target: str, prm: PlanParams = PlanParams(), var: dict | None = None, grasp: Grasp | None = None) -> Plan:
    """Approach plan to the grasp pose (grasp_pose of `target`, or a precomputed `grasp`, e.g. a rim grasp)."""
    var = var or Variation().draw()
    prm = scaled(prm, var["speed"])
    g = grasp if grasp is not None else grasp_pose(scene, target, prm, yaw_pref=var["yaw"],
                                                   depth_u=depth_draw(var) if getattr(prm, "low_box_depth", ()) else None)
    plan = None
    b0 = capped_bulge(var["bulge_a"], float(np.linalg.norm(g.xy - scene.site_pos[:2])), prm.bulge_rel_max)
    for bulge in (b0, b0 / 2, b0 / 4, 0.0):
        plan = _plan_grasp(scene, g, prm, bulge, var["delay"])
        if "fallback" not in plan.checks:
            break
    plan.checks["variation"] = dict(var, bulge_a_used=plan.checks["bulge"])
    return plan


def _perturbed(g: Grasp, pert, scene: Scene, prm: PlanParams) -> Grasp:
    """PlanParams.grasp_perturb (test only): the grasp of an elongated footprint moved by (du along the finger axis, dw across
    it, dz) and turned by dyaw deg; width / contact_width (the close timing) stay nominal, as an unmodelled pose error would."""
    w = g.bounds.get("widths") or [0.0, 0.0]
    if abs(w[0] - w[1]) < 0.1 * max(w):
        return g                                                       # round footprints: not part of the box sweep
    du, dw, dz, dyaw = (float(x) for x in pert)
    u = np.asarray(g.finger_axis, float)[:2]; t = np.array([-u[1], u[0]])
    a = np.radians(dyaw); u2 = rot2(u, a)
    z = float(g.z + dz)
    return replace(g, xy=np.asarray(g.xy, float) + du * u + dw * t, z=z, z_pre=float(max(z, g.top + prm.margin_z - scene.tip_dz)),
                   finger_axis=np.r_[u2, 0.0], yaw_delta=float(g.yaw_delta + a),
                   bounds=dict(g.bounds, perturb=[du, dw, dz, dyaw], finger_overlap=float(g.top - (z + scene.tip_dz))))


def _plan_grasp(scene: Scene, g: Grasp, prm: PlanParams, bulge: float, delay: float) -> Plan:
    p0 = scene.site_pos.copy(); z0 = float(p0[2])
    D_h = float(np.linalg.norm(g.xy - p0[:2]))
    R0 = quat_xyzw_to_mat(scene.site_quat); R1 = orientation_target(R0, g.yaw_delta, prm.level)
    rot = log_rot(R1 @ R0.T); ang = float(np.linalg.norm(rot))
    vh, ah = axis_limits(prm, g.xy - p0[:2])
    law = Law(D_h, vh, ah, prm.timing)
    T_rot = int(np.ceil(1.875 * ang / prm.w_max)) if ang > 1e-4 else 0
    if T_rot > law.T:
        law = Law(D_h, D_h * 1.875 / T_rot, prm.a_max, "minjerk")
    T_h = max(law.T, 1)
    # horizontal path and its required-height series on the sub-step grid (fixed for every descent timing)
    n_hz = 3 * T_h + 60
    t = np.arange(0, n_hz * prm.substeps + 1) / prm.substeps
    u_h = law(t); xy = hpath(p0[:2], g.xy, u_h, bulge)
    fa0 = scene.finger_axis[:2]; axes = np.stack([rot2(fa0, g.yaw_delta * x) for x in u_h])
    req = np.empty(len(t)); who = []
    cache = {}
    for i in range(len(t)):
        key = (round(xy[i, 0], 5), round(xy[i, 1], 5), round(float(u_h[i]), 4))
        if key not in cache:
            cache[key] = required_z(scene, g, xy[i], axes[i], prm)
        req[i], w = cache[key]; who.append(w)
    unclear_mm = 0.0
    if prm.terminal_unclear:                                       # the grasp pose itself is below the profile (see PlanParams)
        end = u_h >= 1.0 - 1e-9
        unclear_mm = float(1000 * max(0.0, float(np.max(req[end], initial=-np.inf)) - g.z))
        req[end] = np.minimum(req[end], g.z)
    cr = float(getattr(prm, "corner_r", 0.0) or 0.0)
    if cr > 0:                                                     # the last corner_r (m) before the grasp xy may already descend
        near = np.linalg.norm(xy - g.xy, axis=1) < cr              # (a grasp pose below the profile leaves a sharp L that stops over it)
        unclear_mm = max(unclear_mm, float(1000 * max(0.0, float(np.max(req[near], initial=-np.inf)) - g.z)))
        req[near] = np.minimum(req[near], g.z)
    # rise first when the start is below the height profile (e.g. an object on top of a cabinet): a
    # min-jerk rise from t = 0 to the profile's top, overlapped with the horizontal move; the descent
    # then starts from the risen height (no effect when the start already clears the profile)
    pre = []
    z_top = float(np.max(req))
    if prm.mode != "blend2" and z_top > z0 + 1e-6:
        up = z_top - z0 + prm.rise_extra; law_u = vertical_law(up, prm, prm.v_blend * ramp_steps(law)); pre = [(0, law_u.T, up, law_u)]
    z0d = z0 + (pre[0][2] if pre else 0.0)
    # descent stages
    if prm.mode == "blend2" and g.z_pre < z0 - 1e-4 and g.z_pre > g.z + 1e-4:
        T1 = mj_duration(z0 - g.z_pre, prm.v_max, prm.a_max); T2 = mj_duration(g.z_pre - g.z, prm.v_app, prm.a_max)
        dz = [(T1, g.z_pre - z0), (T2, g.z - g.z_pre)]
    else:
        law_d = vertical_law(z0d - g.z, prm, prm.v_blend * ramp_steps(law))
        dz = [(law_d.T, g.z - z0d, law_d)]
    starts = [range(0, T_h + 1)] if len(dz) == 1 else [range(0, T_h + 1), range(0, T_h + dz[0][0] + 1)]
    if prm.mode == "L":
        starts = [[T_h]] if len(dz) == 1 else [[T_h], [T_h + dz[0][0]]]
    best = None
    tt = np.arange(0, n_hz + 1, dtype=float)

    def path_at(tk, st):
        return np.c_[hpath(p0[:2], g.xy, law(tk), bulge), descent(tk, pre + [(s0,) + tuple(d) for s0, d in zip(st, dz)], z0)]

    k_su = 0
    if getattr(prm, "start_unclear", False):                       # a start below the profile that the rise alone cannot clear at
        bad = descent(t, pre, z0) < req - 1e-6                     # once (the hand next to what the previous step just placed) is not held
        k_su = int(np.argmin(bad)) if bad[0] and not bad.all() else 0   # against every descent timing (it leaves only the sharp L)

    def feas(st):
        T = max([T_h] + [s0 + d[0] for s0, d in zip(st, dz)] + [q[0] + q[1] for q in pre])
        if T > n_hz:
            return None
        m_ = (t <= T) & (np.arange(len(t)) >= k_su)
        zt = descent(t[m_], pre + [(s0,) + tuple(d) for s0, d in zip(st, dz)], z0)
        margin = float(np.min(zt - req[m_])) if m_.any() else 0.0
        P = path_at(tt[:T + 1], st)
        vpk = peak_speed(P, prm) if T > 0 else 0.0
        return T, margin, vpk
    cands = [(s,) for s in starts[0]] if len(dz) == 1 else [(s1, s2) for s1 in starts[0] for s2 in starts[1] if s2 >= s1]
    tols = (0.0,) + ((float(prm.corner_tol),) if getattr(prm, "corner_tol", 0.0) > 0 else ())
    for tol in tols:                                               # corner_tol: only when nothing clears the full margin
        for st in cands:
            r = feas(st)
            if r is None:
                continue
            T, margin, vpk = r
            if margin < -1e-6 - tol or vpk > 1.05 * prm.v_max:
                continue
            key = (T, -min(margin, 0.02), -st[0])                 # shortest; then up to 2 cm extra margin; then the latest drop start
            if best is None or key < best[0]:
                best = (key, st, T, margin, vpk)
        if best is not None:
            break
    info = {"terminal_unclear_mm": unclear_mm} if unclear_mm > 0 else {}
    if best is not None and best[3] < -1e-6:
        info["corner_tol_mm"] = round(-1000 * best[3], 1)
    if best is None and getattr(prm, "fallback_no_worse", False):   # no timing clears: the shortest one no worse than the sharp L,
        late = u_h >= 0.5                                          # only when the sharp L clears the second half of the move (the
        def late_margin(st, T):                                    # violation is at the start, beside what was just released) and
            m_ = (t <= T) & late                                   # the timing clears it too (a grasp pose inside the profile keeps
            if not m_.any():                                       # the sharp L)
                return 0.0
            return float(np.min(descent(t[m_], pre + [(s0,) + tuple(d) for s0, d in zip(st, dz)], z0) - req[m_]))
        st0 = (T_h,) if len(dz) == 1 else (T_h, T_h + dz[0][0]); r0 = feas(st0)
        if r0 is not None and late_margin(st0, r0[0]) >= -1e-6:
            for st in cands:
                r = feas(st)
                if r is None or r[1] < r0[1] - 1e-6 or r[2] > 1.05 * prm.v_max or late_margin(st, r[0]) < -1e-6:
                    continue
                key = (r[0], -min(r[1], 0.02), -st[0])
                if best is None or key < best[0]:
                    best = (key, st) + r
            if best is not None:
                info["fallback"] = "no_worse"; info["no_worse_mm"] = round(-1000 * best[3], 1)
    if best is None:                                               # nothing feasible: sharp L, reported as such
        st = (T_h,) if len(dz) == 1 else (T_h, T_h + dz[0][0]); T, margin, vpk = feas(st); info["fallback"] = "sharp_L_infeasible"
    else:
        _, st, T, margin, vpk = best
        if delay > 0:                                              # variation: descend later (pointwise higher path, still checked)
            d_ = int(round(delay * T_h)); st2 = tuple(s0 + d_ for s0 in st); r = feas(st2)
            if r is not None and r[1] >= -1e-6 and r[2] <= 1.05 * prm.v_max:
                st, (T, margin, vpk) = st2, r
    stages = [(int(q[0]), int(q[1]), float(q[2])) for q in pre] + [(int(s0), int(d[0]), float(d[1])) for s0, d in zip(st, dz)]
    tk = np.arange(T + 1, dtype=float)
    P = path_at(tk, st)
    Rs = np.stack([rodrigues(rot * x) @ R0 for x in law(tk)])
    m_ = t <= T
    s_ = np.linalg.norm(xy[m_] - p0[:2], axis=1)
    prof = dict(t=t[m_], s=s_, xy=xy[m_], req=req[m_], binding=[w for w, k in zip(who, m_) if k],
                ground=np.array([ground_z(scene, xy[i], axes[i], prm) for i in np.where(m_)[0]]))
    info.update(min_margin=float(margin), v_peak=float(vpk), start_margin=float(z0 - req[0]), rot_deg=float(np.degrees(ang)), D_h=D_h,
                D_v=float(z0 - g.z), mode=prm.mode, bulge=float(bulge), timing=law.kind)
    return Plan(p=P, R=Rs, T_h=int(T_h), T=int(T), stages=stages, grasp=g, profile=prof, checks=info)


def plan_summary(plan: Plan) -> dict:
    g = plan.grasp
    return dict(T_h=plan.T_h, T=plan.T, stages=plan.stages, t_s=(plan.stages[0][0] if plan.stages else None),
                grasp=dict(target=g.target, xy=g.xy.tolist(), z=g.z, z_pre=g.z_pre, width=g.width, contact_width=g.contact_width, height=g.height, top=g.top,
                           yaw_delta_deg=float(np.degrees(g.yaw_delta)), axis=g.finger_axis.tolist(), **g.bounds), checks=plan.checks)
