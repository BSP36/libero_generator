"""Skill: rim grasp of a hollow object that is too wide for the open gripper (bowls, mugs, pots).

The fingers straddle the wall at a point of the rim with the finger axis radial (one finger inside,
one outside), pad centres `depth` below the rim and the palm `palm_clear` above it (the reference bowl
demonstrations grasp ~20 mm deep with the hand at the rim). The rim angle is searched on a 5 deg grid:
admissible = every gripper part clears every other body at the grasp pose (common.profile.required_z
with the target's fingers exempt near the grasp point); cost = gripper rotation [deg] + w_path x the
horizontal distance from the start [mm] + w_reach x the extra reach from the robot base beyond the
object centre [mm] + w_far x the horizontal distance from the base beyond reach_soft [mm] + w_clear_rim x
(comfort_xy - slack) [mm], slack as in common.approach.grasp_pose. Returns a common.approach.Grasp, so common.approach.plan_grasp can plan
the approach unchanged."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .approach import Grasp
from .geometry import footprint
from .params import PlanParams
from .profile import required_z
from .rotation import wrap
from .scene import Scene, find_body


def _circle(P):
    """Least-squares circle (centre, radius) through 2-D points (algebraic fit)."""
    A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:2]; return c, float(np.sqrt(max(x[2] + c @ c, 0.0)))


def rim_points(B, top: float, band: float = 0.012, outlier: float = 0.012):
    """(angles, radii, centre, handle angles) of the geoms that form the rim (box top within `band` of the body top).
    The centre is a circle fitted to the rim geoms; geoms outside the circle by more than `outlier` (a handle) are
    returned as handle angles."""
    cs, all_c = [], []
    for i in range(len(B.geoms)):
        cor = B.corners[8 * i: 8 * i + 8]; cc = 0.5 * (cor.min(0) + cor.max(0))[:2]
        all_c.append(cc)
        if cor[:, 2].max() >= top - band:
            cs.append(cc)
    cs = np.array(cs) if cs else np.zeros((0, 2))
    centre = footprint(B.corners)[0]
    if len(cs) >= 6:
        c, R = _circle(cs)
        keep = np.abs(np.linalg.norm(cs - c, axis=1) - R) < outlier
        if keep.sum() >= 6:
            c, R = _circle(cs[keep]); cs = cs[keep]
        centre = c
    rel = cs - centre
    ang, rad = np.arctan2(rel[:, 1], rel[:, 0]), np.linalg.norm(rel, axis=1)
    Rm = float(np.median(rad)) if len(rad) else 0.0
    far = [c for c in all_c if np.linalg.norm(c - centre) > Rm + outlier]
    handles = np.array([np.arctan2(*(c - centre)[::-1]) for c in far])
    return ang, rad, centre, handles


def wall_radius(B, centre, u, z_pad: float, top: float, band: float = 0.012, half_angle: float = 20.0):
    """Radius (from the footprint centre along u) of the wall's mid-surface at height z_pad, from the rim
    geoms around direction u: each geom box is a thin slab whose thinnest local axis is the wall normal;
    the slab's mid-plane crosses the ray centre + r u at height z_pad. None when no geom gives a crossing."""
    rs = []
    for i in range(len(B.geoms)):
        P = B.corners[8 * i: 8 * i + 8]
        if P[:, 2].max() < top - band:
            continue
        c = P.mean(0)
        if abs(wrap(np.arctan2(c[1] - centre[1], c[0] - centre[0]) - np.arctan2(u[1], u[0]))) > np.radians(half_angle):
            continue
        E = [P[4] - P[0], P[2] - P[0], P[1] - P[0]]                     # local box edges (geom_world_box corner order)
        n = E[int(np.argmin([np.linalg.norm(e) for e in E]))]; n = n / max(np.linalg.norm(n), 1e-9)
        un = float(u @ n[:2])
        if abs(un) < 0.3:
            continue
        r = float(((c[:2] - centre) @ n[:2] + (c[2] - z_pad) * n[2]) / un)
        rs.append(r)
    return float(np.median(rs)) if rs else None


def wall_normals(B, centre, top: float, band: float = 0.012):
    """Outward horizontal face-normal directions (deg) of the rim's wall segments (each geom box a thin slab)."""
    out = []
    for i in range(len(B.geoms)):
        P = B.corners[8 * i: 8 * i + 8]
        if P[:, 2].max() < top - band:
            continue
        E = [P[4] - P[0], P[2] - P[0], P[1] - P[0]]
        n = E[int(np.argmin([np.linalg.norm(e) for e in E]))][:2]
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n); c = P.mean(0)[:2] - centre
        if n @ c < 0:
            n = -n
        if abs(n @ (c / max(np.linalg.norm(c), 1e-9))) > 0.9:           # radial faces only (not the segment ends)
            out.append(float(np.degrees(np.arctan2(n[1], n[0]))))
    return out


def oblique_fingers_clear(scene: Scene, B, xy, u, th: float, z: float, clear: float = 0.004, exempt_deg: float = 20.0,
                          cloud=None) -> bool:
    """Do the open fingers of a rim grasp whose finger axis u is oblique to the wall keep `clear` from the target's
    own geoms (oriented boxes), except the wall segments within exempt_deg of the rim point (angle th) that the pads
    pinch? Checked at the pads' and the tips' heights with the site at (xy, z)."""
    from .scene import Q_OPEN
    fp = [q for q in scene.gripper if q.finger]
    if not fp:
        return True
    eu = max(q.eu for q in fp); ew = max(q.ew for q in fp)
    s_in = 0.5 * (scene.pad_gap + 2 * max(0.0, Q_OPEN - scene.finger_q))
    w = np.array([-u[1], u[0]])
    centre = footprint(B.corners)[0]
    pts = []
    if cloud is not None:                                              # the fingers' own geometry (scene.finger_cloud, fully open)
        C = np.asarray(cloud, float)
        pts = np.c_[np.asarray(xy)[None] + np.outer(C[:, 0], u) + np.outer(C[:, 1], w), z + C[:, 2]]
    else:
        for zz in (z + scene.pad_center_dz, z + scene.tip_dz + 0.002):
            for sgn in (1.0, -1.0):
                for sv in np.linspace(s_in, eu, 4):
                    for wv in (-ew, 0.0, ew):
                        pts.append(np.r_[np.asarray(xy) + sgn * sv * u + wv * w, zz])
    pts = np.array(pts)
    for i in range(len(B.geoms)):
        P = B.corners[8 * i: 8 * i + 8]; c = P.mean(0)
        if abs(wrap(np.arctan2(c[1] - centre[1], c[0] - centre[0]) - th)) < np.radians(exempt_deg):
            continue
        o = P[0]; E = [P[4] - P[0], P[2] - P[0], P[1] - P[0]]
        inside = np.ones(len(pts), bool)
        for e in E:
            L = float(np.linalg.norm(e))
            if L < 1e-9:
                continue
            t = (pts - o) @ (e / L)
            inside &= (t > -clear) & (t < L + clear)
        if inside.any():
            return False
    return True


def rim_grasp_pose(scene: Scene, target: str, prm: PlanParams, yaw_pref: float = 0.0, obstacles: Scene | None = None,
                   w_path: float = 0.05, depth: float = 0.018, palm_clear: float = 0.002, base_xy=None, w_reach: float = 0.5,
                   reach_soft: float = 0.75, w_far: float = 5.0, radius_bias: float = 0.0, handle_clear: float = 35.0,
                   snap_normals: bool = False, axis_pref=None, axis_tol: float = 90.0, top: float | None = None, exclude_degs=(),
                   handle_offsets=(0.0,), w_offset: float = 0.0, handle_w_rot: float = 1.0, finger_cloud=None,
                   raise_max: float = 0.0, w_raise: float = 0.0) -> Grasp | None:
    """Best rim grasp, or None when the body has no rim (fewer than 6 rim geoms around the centre).
    `obstacles` is the scene used for the clearance test (e.g. common.scene.split_large(scene)).
    `handle_offsets` (deg): for a body with a handle, the finger axis may also be turned this much from the radial
    direction at the rim point; each degree costs `w_offset`, and an oblique grasp is a candidate only when it turns
    the wrist at least 5 deg less than every admissible radial one.
    `handle_w_rot`: weight of the wrist turn (deg) in the cost of a body with a handle.
    `finger_cloud`: the fingers' mesh points for the oblique finger check instead of their box parts.
    `raise_max` (m, 0: off): a rim angle is also admissible with the grasp up to this much higher than the nominal
    height, each mm of raise costing `w_raise`."""
    key = find_body(scene, target); B = scene.bodies[key]
    obstacles = obstacles or scene
    top = float(B.hi[2]) if top is None else float(top)                       # (the wall top of a pan whose handle rises above it)
    ang, rad, centre, handles = rim_points(B, top)
    if len(ang) < 6 or np.ptp(np.unwrap(np.sort(ang))) < np.radians(270):
        return None
    fa0 = scene.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    palm = min((p.z_lo for p in scene.gripper if not p.finger), default=0.06)
    z_palm = top + palm_clear - palm                                           # palm just above the rim (reference demos: at the rim)
    z_pads = top - depth - scene.pad_center_dz                                 # pad centres `depth` below the rim
    fc = prm.floor_clear
    lrf = tuple(getattr(prm, "low_rim_floor", ()) or ())
    if len(lrf) >= 2 and float(lrf[0]) > 0.0 and float(B.hi[2] - B.lo[2]) < float(lrf[0]):
        fc = float(lrf[1])                                                     # PlanParams.low_rim_floor (low bodies: the plate)
    z_floor = scene.support_z + fc - scene.tip_dz
    z = float(max(z_palm, z_pads, z_floor))
    z_pre = float(max(z, top + prm.margin_z - scene.tip_dz))
    p0 = scene.site_pos[:2]
    rows = []
    off0 = None
    if getattr(prm, "yaw_neutral", None) is not None:
        from .rotation import quat_xyzw_to_mat
        Rq = quat_xyzw_to_mat(scene.site_quat); off0 = float(np.degrees(wrap(np.arctan2(Rq[1, 0], Rq[0, 0]) - prm.yaw_neutral)))
    degs = range(0, 360, 5)
    if snap_normals:                                                           # only along the wall segments' face normals: a pad
        degs = sorted({int(round(d)) % 360 for d in wall_normals(B, centre, top)}) or range(0, 360, 5)   # closing on a face at an angle
                                                                               # pushes the object sideways (no slab faces: the grid)
    offs = tuple(handle_offsets) if len(handles) else (0.0,)
    for deg, off in ((d, o) for d in degs for o in offs):
        if deg in exclude_degs:                                                # rim angles ruled out by the caller (e.g. the arm)
            continue
        th = np.radians(deg); u_r = np.array([np.cos(th), np.sin(th)])
        u = u_r if off == 0.0 else np.array([np.cos(th + np.radians(off)), np.sin(th + np.radians(off))])
        if axis_pref is not None and np.degrees(np.arccos(min(1.0, abs(float(np.dot(u, axis_pref)))))) > axis_tol + 1e-6:
            continue                                                       # finger axis off the preferred direction (drawer width)
        near = np.abs(wrap(ang - th)) < np.radians(25)
        if not near.any() or (len(handles) and np.min(np.abs(wrap(handles - th))) < np.radians(handle_clear)):
            continue
        r_w = wall_radius(B, centre, u_r, z + scene.pad_center_dz, top)
        r = (r_w if r_w is not None and abs(r_w - float(np.median(rad[near]))) < 0.01 else float(np.median(rad[near]))) + radius_bias
        xy = centre + r * u_r
        probe = Grasp(target=key, xy=xy, z=z, z_pre=z_pre, finger_axis=np.r_[u, 0.0], width=0.0, height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=0.0)
        clear, who = required_z(obstacles, probe, xy, u, prm)
        free = clear <= z + 1e-6
        z_c = z
        if not free and raise_max > 0.0 and clear <= z + raise_max + 1e-6:
            z_c = float(clear); free = True                                # a higher pinch at the full margins
        if free and off != 0.0 and not oblique_fingers_clear(scene, B, xy, u, th, z, cloud=finger_cloud):
            free, clear, who = False, z + 1.0, key + ":fingers"
        slack = 0.0
        if free:
            for ex in np.linspace(prm.comfort_xy / 3, prm.comfort_xy, 3):
                if required_z(obstacles, probe, xy, u, replace(prm, margin_xy=prm.margin_xy + ex))[0] <= z_c + 1e-6:
                    slack = ex
                else:
                    break
        d_yaw = float(np.degrees(wrap(th + np.radians(off) - yaw0)))           # finger axis is half-turn symmetric
        d_yaw = (d_yaw + 90.0) % 180.0 - 90.0
        rot = abs(d_yaw - yaw_pref)
        reach = float(np.linalg.norm(xy - base_xy) - np.linalg.norm(centre - base_xy)) if base_xy is not None else 0.0
        far = float(np.linalg.norm(xy - base_xy) - reach_soft) if base_xy is not None else 0.0
        cost = ((handle_w_rot if len(handles) else 1.0) * rot + w_path * 1000 * float(np.linalg.norm(xy - p0)) + w_reach * 1000 * max(0.0, reach) + w_far * 1000 * max(0.0, far)
                + prm.w_clear_rim * 1000 * (prm.comfort_xy - slack) + (prm.w_wrist * abs(off0 + d_yaw) if off0 is not None else 0.0))
        if off != 0.0:
            cost += w_offset * abs(off)
        if z_c != z:
            cost += w_raise * 1000 * (z_c - z)
        # contact width: extent along u of the rim geoms around this angle
        sel = [B.corners[8 * i: 8 * i + 8] for i in range(len(B.geoms)) if B.corners[8 * i: 8 * i + 8, 2].max() >= top - 0.012
               and abs(wrap(np.arctan2(*(0.5 * (B.corners[8 * i: 8 * i + 8].min(0) + B.corners[8 * i: 8 * i + 8].max(0))[:2] - centre)[::-1]) - th)) < np.radians(20)]
        cw = float(np.ptp((np.vstack(sel)[:, :2] - xy) @ u)) if sel else 0.01
        rows.append((not free, round(cost, 3), deg, xy, u, d_yaw, slack, who if not free else "", cw, r, off, z_c))
    if any(q[10] for q in rows):                                       # oblique only where it turns the wrist less than every
        rad_rot = [abs(q[5] - yaw_pref) for q in rows if not q[10] and not q[0]]    # admissible radial grasp (by >= 5 deg): the
        lim = min(rad_rot) - 5.0 if rad_rot else np.inf                    # radial grasp is kept when it needs no turn (L-05 / L-07)
        rows = [q for q in rows if not q[10] or (not q[0] and abs(q[5] - yaw_pref) <= lim)]
    if not rows:
        return None
    rows.sort(key=lambda r: (r[0], r[1]))
    bad, cost, deg, xy, u, d_yaw, slack, who, cw, r, off, z_g = rows[0]
    raised = {} if z_g == z else {"rim_raise_mm": round(1000 * (z_g - z), 1)}
    z, z_pre = (z, z_pre) if z_g == z else (z_g, float(max(z_g, top + prm.margin_z - scene.tip_dz)))
    cand = [dict(deg=int(q[2]), ok=not q[0], cost=float(q[1]), slack_mm=round(1000 * q[6]), blocked_by=q[7], **({"off": q[10]} if q[10] else {}))
            for q in rows[:8]]
    return Grasp(target=key, xy=xy, z=z, z_pre=z_pre, finger_axis=np.r_[u, 0.0], width=cw, contact_width=cw, height=float(B.hi[2] - B.lo[2]), top=top,
                 yaw_delta=float(np.radians(d_yaw)),
                 bounds=dict(kind="rim", rim_deg=int(deg), rim_radius=float(r), base_dist=(float(np.linalg.norm(xy - base_xy)) if base_xy is not None else None), z_palm=float(z_palm), z_pads=float(z_pads), z_floor=float(z_floor),
                             yaw_admissible=int(sum(1 for q in rows if not q[0])), grasp_clear=not bad, clear_slack_mm=round(1000 * slack),
                             grasp_binding=who, yaw_candidates=cand, feasible=bool(not bad), **({"axis_offset_deg": float(off)} if off else {}), **raised))
