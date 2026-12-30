"""Handle grasp of insert: a vertical hand pinches a mug's handle loop across
its thin axis, so that the hand stays outside the object's footprint and the object can go under a low
ceiling while the hand stays outside the enclosure (the reference L-10 demonstrations hold the mug by its handle).

The handle is found from the object's geoms with common.grasp_rim.rim_points (geoms outside the rim circle).
The pads are centred `handle_inset` inside the handle's outer edge and `handle_depth` below its top; the
finger axis is tangential (the handle loop lies in a radial-vertical plane). Admissible = the hand clears
every other body (common.profile.required_z) and the fingers keep `wall_margin` from the object's wall."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common.approach import Grasp
from ...common.grasp_rim import rim_points
from ...common.profile import required_z
from ...common.rotation import quat_xyzw_to_mat, wrap
from ...common.scene import Scene, find_body


def rim_top(B, tol: float = 0.003) -> float | None:
    """The height most of the body's geoms reach (within tol): the top of a vessel's wall."""
    tops = np.array([float(B.corners[8 * i: 8 * i + 8, 2].max()) for i in range(len(B.geoms))])
    if len(tops) < 6:
        return None
    n = [(int(np.sum(np.abs(tops - t) <= tol)), float(t)) for t in tops]
    return max(n)[1]


def handle_geometry(B, top: float):
    """(body centre xy, unit radial direction of the handle, handle geom indices, outer radius, top z, thickness,
    wall radius toward the handle, tangential offset of the handle's centre line) or None when the body has no handle.
    A handle that rises above the rim (LIBERO-90's frying pan: handle end 16 mm over the wall top) hides the rim from
    the fit at the body top: when that finds no handle, the rim is fitted at the wall top (rim_top) instead (a mug's
    handle stays below its rim, so the first fit is unchanged for it)."""
    hg = _handle_geometry(B, top)
    if hg is None:
        rt = rim_top(B)
        if rt is not None and rt < top - 0.006:
            hg = _handle_geometry(B, rt)
    return hg


def raised_handle(B):
    """handle_geometry found only by the wall-top fit: a handle that rises above the rim (LIBERO-90's frying pan), else None
    (no handle, or a handle below the rim such as a mug's)."""
    top = float(B.hi[2])
    if _handle_geometry(B, top) is not None:
        return None
    rt = rim_top(B)
    if rt is None or rt >= top - 0.006:
        return None
    return _handle_geometry(B, rt)


def _handle_geometry(B, top: float):
    ang, rad, centre, handles = rim_points(B, top)
    if len(handles) == 0 or len(rad) < 6:
        return None
    h = float(np.arctan2(np.mean(np.sin(handles)), np.mean(np.cos(handles))))
    u = np.array([np.cos(h), np.sin(h)]); t = np.array([-u[1], u[0]])
    Rm = float(np.median(rad))
    idx, wall = [], []
    for i in range(len(B.geoms)):
        cor = B.corners[8 * i: 8 * i + 8]; cc = 0.5 * (cor.min(0) + cor.max(0))
        rel = cor[:, :2] - centre
        if np.linalg.norm(cc[:2] - centre) > Rm + 0.012 and abs(wrap(np.arctan2(cc[1] - centre[1], cc[0] - centre[0]) - h)) < np.radians(45):
            idx.append(i)
        elif abs(wrap(np.arctan2(cc[1] - centre[1], cc[0] - centre[0]) - h)) < np.radians(30):
            wall.append(float(np.max(rel @ u)))
    if not idx:
        return None
    H = np.vstack([B.corners[8 * i: 8 * i + 8] for i in idx])
    r_out = float(np.max((H[:, :2] - centre) @ u))
    tt = (H[:, :2] - centre) @ t
    thick = float(np.ptp(tt))
    t_mid = 0.5 * float(tt.min() + tt.max())                             # the handle's own centre line (tangentially)
    return centre, u, idx, r_out, float(H[:, 2].max()), thick, (max(wall) if wall else Rm), t_mid


def handle_grasp(scene: Scene, target: str, prm, c, obstacles: Scene | None = None) -> Grasp | None:
    """Grasp of the handle of `target` (a common.approach.Grasp, so common.approach.plan_grasp plans the approach)."""
    key = find_body(scene, target); B = scene.bodies[key]
    obstacles = obstacles or scene
    top = float(B.hi[2])
    hg = handle_geometry(B, top)
    if hg is None:
        return None
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    t = np.array([-u[1], u[0]])
    fingers = [p for p in scene.gripper if p.finger]
    ew = max(p.ew for p in fingers)
    r_g = r_out - c.handle_inset
    wall_ok = r_g - ew >= r_wall + c.wall_margin
    palm = min((p.z_lo for p in scene.gripper if not p.finger), default=0.06)
    z_palm = top + c.palm_clear - palm
    z_pads = h_top - c.handle_depth - scene.pad_center_dz
    z = float(max(z_palm, z_pads))
    z_pre = float(max(z, top + prm.margin_z - scene.tip_dz))
    xy = centre + r_g * u + t_mid * t                                    # pads centred on the handle (off-centre, closing kicks the hand)
    if getattr(c, "local_top", False):                                   # a sloped handle (the pan's rises 3 cm along its length): the
        h_top = local_top(B, idx, xy, u)                                 # pads below its top where they grip, not its highest point
        z_pads = h_top - c.handle_depth - scene.pad_center_dz
        z = float(max(z_palm, z_pads)); z_pre = float(max(z, top + prm.margin_z - scene.tip_dz))
    skew = float(getattr(c, "skew", 0.0))
    if skew:                                                             # finger axis turned off the handle's normal (a raised handle
        t = np.array([np.cos(skew) * t[0] - np.sin(skew) * t[1], np.sin(skew) * t[0] + np.cos(skew) * t[1]])   # beside an obstacle)
        thick = thick / np.cos(skew)                                     # the pads meet the bar's edges this far apart
    fa0 = scene.finger_axis[:2]
    d_yaw = float(wrap(np.arctan2(t[1], t[0]) - np.arctan2(fa0[1], fa0[0])))
    d_yaw = (d_yaw + np.pi / 2) % np.pi - np.pi / 2                       # the finger axis is half-turn symmetric
    if getattr(prm, "yaw_neutral", None) is not None:                     # of the two equivalent turns, the one nearer the wrist's neutral
        Rq = quat_xyzw_to_mat(scene.site_quat); off0 = float(wrap(np.arctan2(Rq[1, 0], Rq[0, 0]) - prm.yaw_neutral))
        alt = d_yaw - np.sign(d_yaw) * np.pi
        if abs(off0 + alt) + 0.5 * abs(alt) < abs(off0 + d_yaw) + 0.5 * abs(d_yaw):
            d_yaw = alt
    probe = Grasp(target=key, xy=xy, z=z, z_pre=z_pre, finger_axis=np.r_[t, 0.0], width=thick, height=float(B.hi[2] - B.lo[2]), top=top,
                  yaw_delta=d_yaw, contact_width=thick)
    req, who = required_z(obstacles, probe, xy, t, replace(prm, palm_clear=c.palm_clear))
    free = req <= z + 1e-6
    probe.bounds = dict(kind="handle", handle_dir=u.tolist(), handle_outer=r_out, handle_top=h_top, handle_thickness=thick, wall_radius=r_wall,
                        grip_radius=r_g, handle_t_mid=t_mid, finger_ew=ew, wall_ok=bool(wall_ok), z_palm=z_palm, z_pads=z_pads, grasp_clear=bool(free),
                        grasp_binding=(who if not free else ""), feasible=bool(free and wall_ok), body_centre=centre.tolist())
    return probe


def local_top(B, idx, xy, u, half: float = 0.008, n: int = 9) -> float:
    """Top of the handle geoms `idx` of body B within +-half along the handle direction u of the point xy (oriented boxes sampled
    on an n^3 grid)."""
    from ...common.posed import obb
    best = -np.inf
    g = np.linspace(-1.0, 1.0, n)
    a, b, z = (x.reshape(-1, 1) for x in np.meshgrid(g, g, g, indexing="ij"))
    for i in idx:
        c, E, H = obb(B.corners[8 * i: 8 * i + 8])
        P = c + (a * H[0]) * E[0] + (b * H[1]) * E[1] + (z * H[2]) * E[2]
        near = np.abs((P[:, :2] - xy) @ u) <= half
        if near.any():
            best = max(best, float(P[near, 2].max()))
    return best if np.isfinite(best) else float(max(B.corners[8 * i: 8 * i + 8, 2].max() for i in idx))


def raised_handle_grasp(scene: Scene, target: str, prm, insets, depth: float, palm_clear: float, wall_margin: float, levels=(1.0, 0.6, 0.3),
                        movable=(), skews=(), skew_extra: float = 0.0):
    """(grasp, margin level) of a raised handle (raised_handle: the frying pan): the first of `insets` (pad centre this far inside
    the handle's outer end) whose handle_grasp is feasible, margins shrunk only when no inset fits at full margins; (None, None)
    when none fits (LIBERO-90 KITCHEN_SCENE9: the pan's handle end lies over the stove's edge, 6-8 cm further in it is free). An inset whose
    full-margin check is bound by a movable object (root names starting with one of `movable`) is never tried with smaller
    margins (KITCHEN_SCENE3: the hand, 20 cm along the finger axis, reaches the moka pot beside the handle)."""
    from types import SimpleNamespace
    for sk in skews:                                                     # full margins with the finger axis skewed (deg; 0 first: the
        p_sk = prm if not sk else replace(prm, margin_xy=prm.margin_xy + skew_extra)   # plain grasp), before any margin is shrunk; a
        for inset in insets:                                             # skewed grip keeps skew_extra more (closing turns the pan a little)
            g = handle_grasp(scene, target, p_sk, SimpleNamespace(handle_inset=inset, handle_depth=depth, palm_clear=palm_clear, wall_margin=wall_margin,
                                                                  local_top=True, skew=np.radians(sk)))
            if g is not None and g.bounds["feasible"]:
                g.bounds.update(inset=inset, skew_deg=sk)
                return g, 1.0
    blocked = set()
    for level in levels:
        base = replace(prm, margin_xy=prm.margin_xy * level, margin_z=prm.margin_z * level)
        for inset in insets:
            if inset in blocked:
                continue
            g = handle_grasp(scene, target, base, SimpleNamespace(handle_inset=inset, handle_depth=depth, palm_clear=palm_clear, wall_margin=wall_margin,
                                                                   local_top=True))
            if g is None:
                return None, None
            if g.bounds["feasible"]:
                g.bounds["inset"] = inset
                return g, level
            who = str(g.bounds.get("grasp_binding") or "")
            if level == levels[0] and movable and who.startswith(tuple(movable)):
                blocked.add(inset)
    return None, None
