"""lift_off: pick an object that rests on another movable object without moving that support. Inactive when the target
rests on a fixed support or flat on a movable box.

  support      `movable_support`: the movable object the target rests on or in. `held_clear_height`: how far the grasped
               object must rise until its lowest point is lift_off_margin above the support's top (the gate height H).
  grip gate    the carry does not start before both pads hold the object for lift_off_hold steps.
  lift         `gate_path`: the place path's first part is reshaped so that the hand rises straight up, without horizontal
               motion or rotation, until it has risen H.

`finger_support_clearance` is the smallest distance of the fingers' collision mesh to the support's geoms at the grasp
pose. Nothing here writes to the simulator.
"""
from __future__ import annotations

import numpy as np

from ..common import scene as S


def movable_support(ctx, key: str, objects=None):
    """Key of the movable body the target `key` rests on / in, or None. `objects`: the movable body keys (default: the env's
    objects_dict). The lowest-topped candidate under the target wins when several qualify (the direct support)."""
    from .scenes import inner_env
    if objects is None:
        e = inner_env(ctx.env, "objects_dict")
        objects = {S.find_body(ctx.scene, n) for n in getattr(e, "objects_dict", {})}
    return nested_support(ctx.scene, key, objects, float(getattr(ctx.ctrl, "lift_off_nested_min", 0.0)))


def support_of(scene, key: str, objects) -> str | None:
    """movable_support on a snapshot (pure geometry): bodies in `objects` whose top lies within [B.lo - 5 mm, B.lo + 30 mm]
    of the target's bottom B.lo, whose bottom is at least 5 mm lower than the target's and whose footprint overlaps the
    target's; the one with the highest top (the object directly underneath)."""
    B = scene.bodies[key]; best = None
    for k, O in scene.bodies.items():
        if k == key or k not in objects:
            continue
        dz = float(B.lo[2] - O.hi[2])
        if not (-0.030 <= dz <= 0.005 and O.lo[2] < B.lo[2] - 0.005):
            continue
        if np.all(B.lo[:2] < O.hi[:2]) and np.all(O.lo[:2] < B.hi[:2]):
            if best is None or O.hi[2] > scene.bodies[best].hi[2]:
                best = k
    return best


def nested_support(scene, key: str, objects, nested_min: float) -> str | None:
    """support_of, kept only when the target's bottom lies at least `nested_min` below the support's top (it stands IN the
    support's rim: a bowl in a ramekin, a ramekin in a bowl, a bowl on a plate). A target resting flat on a movable box (S-04's
    bowl on the cookie box, nested 0) is left to the unchanged chain."""
    k = support_of(scene, key, objects)
    if k is None or float(scene.bodies[k].hi[2] - scene.bodies[key].lo[2]) < float(nested_min):
        return None
    return k


def held_clear_height(held_lo_z: float, support_top_z: float, margin: float) -> float:
    """Rise (m) after which the held object's lowest point is `margin` above the support's top (>= 0)."""
    return max(0.0, float(support_top_z) + float(margin) - float(held_lo_z))


def _base_xy(P, rise, H, axis_xy):
    """Horizontal position of the straight lift at each rise: the start, or along the held object's own axis (axis_xy = the
    horizontal shift per metre of rise, a nested object lifted out along its lean, place_on.nested_lift) up to the rise H."""
    b = np.repeat(np.asarray(P, float)[:1, :2], len(P), 0)
    if axis_xy is not None:
        b = b + np.minimum(rise, H)[:, None] * np.asarray(axis_xy, float)[None, :2]
    return b


def violates(P, R, H: float, xy_tol: float, rot_tol_deg: float, axis_xy=None) -> dict:
    """How far the path (P (n, 3), R (n, 3, 3)) moves sideways (from the straight lift, _base_xy) / turns before it has risen
    H: dict(xy_mm, rot_deg, bad)."""
    from ..common.rotation import log_rot
    P = np.asarray(P, float); dz = P[:, 2] - P[0, 2]
    rise = np.maximum.accumulate(dz.clip(0.0))
    sel = np.nonzero(rise < H)[0]
    if len(sel) == 0:
        return dict(xy_mm=0.0, rot_deg=0.0, bad=False)
    xy = float(np.max(np.linalg.norm(P[sel, :2] - _base_xy(P, rise, H, axis_xy)[sel], axis=1)))
    rot = max(float(np.degrees(np.linalg.norm(log_rot(R[0].T @ R[j])))) for j in sel)
    return dict(xy_mm=round(1000 * xy, 2), rot_deg=round(rot, 2), bad=bool(xy > xy_tol or rot > rot_tol_deg))


def gate_path(P, R, H: float, blend: float, axis_xy=None):
    """(P', R', w): the path with its horizontal motion and rotation held at the start (or on the straight lift along
    axis_xy, _base_xy) until the rise reaches H, then blended in by w = minimum-jerk((rise - H) / blend). The heights are
    kept (the rise is the path's own, monotone so far)."""
    from ..common.rotation import log_rot, rodrigues
    from ..common.timing import mj
    P = np.asarray(P, float).copy(); R = np.asarray(R, float).copy()
    rise = np.maximum.accumulate((P[:, 2] - P[0, 2]).clip(0.0))
    w = mj(np.clip((rise - H) / max(blend, 1e-6), 0.0, 1.0))
    b = _base_xy(P, rise, H, axis_xy); R0 = R[0].copy()
    P[:, :2] = (1.0 - w)[:, None] * b + w[:, None] * P[:, :2]
    R = np.stack([R0 @ rodrigues(x * log_rot(R0.T @ Rk)) for x, Rk in zip(w, R)])
    return P, R, w


def finger_support_clearance(sim, scene, support_key: str, site_xy, z: float, finger_axis, closed_width: float | None = None,
                             cloud=None) -> float:
    """Smallest distance (m) of the fingers' collision mesh points to the support's collision geoms (oriented boxes) with the
    grip site at (site_xy, z) and the finger axis `finger_axis`: open (as they come down), and, with closed_width, closed onto
    an object of that width at the site (each finger moved in to the wall)."""
    from ..common import posed
    from dataclasses import replace
    cl = S.finger_cloud(scene, sim) if cloud is None else cloud
    if len(cl) == 0:
        return np.inf
    u = np.r_[np.asarray(finger_axis, float)[:2], 0.0]; u /= max(float(np.linalg.norm(u)), 1e-12); w = np.array([-u[1], u[0], 0.0])
    sup = posed.obstacles(replace(scene, bodies={k: B for k, B in scene.bodies.items() if S.owner(k) == S.owner(support_key)}))
    base = np.r_[np.asarray(site_xy, float)[:2], float(z)]

    def pts(su):
        return base[None, :] + su[:, None] * u[None, :] + cl[:, 1:2] * w[None, :] + cl[:, 2:3] * np.array([0.0, 0.0, 1.0])[None, :]
    d = posed.clearance(pts(cl[:, 0]), sup)[0]
    if closed_width is not None:                                     # fingers moved in until their inner faces meet the wall
        inner = np.min(np.abs(cl[:, 0]))                             # (the open inner face's distance from the site plane)
        shift = max(0.0, inner - 0.5 * float(closed_width))
        su = cl[:, 0] - np.sign(cl[:, 0]) * shift
        d = min(d, posed.clearance(pts(su), sup)[0])
    return float(d)


# ---------------------------------------------------------------------------------------------------------- chain hooks
def active(ctx) -> bool:
    """The chain picks an object off a movable support (set by PlaceGrasp.plan: ctx.lift_off_support), and the S-06 dedicated
    nested grasp (grasp_targets._nested_roll -> ctx.nested_geom, place_on.nested_lift along the lean) is not in charge: that
    grasp keeps its own lift."""
    return (bool(getattr(ctx, "lift_off_support", None)) and bool(getattr(ctx.ctrl, "lift_off", False))
            and getattr(ctx, "nested_geom", None) is None)


def detect(ctx, key: str) -> None:
    """At the grasp plan (PlaceGrasp.plan): ctx.lift_off_support (key or None) and ctx.lift_off_info (summary 'lift_off')."""
    ctx.lift_off_support = None; ctx.lift_off_info = None
    if not getattr(ctx.ctrl, "lift_off", False):
        return
    k = movable_support(ctx, key)
    if k is None:
        return
    B, O = ctx.scene.bodies[key], ctx.scene.bodies[k]
    ctx.lift_off_support = k
    ctx.lift_off_info = dict(support=k, nested_mm=round(1000 * float(O.hi[2] - B.lo[2]), 1),
                             clear_h_mm=round(1000 * held_clear_height(float(B.lo[2]), float(O.hi[2]), ctx.ctrl.lift_off_margin), 1))


def grasp_clearance(ctx, grasp) -> None:
    """Record the fingers' mesh clearance to the support at the chosen grasp (open and closed onto the wall)."""
    if not active(ctx) or grasp is None:
        return
    try:
        d = finger_support_clearance(ctx.env.sim, ctx.scene, ctx.lift_off_support, grasp.xy, grasp.z, grasp.finger_axis,
                                     closed_width=(grasp.contact_width or grasp.width or None))
        ctx.lift_off_info["finger_support_mm"] = round(1000 * d, 1)
    except Exception as e:  # noqa: BLE001  (a record only)
        ctx.lift_off_info["finger_support_mm"] = f"error:{type(e).__name__}"


def column_clear(ctx, grasp_p, grasp_R) -> tuple[bool, float]:
    """(clear, clearance m): the hand (mesh parts, closed fingers) rising straight up from the grasp pose by the clear height +
    lift_off_column keeps lift_off_column_margin from every body but the target and its support (nothing overhangs it)."""
    from ..common import posed
    from ..common.rotation import quat_xyzw_to_mat
    c = ctx.ctrl
    sc = S.snapshot(ctx.env.sim)
    hand = S.refine_fingers(S.refine_hand(sc, ctx.env.sim), ctx.env.sim)
    parts = posed.part_points(hand, closed=True)
    skip = {ctx.tkey, ctx.lift_off_support, S.owner(ctx.tkey), S.owner(ctx.lift_off_support)}
    obs = posed.obstacles(S.tables_as_support(S.split_large(sc, max_extent=0.0)), skip=skip)
    h = float(ctx.lift_off_info.get("clear_h_mm", 0.0)) / 1000.0 + float(c.lift_off_column)
    n = max(2, int(np.ceil(h / 0.004)) + 1)
    P = np.asarray(grasp_p, float)[None, :] + np.outer(np.linspace(0.0, h, n), [0.0, 0.0, 1.0])
    Rs = np.repeat(np.asarray(grasp_R, float)[None], n, 0)
    d, _ = posed.path_clearance(P, Rs, quat_xyzw_to_mat(sc.site_quat), parts, obs)
    return bool(d >= c.lift_off_column_margin), float(d)


def skip_slide_out(ctx, plan) -> bool:
    """An under grasp (rim_under / box_under) of an object on a movable support: the slide out moves the held object sideways
    while it still sits in / on the support (the white bowl drags the ramekin). When the hand's column above the
    grasp is clear, the slide out is skipped and the place path's straight lift (apply) takes the object off instead."""
    if not active(ctx) or ctx.grasp_kind not in ("rim_under", "box_under"):
        return False
    ok, d = column_clear(ctx, plan.p[-1], plan.R[-1])
    ctx.lift_off_info.update(slide_out_skipped=ok, column_mm=round(1000 * d, 1))
    return ok


def apply(ctx, pl) -> None:
    """PlaceSkill.start: the place path (pl.p / pl.R, from the grasp) gated to the straight lift when it breaks it (violates);
    records ctx.lift_off_info['lift'] and pl.checks['lift_off']."""
    if not active(ctx):
        return
    c = ctx.ctrl
    sc = S.snapshot(ctx.env.sim)
    B, O = sc.bodies[ctx.tkey], sc.bodies[ctx.lift_off_support]
    H = held_clear_height(float(B.lo[2]), float(O.hi[2]), c.lift_off_margin)
    ng = getattr(ctx, "nested_geom", None)
    axis = (np.tan(float(ng["lean"])) * np.asarray(ng["tip"], float)[:2]) if ng is not None else None
    v = violates(pl.p, pl.R, H, c.lift_off_xy_tol, c.lift_off_rot_tol, axis_xy=axis)
    rec = dict(H_mm=round(1000 * H, 1), before=v, axis=axis is not None, rise_mm=round(1000 * float(np.max(pl.p[:, 2] - pl.p[0, 2])), 1))
    if v["bad"] and H > 0.0 and rec["rise_mm"] < 1000 * (H + c.lift_off_blend):
        rec.update(gated=False, why="the path rises less than the clear height + blend")
    elif v["bad"] and H > 0.0:
        P2, R2, _ = gate_path(pl.p, pl.R, H, c.lift_off_blend, axis_xy=axis)
        pl.p, pl.R = P2, R2
        rec.update(gated=True, after=violates(pl.p, pl.R, H, c.lift_off_xy_tol, c.lift_off_rot_tol, axis_xy=axis))
    else:
        rec.update(gated=False)
    pl.checks["lift_off"] = rec
    ctx.lift_off_info["lift"] = rec


# ---------------------------------------------------------------------------------------------------------- settle wait
def body_speed(sim, key: str) -> tuple[float, float]:
    """(linear m/s, angular rad/s) of the free joint of body `key`'s root (0, 0 when it has none). Read-only."""
    import mujoco
    m, d = S._raw(sim)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)
    while b > 0:
        if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(m.jnt_dofadr[m.body_jntadr[b]])
            return float(np.linalg.norm(d.qvel[a:a + 3])), float(np.linalg.norm(d.qvel[a + 3:a + 6]))
        b = int(m.body_parentid[b])
    return 0.0, 0.0


def needs_settle(ctx, target: str) -> bool:
    """At the chain's start: the target rests on a movable object and still moves (faster than lift_off_settle_v / _w):
    a ramekin standing on a white bowl's rim tips over by itself during the first steps, and a grasp planned at step 0 meets
    it leaning. Records ctx.lift_off_settle."""
    c = ctx.ctrl
    if not getattr(c, "lift_off", False) or int(getattr(c, "lift_off_wait", 0) or 0) <= 0:
        return False
    sc = S.snapshot(ctx.env.sim)
    key = S.find_body(sc, target)
    from .scenes import inner_env
    e = inner_env(ctx.env, "objects_dict")
    objects = {S.find_body(sc, n) for n in getattr(e, "objects_dict", {})}
    if nested_support(sc, key, objects, float(getattr(c, "lift_off_nested_min", 0.0))) is None:
        return False
    v, w = body_speed(ctx.env.sim, key)
    if v <= c.lift_off_settle_v and w <= c.lift_off_settle_w:
        return False
    ctx.lift_off_settle = dict(start_v_mm_s=round(1000 * v, 2), start_w_deg_s=round(float(np.degrees(w)), 2), key=key)
    return True


def settled_target(ctx, n_still: int = 3) -> bool:
    """The target has moved slower than lift_off_settle_v / _w for n_still steps in a row (counted on ctx.lift_off_settle)."""
    c = ctx.ctrl; st = ctx.lift_off_settle
    if int(getattr(c, "sf_settle_win", 0) or 0) > 0:                    # sf_settle_win: rest judged on the pose
        from .stillfix import settled_disp
        return settled_disp(ctx)
    v, w = body_speed(ctx.env.sim, st["key"])
    st["still"] = st.get("still", 0) + 1 if (v <= c.lift_off_settle_v and w <= c.lift_off_settle_w) else 0
    return st["still"] >= n_still
