"""Lay a tall held object down into a drawer (LIBERO-90 KITCHEN_SCENE5 "put the ketchup in the top drawer"): LIBERO's
In(obj, region) needs the object's body origin inside the region box, whose top is the drawer's wall height; an upright
bottle's origin stays above it. Plan: lift the upright object until its bottom
clears everything on the way, move over the drawer while pitching the hand about the finger axis by `lay_deg` (the
object's bottom swings toward the far end of the drawer), descend until its lowest point is `lay_drop` above the drawer
floor and release: the object falls over onto its side, toward the hand, lying inside the drawer. Applies only when the
object cannot stand in the region (upright origin above the region top), so every other In(obj, drawer) is unchanged."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.paths import blend, linear
from ...common.rotation import quat_xyzw_to_mat, rodrigues
from .place import Place


def _held_points(B, site, spacing: float = 0.01):
    """Points on the held object's geom boxes relative to the site (snapshot frame)."""
    out = []
    for i in range(len(B.geoms)):
        c, E, H = posed.obb(B.corners[8 * i: 8 * i + 8])
        n = [max(2, int(np.ceil(2 * h / spacing)) + 1) for h in H]
        g = np.stack(np.meshgrid(*[np.linspace(-h, h, k) for h, k in zip(H, n)], indexing="ij"), -1).reshape(-1, 3)
        out.append(c + g @ E - site)
    return np.vstack(out)


def needs_lay(ctx, snap, d, ub_z: float, floor: float, c) -> bool:
    """True when the held object standing on the floor would have its origin above the region's top (less lay_fit)."""
    B = snap.bodies[ctx.tkey]
    return float(floor + (d.xpos[ctx._tb][2] - B.lo[2])) > ub_z - c.lay_fit


def lay_expected(env, target: str, dest: str, c) -> bool:
    """At the start of the step: will the place be a lay (the object standing on the region's floor would have its origin above
    the region top less lay_fit)? From the simulator's current state (read only)."""
    from ...skills.scenes import drawer_frame
    fr = drawer_frame(env, dest)
    if fr is None:
        return False
    lb, ub = fr[0], fr[1]
    sc = S.snapshot(env.sim)
    key = S.find_body(sc, target); B = sc.bodies[key]
    import mujoco
    m, d = S._raw(env.sim)
    oz = float(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)][2])
    return float(lb[2] + (oz - B.lo[2])) > float(ub[2]) - c.lay_fit


def plan_lay(ctx, dest: str, snap, d, p, c) -> Place | None:
    """The lay-down place plan, or None when it does not apply / finds no admissible release pose."""
    from ...skills.scenes import drawer_frame, fine_planning_scene
    fr = drawer_frame(ctx.env, dest)
    if fr is None:
        return None
    lb, ub, geoms, out, wdir = fr
    if not needs_lay(ctx, snap, d, float(ub[2]), float(lb[2]), c):        # cheap test first (the site box's bottom ~ the floor)
        return None
    lb = lb.copy(); lb[2] -= 0.01                                        # LIBERO's In test puts the floor 1 cm lower
    boxes = fine_planning_scene(ctx, snap, keep={ctx.tkey})
    dk = [k for k, B in boxes.bodies.items() if set(B.geoms) & geoms]
    floor = max([float(boxes.bodies[k].hi[2]) for k in dk if boxes.bodies[k].hi[2] < 0.5 * (lb[2] + ub[2])] or [float(lb[2] + 0.01)])
    B = snap.bodies[ctx.tkey]; site = snap.site_pos
    p0, R0 = ctx.hand_ref                                                # the grasp pose (the planned path starts there)
    p0 = np.asarray(p0, float)
    Rs0 = quat_xyzw_to_mat(snap.site_quat)
    hp = _held_points(B, site, spacing=0.015)
    hand = S.refine_fingers(S.refine_hand(snap, ctx.env.sim), ctx.env.sim)
    parts = posed.part_points(hand, closed=False, spacing=0.012) + [("held", hp)]
    ob = posed.obstacles(boxes, skip=(ctx.tkey,))
    lo_xy = np.minimum(p0[:2], 0.5 * (lb + ub)[:2]) - 0.3; hi_xy = np.maximum(p0[:2], 0.5 * (lb + ub)[:2]) + 0.3
    near = [i for i in range(len(ob[0])) if np.all(ob[0][i][:2] + np.abs(ob[2][i]).max() >= lo_xy) and np.all(ob[0][i][:2] - np.abs(ob[2][i]).max() <= hi_xy)]
    ob = (ob[0][near], ob[1][near], ob[2][near], [ob[3][i] for i in near])   # only the boxes around the route
    fa = np.r_[snap.finger_axis[:2], 0.0]; fa /= np.linalg.norm(fa)
    perp = np.array([-fa[1], fa[0], 0.0])                                # tilt directions: +-perp (across the finger axis)
    cx = 0.5 * (lb + ub)
    base = d.xpos[ctx.body_id("robot0_base")][:2]
    L_lie = float(np.max(B.hi - B.lo))                                   # the object's longest extent: its length lying down
    o_rel = d.xpos[ctx._tb] - site                                       # origin relative to the site
    signs = sorted((1.0, -1.0), key=lambda s: -s * float(perp[:2] @ (cx[:2] - base)))   # bottom away from the robot first
    tried = []
    for sgn in signs:
        dv = sgn * perp                                                  # the bottom swings toward +dv
        for deg in c.lay_degs:
            Ra = None
            for rs in (1.0, -1.0):                                       # the pitch sense that moves the bottom toward +dv
                Rt = rodrigues(fa * np.radians(deg) * rs)
                if float((Rt @ np.array([0.0, 0.0, -1.0])) @ dv) > 0:
                    Ra = Rt; break
            Q = hp @ Ra.T                                                # held points at the release pitch
            xy4 = np.array([[x, y] for x in (lb[0], ub[0]) for y in (lb[1], ub[1])])
            lo_d, hi_d = float((xy4 @ dv[:2]).min()), float((xy4 @ dv[:2]).max())
            s_d = hi_d - c.lay_wall - float((Q @ dv).max())               # the object's far end lay_wall inside the region
            near_end = s_d + float((Q @ dv).max()) - L_lie               # where its other end lands when it has fallen over
            s_z = floor + c.lay_drop - float(Q[:, 2].min())
            s_w = float(cx[:2] @ fa[:2]) - 0.5 * float((Q @ fa).max() + (Q @ fa).min())   # centred across the region
            S_p = np.r_[dv[:2] * s_d + fa[:2] * s_w, s_z]
            ok_fit = near_end >= lo_d + c.lay_wall_near
            o_end = S_p + Ra @ o_rel                                     # origin at the release
            row = dict(sign=sgn, deg=deg, fit=bool(ok_fit), near_mm=round(1000 * (near_end - lo_d), 1))
            tried.append(row)
            if not ok_fit:
                continue
            Rend = Ra @ R0
            plan = _carry(p0, R0, S_p, Rend, Ra, hp, parts, Rs0, ob, ctx, c, row)
            if plan is None:
                continue
            P, info = plan
            lie_c = S_p + dv * (float((Q @ dv).max()) - 0.5 * L_lie)       # expected origin when lying (centre of the lying object)
            T = P.T
            checks = dict(lay=dict(info, sign=sgn, deg=deg, floor=round(floor, 4), drop=c.lay_drop, near_mm=row["near_mm"],
                                   origin_release=np.round(o_end, 4).tolist(), tried=tried),
                          held_bottom_dz=float(B.lo[2] - site[2]), min_margin=float(info["clearance"]))
            return Place(p=P.p, R=P.R, T=int(T), t_h=int(info["t_h"]), T_h=int(info["T_h"]), T_v=int(info["T_v"]), t_d=int(info["t_d"]),
                         T_d=int(info["T_d"]), z_cruise=float(info["z_cruise"]), z_end=float(s_z), goal_xy=S_p[:2].copy(),
                         obj_goal_xy=lie_c[:2].copy(), surface_z=float(floor), mode="drop",
                         profile=dict(u=np.zeros(0), xy=np.zeros((0, 2)), req=np.zeros(0), binding=[]), checks=checks)
    ctx.lay_info = dict(tried=tried, failed=True)
    return None


def _carry(p0, R0, S_p, Rend, Ra, hp, parts, Rs0, ob, ctx, c, row):
    """Lift -> move (pitching) -> descend as three blended moves; the lowest cruise height (lay_cruise_steps over the
    start) whose posed clearance (hand + held object) keeps lay_margin, the descent's last lay_drop exempt from it."""
    prm = ctx.prm
    best = None
    z_top = max(float(p0[2]), float(S_p[2]))
    for k in range(0, c.lay_lift_n):
        z_c = z_top + c.lay_lift_min + k * c.lay_lift_step
        A = np.r_[p0[:2], z_c]; Bp = np.r_[S_p[:2], z_c]
        lift = linear(p0, R0, A, R0, prm.v_max, prm.a_max)
        move = linear(A, R0, Bp, Rend, prm.v_max, prm.a_max, w=c.lay_w)
        down = linear(Bp, Rend, S_p, Rend, prm.v_max, prm.a_max)
        pieces = [lift, move, down]
        ov = [int(c.lay_blend * min(lift.T, move.T)), int(c.lay_blend * min(move.T, down.T))]
        P, starts = blend(pieces, ov)
        tail = max(1, int(np.ceil(c.lay_drop / max(prm.v_max, 1e-6))) + 2)   # the end of the descent may come within lay_drop of the floor
        head = int(np.argmax(P.p[:, 2] - p0[2] >= c.lay_margin + 0.005))    # and the start of the lift off the support
        clr, where = posed.path_clearance(P.p[head:-tail], P.R[head:-tail], Rs0, parts, ob, every=2)
        row.setdefault("cruise_tries", []).append((round(z_c, 3), round(1000 * clr, 1), (where[0] + head,) + tuple(where[1:]) if where else None))
        if clr >= c.lay_margin:
            clr_end, where_end = posed.path_clearance(P.p[-tail:], P.R[-tail:], Rs0, parts, ob, every=1)
            info = dict(z_cruise=z_c, clearance=clr, binding=where, end_clearance=round(1000 * clr_end, 1), end_binding=where_end,
                        t_h=starts[1], T_h=move.T, T_v=lift.T, t_d=starts[2], T_d=down.T)
            if clr_end < min(c.lay_drop * 0.5, c.lay_end_clear):
                continue
            best = (P, info); break
    return best
