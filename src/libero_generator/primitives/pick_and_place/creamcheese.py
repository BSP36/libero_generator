"""Box on a low plate (ctrl.cc_plate_box, off by default): grasp of a box lying on a low movable support with a sloped rim
when the ordinary search finds no grasp at the full margins.

The pads take the box's long vertical faces, centred on its centre of mass, low on the faces; the lift is straight up
(skills/lift_off.py). The fingers and the hand keep cc_clear in 3-D (common.posed) at the grasp pose, on the descent and
along the planned approach. Returns None when no candidate fits."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import scene as S


def _box_axes(B):
    """(centre, axes (3, 3) rows, half sizes (3,)) of the target's single collision box, None for other shapes."""
    from ...common.posed import obb
    if len(B.geoms) != 1:
        return None
    return obb(B.corners[:8])


def _com_xy(sim, key):
    import mujoco
    m, d = S._raw(sim)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)
    return None if b < 0 else np.array(d.xipos[b][:2], float)


class _HandGeoms:
    """Exact distance of the hand's collision geoms (not the fingers: their mesh cloud is checked with common.posed) to every
    other collision geom but the target's and the robot's, with the hand moved rigidly to a posed grip-site frame: a scratch
    MjData copy whose geom poses are overwritten (the episode's simulator is not touched), mujoco.mj_geomDistance per pair.
    The box parts of common.scene.refine_hand are 10-20 mm wider than the hand mesh: they put the hand into protruding
    fixture parts beside the support (e.g. drawer handles), where the real hand passes 4-5 mm clear."""

    def __init__(self, sim, skip_roots, dmax: float = 0.05):
        import mujoco
        self.mj = mujoco
        m, d = S._raw(sim); self.m = m; self.dmax = dmax
        self.d = mujoco.MjData(m); self.d.qpos[:] = d.qpos; self.d.qvel[:] = 0.0
        mujoco.mj_forward(m, self.d)                                  # scratch copy (fidelity-ok: never stepped, planning only)
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        self.sp = self.d.site_xpos[site].copy(); self.Rs = self.d.site_xmat[site].reshape(3, 3).copy()
        self.hand = []
        for g in range(m.ngeom):
            if not S.is_collision(m, g):
                continue
            bn = S._name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            if bn.startswith("gripper") and "finger" not in bn and "finger" not in (S._name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""):
                self.hand.append((g, self.d.geom_xpos[g].copy(), self.d.geom_xmat[g].reshape(3, 3).copy()))
        self.obs = []
        for g in range(m.ngeom):
            if not S.is_collision(m, g):
                continue
            b = int(m.geom_bodyid[g]); root = S._name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b])) or ""
            bn = S._name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bn.startswith(("robot", "gripper", "mount")) or root.startswith(("robot", "gripper", "mount")) or root in skip_roots \
                    or S.owner(bn) in skip_roots or root == "world" and int(m.geom_bodyid[g]) == 0:
                continue
            self.obs.append((g, self.d.geom_xpos[g].copy(), float(m.geom_rbound[g])))

    def dist(self, p, R):
        """(smallest distance m, obstacle body name) with the grip site at p, orientation R (world)."""
        mj, m, d = self.mj, self.m, self.d
        T = np.asarray(R, float) @ self.Rs.T; best = (self.dmax, "")
        for g, xp, xm in self.hand:
            d.geom_xpos[g] = np.asarray(p, float) + T @ (xp - self.sp); d.geom_xmat[g] = (T @ xm).reshape(-1)
        ft = np.zeros(6)
        for g, xp, xm in self.hand:
            c = d.geom_xpos[g]; rb = float(m.geom_rbound[g])
            for o, op, orb in self.obs:
                if orb > 0 and float(np.linalg.norm(op - c)) > rb + orb + self.dmax:
                    continue
                v = float(mj.mj_geomDistance(m, d, g, o, self.dmax, ft))
                if v == 0.0:
                    continue                                          # (common.scene.min_clearance: spurious exact zeros)
                if v < best[0]:
                    best = (v, S._name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o])) or str(o))
        return best


def plate_box_grasp(planner, ctx, key: str):
    """(grasp, plan_prm, planning scene, margin level, info) or None. Records ctx.cc_info."""
    from ...common import posed
    from ...common.approach import grasp_pose, plan_grasp
    from ...common.rotation import quat_xyzw_to_mat, wrap
    from ...common.variation import scaled
    from ...skills.scenes import fine_planning_scene
    from .stacked import _adopt_lift_off, _local_points, _posed, movable_support
    c = ctx.ctrl; sim = ctx.env.sim; sc = ctx.scene
    if getattr(ctx, "preshape", None) is not None:                     # a stacked pre-shape left ctx.scene narrowed (67 mm): the cc
        sc = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))   # grasp opens fully (the pre-shape is dropped)
        if getattr(ctx, "start_pos", None) is not None:
            sc.site_pos = np.asarray(ctx.start_pos, float).copy()
    info = dict(); ctx.cc_info = info
    sup = movable_support(ctx, key)
    if sup is None:
        info["reason"] = "no movable support"; return None
    B, O = sc.bodies[key], sc.bodies[sup]
    if float(O.hi[2] - O.lo[2]) > float(c.cc_support_h):
        info["reason"] = "support not low"; return None
    ob = _box_axes(B)
    if ob is None:
        info["reason"] = "not a single box"; return None
    _, E, H = ob
    horiz = [i for i in range(3) if abs(float(E[i][2])) <= np.sin(np.radians(float(c.cc_max_lean_deg)))]
    if len(horiz) < 2:
        info["reason"] = "box not resting square"; return None
    i_u = min(horiz, key=lambda i: H[i])                                 # across the short horizontal side
    u = np.asarray(E[i_u][:2], float); u = u / np.linalg.norm(u)
    width = float(2.0 * H[i_u])
    gxy = _com_xy(sim, key)
    if gxy is None:
        info["reason"] = "no body"; return None
    fa0 = sc.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    deg = float(np.degrees(wrap(np.arctan2(u[1], u[0]) - yaw0))); deg = (deg + 90.0) % 180.0 - 90.0
    yaw = wrap(yaw0 + np.radians(deg)); u = np.array([np.cos(yaw), np.sin(yaw)])
    boxes = S.tables_as_support(fine_planning_scene(ctx, sc, keep={key}))
    only = replace(boxes, bodies={key: boxes.bodies[key]})
    prm = scaled(ctx.prm, ctx.var["speed"])
    g0 = grasp_pose(only, key, prm, yaw_pref=deg)                       # heights of the ordinary low-box grasp (tips 3 mm over the bottom)
    gap = float(g0.bounds.get("gap_open", 0.0))
    info.update(support=sup, deg=round(deg, 2), width_mm=round(1000 * width, 1), gap_mm=round(1000 * gap, 1),
                com_off_mm=round(1000 * float(np.linalg.norm(gxy - 0.5 * (B.lo[:2] + B.hi[:2]))), 2))
    if width + float(prm.width_margin) > gap:
        info["reason"] = "too wide"; return None
    obs = posed.obstacles(boxes, skip={key, S.owner(key)})
    fing, hand = _local_points(sc, sim)
    tip = float(fing[:, 2].min()) if len(fing) else float(sc.tip_dz)
    inner = float(np.min(np.abs(fing[:, 0]))) if len(fing) else 0.0
    shift = max(0.0, inner - 0.5 * width)
    fing_c = np.c_[fing[:, 0] - np.sign(fing[:, 0]) * shift, fing[:, 1:]]
    pts = fing                                                          # the fingers' mesh cloud (posed); the hand: exact (_HandGeoms)
    hg = _HandGeoms(sim, {key, S.owner(key)})
    from ...common.approach import orientation_target
    R_g = orientation_target(quat_xyzw_to_mat(sc.site_quat), float(np.radians(deg)), True)
    def both(xy_, z_):
        d1, j1 = posed.clearance(_posed(pts, xy_, z_, u), obs)
        d2, b2 = hg.dist(np.r_[xy_[0], xy_[1], z_], R_g)
        return (d1, str(obs[3][j1])) if d1 <= d2 else (d2, b2)
    m3 = float(c.cc_clear); top = float(B.hi[2])
    z_pre = float(max(g0.z_pre, top + prm.margin_z - sc.tip_dz))
    best = None; tried = []
    for r in np.arange(0.0, float(c.cc_raise_max) + 1e-9, 0.002):
        z = float(g0.z + r)
        if top - (z + tip) < float(prm.min_overlap) - 1e-9:
            break
        d_open, n_o = both(gxy, z)
        d_closed, j_c = posed.clearance(_posed(fing_c, gxy, z, u), obs)
        d = min(d_open, d_closed); row = dict(raise_mm=round(1000 * r), clear_mm=round(1000 * d, 1),
                                              near=(n_o if d_open <= d_closed else str(obs[3][j_c])))
        tried.append(row)
        if d < m3:
            continue
        zz = z; ok = True; d_desc = d
        while zz < z_pre:                                               # vertical descent from the pre-grasp height
            zz = min(z_pre, zz + 0.004)
            dd = both(gxy, zz)[0]; d_desc = min(d_desc, dd)
            if dd < m3:
                ok = False; break
        row["descent_mm"] = round(1000 * d_desc, 1)
        if ok:
            best = (z, d, d_desc); break
    info["tried"] = tried
    if best is None:
        info["reason"] = "3-D clearance"; return None
    z, d, d_desc = best
    over = {k for k, Ob in boxes.bodies.items() if k != key and float(Ob.lo[2]) > top + 0.005}   # wholly above the box's top
    plan_sc = replace(boxes, bodies={k: Ob for k, Ob in boxes.bodies.items()
                                     if S.owner(k).split("~")[0] != sup and k != sup and k not in over})
    g = replace(g0, xy=np.asarray(gxy, float).copy(), z=z, z_pre=max(z_pre, z), finger_axis=np.r_[u, 0.0], width=width,
                contact_width=width, yaw_delta=float(np.radians(deg)),
                bounds=dict(g0.bounds, kind="box", feasible=True, grasp_clear=True, grasp_binding="", skew_deg=0.0, offset_mm=0.0,
                            finger_overlap=float(top - (z + tip)),
                            cc_plate_box=dict(deg=round(deg, 2), clear_mm=round(1000 * d, 1), descent_mm=round(1000 * d_desc, 1),
                                              raise_mm=round(1000 * (z - g0.z)), over=sorted(over)[:6])))
    plan_prm = ctx.prm
    plan = plan_grasp(plan_sc, key, plan_prm, ctx.var, grasp=g)
    dp, where = np.inf, None                                            # the approach: the hand exactly, every 2nd step
    for k_ in range(0, len(plan.p), 2):
        v_, b_ = hg.dist(plan.p[k_], plan.R[k_])
        if v_ < dp:
            dp, where = v_, (k_, b_)
    info["path_mm"] = round(1000 * float(dp), 1)
    if "fallback" in plan.checks or float(dp) < m3:
        info["reason"] = "approach path"; info["path_at"] = str(where); return None
    info["chosen"] = dict(deg=round(deg, 2), z=round(z, 4), clear_mm=round(1000 * d, 1), descent_mm=round(1000 * d_desc, 1),
                          path_mm=round(1000 * float(dp), 1), width_mm=round(1000 * width, 1))
    st = getattr(ctx, "stacked_info", None)                             # (cc_first over a stacked grasp: its close gate, pre-shape
    if isinstance(st, dict) and "chosen" in st:                         # and pitch hooks are dropped with it)
        st["overridden_by_cc"] = st.pop("chosen")
    for a in ("preshape", "stacked_face", "stacked_pitch_boxes", "stacked_plan"):
        if getattr(ctx, a, None) is not None:
            setattr(ctx, a, None)
    ctx.scene = sc
    _adopt_lift_off(ctx, key, sup)
    if not hasattr(ctx, "_ctrl0"):
        ctx._ctrl0 = ctx.ctrl
    ctx.ctrl = replace(ctx.ctrl, contact_after=float(c.cc_contact_after))   # (the loose-support ctrl set stacked_contact_after = 2:
    return g, plan_prm, plan_sc, 1.0, info                                   # pads on 2 steps after the arrival)
