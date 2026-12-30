"""Frying pan grasped at the root of its handle (ctrl.pan_root, a task option: runtime/suite_options.TASK_OPTIONS).

The pads are centred on the handle's root (`root_grasp`) at r = wall + finger half width + pan_root_wall_margin, then
further out in pan_root_step steps up to pan_root_span; the vertical hand first, then the hand's top leaned toward the
pan's centre (pan_root_leans). The wall radius ignores the blocks under the handle's root (`true_wall`) and the hand is
modelled in bands along the finger axis (common.scene.refine_hand_cells). Margins: pan_root_margins, tried in order.
Returns None when nothing fits."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ...common import scene as S
from ...common.approach import plan_grasp
from ...common.profile import required_z
from ...common.variation import scaled


def true_wall(B, hg, tol: float = 0.004) -> float:
    """Radial extent (m, from the pan's centre along the handle direction) of the pan's wall toward the handle: the non-handle geoms
    within 35 deg of the handle direction, except those within the handle's width (+ tol) tangentially (the blocks under the
    handle's root, which the open fingers straddle)."""
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    t = np.array([-u[1], u[0]]); h = float(np.arctan2(u[1], u[0])); w = []
    for i in range(len(B.geoms)):
        if i in idx:
            continue
        cor = B.corners[8 * i: 8 * i + 8]; rel = cor[:, :2] - centre
        cc = 0.5 * (cor.min(0) + cor.max(0)) - np.r_[centre, 0.0]
        ang = (float(np.arctan2(cc[1], cc[0])) - h + np.pi) % (2 * np.pi) - np.pi
        if abs(ang) > np.radians(35.0):
            continue
        tt = rel @ t - t_mid
        if max(abs(float(tt.min())), abs(float(tt.max()))) <= 0.5 * thick + tol:
            continue
        w.append(float(np.max(rel @ u)))
    return max(w) if w else float(r_wall)


def _pinched(B, hg, r_g: float, band: float, tol: float = 0.004):
    """(t_min, t_max) tangential extent of the pan's geoms the pads meet at radius r_g (radial band +-band): the handle and the
    blocks under its root."""
    centre, u, idx, *_ , t_mid = hg
    t = np.array([-u[1], u[0]]); lo, hi = np.inf, -np.inf
    for i in range(len(B.geoms)):
        cor = B.corners[8 * i: 8 * i + 8]; rel = cor[:, :2] - centre; ru = rel @ u; tt = rel @ t
        if ru.max() < r_g - band or ru.min() > r_g + band:
            continue
        if i not in idx and max(abs(float(tt.min() - t_mid)), abs(float(tt.max() - t_mid))) > 0.5 * hg[5] + tol:
            continue                                                     # a wall slab, not under the handle
        lo, hi = min(lo, float(tt.min())), max(hi, float(tt.max()))
    return lo, hi


def leaned_parts(parts, axis_sign: float, deg: float):
    """Gripper parts turned by `deg` about the finger axis, each part's box (u band x w band x z band) re-boxed: + axis_sign moves
    the hand's top toward +w (w = finger axis turned +90 deg about z)."""
    a = np.radians(deg); ca, sa = np.cos(a), np.sin(a); out = []
    for q in parts:
        ws = np.array([q.dw - q.ew, q.dw + q.ew]); zs = np.array([q.z_lo, q.z_hi])
        W = np.array([w * ca + axis_sign * z * sa for w in ws for z in zs]); Z = np.array([z * ca - axis_sign * w * sa for w in ws for z in zs])
        out.append(replace(q, name=f"{q.name}:lean{deg:g}", z_lo=float(Z.min()), z_hi=float(Z.max()), dw=float(0.5 * (W.min() + W.max())),
                           ew=float(0.5 * (W.max() - W.min())), radius=q.radius + float(abs(W).max())))
    return out


def root_scene(boxes, key: str, B, hg, keep_r: float):
    """Planning copy of `boxes` for a grip at the handle's root: the handle's geoms are cut into slices (common.scene.slice_tilted:
    the handle rises 3 cm along its length) and the slices beyond `keep_r` from the pan's centre leave the target and become
    obstacles of their own (keys '<key>~h<j>'), so that the target's top under the hand is the root's, not the handle's raised end
    13 cm away (the palm's clearance over the target, common.profile.required_z), while the approach still keeps its margins to the
    handle's end."""
    centre, u, idx = hg[0], hg[1], hg[2]
    keep, far = [], {}
    for i in range(len(B.geoms)):
        cor = B.corners[8 * i: 8 * i + 8]
        if i not in idx:
            keep.append(cor); continue
        one = S.Scene(bodies={"h": S.Body("h", cor.min(0), cor.max(0), cor, [B.geoms[i]], exact=True)}, support_z=boxes.support_z,
                      gripper=[], site_pos=boxes.site_pos, site_quat=boxes.site_quat, finger_axis=boxes.finger_axis, pad_gap=boxes.pad_gap,
                      pad_center_dz=boxes.pad_center_dz, tip_dz=boxes.tip_dz)
        for k, P in S.slice_tilted(one, tol=0.002).bodies.items():
            r = float((0.5 * (P.lo[:2] + P.hi[:2]) - centre) @ u)
            if r <= keep_r:
                keep.append(P.corners)
            else:
                nk = f"{key}~h{i}_{len(far)}"; far[nk] = replace(P, name=nk)
    C = np.vstack(keep)
    T = replace(boxes.bodies[key], corners=C, lo=C.min(0), hi=C.max(0), geoms=list(B.geoms))
    return replace(boxes, bodies={**boxes.bodies, key: T, **far})


def final_axis(scene, g) -> np.ndarray:
    """The finger axis the approach ends with (common.approach: the snapshot's axis turned by yaw_delta). The grasp's own
    finger_axis may be its opposite (the axis is half-turn symmetric); the side of an offset part (a lean) follows this one."""
    from ...common.rotation import rot2
    return np.asarray(rot2(np.asarray(scene.finger_axis[:2], float), g.yaw_delta), float)


def root_grasp(boxes, key: str, prm, c, B, hg, r_g: float):
    """(grasp, planning scene) at radius r_g: pads centred on the width they pinch there (the handle and the blocks under its root),
    pan_root_depth under the handle's local top, the fingertips pan_root_floor_clear over the support, the palm over the root's
    top (root_scene); feasible when every other body keeps the margins (common.profile.required_z). The wall check is the caller's
    (true_wall)."""
    from ..insert.handle import handle_grasp, local_top
    sc = root_scene(boxes, key, B, hg, r_g + c.pan_root_keep)
    g = handle_grasp(boxes, key, prm, SimpleNamespace(handle_inset=float(hg[3] - r_g), handle_depth=c.pan_root_depth, palm_clear=c.pan_palm_clear,
                                                      wall_margin=0.0, local_top=True, skew=0.0))   # finger axis, yaw (the untrimmed body)
    if g is None:
        return None, sc
    centre, u = hg[0], hg[1]; t = np.array([-u[1], u[0]])
    pad_band = max((p.ew for p in sc.gripper if p.finger and "pad" in p.name), default=0.0086)
    lo, hi = _pinched(B, hg, r_g, pad_band)
    if np.isfinite(lo):
        g.xy = centre + r_g * u + 0.5 * (lo + hi) * t
        g.width = g.contact_width = float(hi - lo)
    top = float(sc.bodies[key].hi[2])
    z_pads = local_top(B, hg[2], g.xy, u) - c.pan_root_depth - sc.pad_center_dz
    z_floor = sc.support_z + c.pan_root_floor_clear - sc.tip_dz
    z_palm = top + c.pan_palm_clear - min(p.z_lo for p in sc.gripper if not p.finger)
    g.z = float(max(z_pads, z_floor, z_palm)); g.top = top
    g.z_pre = float(max(g.z, top + prm.margin_z - sc.tip_dz))
    req, who = required_z(sc, g, g.xy, final_axis(sc, g), replace(prm, palm_clear=c.pan_palm_clear))
    ok = bool(req <= g.z + 1e-6)
    g.bounds.update(kind="pan_root", grip_radius=float(r_g), handle_thickness=g.width, z_pads=float(z_pads), z_floor=float(z_floor), z_palm=float(z_palm),
                    grasp_clear=ok, grasp_binding=("" if ok else who), feasible=ok, req_excess_mm=round(1000 * max(0.0, req - g.z), 1))
    return g, sc


def cell_points(scene, spacing: float = 0.006):
    """Point grids (snapshot frame, site origin) of the scene's gripper parts with their offsets (du, dw; refine_hand_cells): the
    posed check of a leaned approach (common.posed.part_points ignores the offsets)."""
    u = np.r_[scene.finger_axis[:2], 0.0]; w = np.array([-u[1], u[0], 0.0]); z = np.array([0.0, 0.0, 1.0]); out = []
    for q in scene.gripper:
        nu = max(2, int(np.ceil(2 * q.eu / spacing)) + 1); nw = max(2, int(np.ceil(2 * q.ew / spacing)) + 1)
        nz = max(2, int(np.ceil((q.z_hi - q.z_lo) / spacing)) + 1)
        a, b, cz = np.meshgrid(np.linspace(q.du - q.eu, q.du + q.eu, nu), np.linspace(q.dw - q.ew, q.dw + q.ew, nw), np.linspace(q.z_lo, q.z_hi, nz), indexing="ij")
        out.append((q.name, a.reshape(-1, 1) * u + b.reshape(-1, 1) * w + cz.reshape(-1, 1) * z))
    return out


def plan_root(ctx, key: str, target: str):
    """(plan, info) of the root grasp, or (None, info) when no candidate keeps the smallest margins."""
    from ..insert.handle import raised_handle
    c = ctx.ctrl; sim = ctx.env.sim
    B = ctx.scene.bodies[key]; hg = raised_handle(B)
    info = dict(tried=0)
    if hg is None:
        return None, dict(info, reason="no raised handle")
    base = S.tables_as_support(S.refine_hand_cells(S.split_large(ctx.scene, keep={key}, max_extent=0.0), sim, band_u=c.pan_root_band_u))
    fingers = [p for p in base.gripper if p.finger]
    ew = max(p.ew for p in fingers)
    wall = true_wall(B, hg)
    r0 = wall + ew + c.pan_root_wall_margin
    rs = [r0 + k * c.pan_root_step for k in range(int(round(c.pan_root_span / c.pan_root_step)) + 1) if r0 + k * c.pan_root_step <= hg[3] - 0.02]
    info.update(wall_mm=round(1000 * wall, 1), r0_mm=round(1000 * r0, 1), handle_wall_mm=round(1000 * hg[6], 1))
    prm0 = ctx.prm
    u_h = np.asarray(hg[1], float); toward = -u_h                         # the lean: the hand's top toward the pan's centre
    for mx, mz in c.pan_root_margins:
        prm_u = replace(prm0, margin_xy=mx, margin_z=mz); prm = scaled(prm_u, ctx.var["speed"])   # plan_grasp scales prm_u itself
        for lean in c.pan_root_leans:
            sc = base
            if lean:
                g0, _ = root_grasp(base, key, prm, c, B, hg, rs[0])      # the final finger axis (for the lean's side)
                if g0 is None:
                    break
                fa = final_axis(base, g0); w = np.array([-fa[1], fa[0]])
                sgn = 1.0 if float(w @ toward) >= 0.0 else -1.0
                sc = replace(base, gripper=leaned_parts(base.gripper, sgn, lean))   # the hand as it arrives (the approach: posed check)
            for r in rs:
                info["tried"] += 1
                g, sc_g = root_grasp(sc, key, prm, c, B, hg, r)
                if g is None:
                    return None, dict(info, reason="no handle grasp")
                if not g.bounds["feasible"]:
                    continue
                g.bounds.update(margin_xy=mx, margin_z=mz, lean_deg=float(lean), true_wall=round(wall, 4))
                plan = plan_grasp(sc_g, target, replace(prm_u, palm_clear=c.pan_palm_clear), ctx.var, grasp=g)
                if lean:
                    from ...common import posed
                    from ...common.rotation import quat_xyzw_to_mat
                    from .rim_pitch import pitched
                    plan.R = pitched(plan.R, toward, np.radians(lean))     # kept through the carry (as the rim lean)
                    ob = posed.obstacles(root_scene(base, key, B, hg, r + c.pan_root_keep), skip={key})
                    clr, at = posed.path_clearance(plan.p, plan.R, quat_xyzw_to_mat(base.site_quat), cell_points(base), ob)
                    if clr < c.pan_root_path_margin:
                        info.setdefault("path_rejects", []).append([float(lean), round(1000 * r, 1), round(1000 * clr, 1), str(at[2]) if at else ""])
                        continue
                    info["path_clear_mm"] = round(1000 * clr, 1)
                info.update(margin_xy_mm=round(1000 * mx, 1), margin_z_mm=round(1000 * mz, 1), lean_deg=float(lean), grip_radius_mm=round(1000 * r, 1),
                            inset_mm=round(1000 * (hg[3] - r), 1), width_mm=round(1000 * g.width, 1))
                return plan, info
    return None, dict(info, reason="no candidate keeps the margins")
