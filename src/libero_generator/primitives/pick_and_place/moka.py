"""Moka pot grasps: a dedicated grasp target for the moka pot, whose body is wider than the open gripper.

    handle  the pads pinch the handle loop's top across its thin axis, the hand outside the body
    top     the pads pinch the lid's knob, the fingertips just over the lid

The pot's parts come from its collision geoms (moka_parts). The grasp is planned with common.approach.plan_grasp on a
scene in which the pot is split into its geoms and the grasped part is the target. `moka_perturb` shifts the planned
grasp (test only).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import scene as S
from ...common.approach import Grasp, plan_grasp
from ...common.profile import required_z
from ...common.rotation import quat_xyzw_to_mat, wrap
from ...common.variation import scaled


def is_moka(name: str, c) -> bool:
    return c.moka_grasp != "off" and any(s in name for s in c.moka_bodies)


def moka_parts(B):
    """The pot's parts from its geom boxes: dict(centre, u (unit radial toward the handle), t (tangential), handle (geom
    indices), knob (index), body_top (top of everything but the knob), wall (body's extent toward the handle), and the
    handle's outer radius, inner radius, top, tangential thickness and centre line)."""
    n = len(B.geoms)
    cor = [B.corners[8 * i: 8 * i + 8] for i in range(n)]
    lo = np.array([c.min(0) for c in cor]); hi = np.array([c.max(0) for c in cor]); cc = 0.5 * (lo + hi)
    area = np.prod(hi[:, :2] - lo[:, :2], axis=1)
    core = int(np.argmax(area)); centre = cc[core, :2]
    r = np.linalg.norm(cc[:, :2] - centre, axis=1)
    far = int(np.argmax(r)); h = float(np.arctan2(*(cc[far, :2] - centre)[::-1]))
    u = np.array([np.cos(h), np.sin(h)]); t = np.array([-u[1], u[0]])
    ang = np.arctan2(cc[:, 1] - centre[1], cc[:, 0] - centre[0])
    handle = [i for i in range(n) if r[i] > 0.030 and abs(wrap(ang[i] - h)) < np.radians(45)]
    near = [i for i in range(n) if r[i] < 0.015 and i != core]
    knob = max(near, key=lambda i: hi[i, 2]) if near else None
    rest = [i for i in range(n) if i not in handle and i != knob]
    lid = [i for i in range(n) if i not in handle and r[i] < 0.034]           # the body under the knob (not the spout)
    H = np.vstack([cor[i] for i in handle])
    ru = (H[:, :2] - centre) @ u; tt = (H[:, :2] - centre) @ t
    wall = max(float(np.max((cor[i][:, :2] - centre) @ u)) for i in rest)
    return dict(centre=centre, u=u, t=t, handle=handle, knob=knob, lid=lid, body_top=float(max(hi[i, 2] for i in rest)), wall=wall,
                r_out=float(ru.max()), r_in=float(ru.min()), h_top=float(H[:, 2].max()), thick=float(np.ptp(tt)),
                t_mid=0.5 * float(tt.min() + tt.max()), lo=lo, hi=hi)


def _split_pot(scene, key, parts, kind):
    """Planning copy with the pot split into its geoms; the grasped part is the target body '<key>#handle' (the handle's
    union) or '<key>#top' (the knob with the body under it: the fingers straddle the knob just over the lid, which the
    grasp height keeps moka_tip_clear above; as a separate obstacle the lid would need margin_z under the fingertips)."""
    B = scene.bodies[key]
    bodies = {k: v for k, v in scene.bodies.items() if k != key}
    grp = parts["handle"] if kind == "handle" else parts["lid"]
    C = np.vstack([B.corners[8 * i: 8 * i + 8] for i in grp])
    tk = f"{key}#{kind}"
    bodies[tk] = S.Body(tk, C.min(0), C.max(0), C, [B.geoms[i] for i in grp])
    for i, g in enumerate(B.geoms):
        if i in grp:
            continue
        c8 = B.corners[8 * i: 8 * i + 8]
        bodies[f"{key}#{i}"] = S.Body(f"{key}#{i}", c8.min(0), c8.max(0), c8, [g], exact=True)
    return replace(scene, bodies=bodies), tk


def _yaw_delta(scene, axis, prm):
    """Turn from the current finger axis to `axis` (half-turn symmetric), the turn nearer the wrist's neutral of the two."""
    fa0 = scene.finger_axis[:2]
    d = float(wrap(np.arctan2(axis[1], axis[0]) - np.arctan2(fa0[1], fa0[0])))
    d = (d + np.pi / 2) % np.pi - np.pi / 2
    if getattr(prm, "yaw_neutral", None) is not None:
        Rq = quat_xyzw_to_mat(scene.site_quat); off0 = float(wrap(np.arctan2(Rq[1, 0], Rq[0, 0]) - prm.yaw_neutral))
        alt = d - np.sign(d) * np.pi
        if abs(off0 + alt) + 0.5 * abs(alt) < abs(off0 + d) + 0.5 * abs(d):
            d = alt
    return d


def _closing_scene(sc, tk, width, c, margin_xy):
    """Planning copy for a knob grasp with the fingers along the handle direction: the finger parts' reach along the finger
    axis is that of fingers closed to the knob (`width`) plus moka_close_slack (the close command leads the arrival, so the
    fingers close on the way down: executed clearance is measured separately), and the pot's other parts (handle, spout)
    keep moka_self_margin_xy horizontally instead of margin_xy."""
    half = 0.5 * sc.pad_gap; extra = max(0.0, S.Q_OPEN - sc.finger_q)
    parts = [replace(q, eu=0.5 * width + c.moka_close_slack + max(0.0, q.eu - extra - half)) if q.finger else q for q in sc.gripper]
    own = tk.split("#")[0] + "#"
    bodies = {k: (replace(B, margin_dxy=c.moka_self_margin_xy - margin_xy) if k.startswith(own) and k != tk else B)
              for k, B in sc.bodies.items()}
    return replace(sc, gripper=parts, bodies=bodies)


def moka_grasp(scene, key, kind, prm, c, u_var=None):
    """(planning scene, Grasp) of the pot `key` by its handle or its knob."""
    B = scene.bodies[key]; P = moka_parts(B)
    sc, tk = _split_pot(scene, key, P, kind)
    u, t, centre = P["u"], P["t"], P["centre"]
    fingers = [q for q in scene.gripper if q.finger]
    ew = max(q.ew for q in fingers)
    if kind == "handle":
        r_lo = P["wall"] + ew + c.moka_wall_margin; r_hi = P["r_out"] - c.moka_handle_inset
        frac = c.moka_handle_frac + (0.0 if u_var is None else c.moka_handle_frac_var * u_var)
        r_g = r_lo + float(np.clip(frac, 0.0, 1.0)) * max(0.0, r_hi - r_lo)
        xy = centre + r_g * u + P["t_mid"] * t
        ru = lambda i: (B.corners[8 * i: 8 * i + 8][:, :2] - centre) @ u
        band = [i for i in P["handle"] if ru(i).min() < r_g + 0.006 and ru(i).max() > r_g - 0.006]   # the handle at the pads
        axis = t; width = float(np.ptp(np.vstack([B.corners[8 * i: 8 * i + 8][:, :2] for i in (band or P["handle"])]) @ t))
        z = P["h_top"] - c.moka_handle_depth - scene.pad_center_dz
        info = dict(grip_radius=round(r_g, 4), r_lo=round(r_lo, 4), r_hi=round(r_hi, 4), handle_top=round(P["h_top"], 4))
    else:
        i = P["knob"]; lo, hi = P["lo"][i], P["hi"][i]
        xy = 0.5 * (lo[:2] + hi[:2])
        Cb = B.corners[8 * i: 8 * i + 8][:, :2]
        z_tip = P["body_top"] + c.moka_tip_clear - scene.tip_dz     # fingertips just over the lid
        z_pad = float(hi[2]) - c.moka_knob_depth - scene.pad_center_dz
        z = max(z_tip, z_pad)
        axis = t                                               # fingers across the handle direction: with the gripper open the
        info = dict(knob_top=round(float(hi[2]), 4), lid_top=round(P["body_top"], 4),   # fingers along it reach over the handle
                    pad_band_mm=round(1000 * (float(hi[2]) - (z + min(q.z_lo for q in fingers if "pad" in q.name))), 1))
        if c.moka_top_axis == "min_turn":                      # ... unless the fingers, closing on the way down, stay clear of
            sc_u = _closing_scene(sc, tk, float(np.ptp(Cb @ u)), c, prm.margin_xy)   # the handle and the spout
            g_u = Grasp(target=tk, xy=xy, z=float(z), z_pre=float(z), finger_axis=np.r_[u, 0.0], width=float(np.ptp(Cb @ u)),
                        height=0.0, top=float(sc.bodies[tk].hi[2]), yaw_delta=0.0)
            req_u, who_u = required_z(sc_u, g_u, xy, u, replace(prm, palm_clear=c.moka_palm_clear))
            info.update(along_req_z=round(float(req_u), 4), along_binding=who_u)
            if req_u <= z + 1e-6 and abs(_yaw_delta(scene, u, prm)) < abs(_yaw_delta(scene, t, prm)) - 1e-6:
                axis = u                                       # the approach plan: open fingers against everything else; the
                own = tk.split("#")[0] + "#"                   # pot's other parts were checked with the fingers closing above
                sc = replace(sc, bodies={k: B for k, B in sc.bodies.items() if not k.startswith(own) or k == tk})
        info.update(finger_dir="along" if axis is u else "across")
        width = float(np.ptp(Cb @ axis))
    dr, dt, dz, dyaw = c.moka_perturb
    xy = np.asarray(xy, float) + dr * u + dt * t; z = float(z) + dz
    if dyaw:
        ca, sa = np.cos(np.radians(dyaw)), np.sin(np.radians(dyaw)); axis = np.array([ca * axis[0] - sa * axis[1], sa * axis[0] + ca * axis[1]])
    d_yaw = _yaw_delta(scene, axis, prm)
    top = float(B.hi[2])
    z_pre = float(max(z, top + prm.margin_z - scene.tip_dz))
    g = Grasp(target=tk, xy=xy, z=float(z), z_pre=z_pre, finger_axis=np.r_[axis, 0.0], width=width, height=float(B.hi[2] - B.lo[2]),
              top=float(sc.bodies[tk].hi[2]), yaw_delta=d_yaw, contact_width=width)
    req, who = required_z(sc, g, xy, axis, replace(prm, palm_clear=c.moka_palm_clear))
    free = req <= g.z + 1e-6
    g.bounds = dict(kind=f"moka_{kind}", feasible=bool(free), grasp_clear=bool(free), grasp_binding=(who if not free else ""),
                    req_z=round(float(req), 4), handle_dir=u.tolist(), body_centre=centre.tolist(), width_mm=round(1000 * width, 1),
                    perturb=list(c.moka_perturb), **info)
    return sc, g


def plan_moka(ctx, key):
    """approach plan of the moka grasp (ctrl.moka_grasp), or None when it is not admissible (the caller falls back)."""
    c = ctx.ctrl
    if c.moka_grasp == "handle2":
        return plan_handle2(ctx, key)
    u_var = None if ctx.var.get("seed") is None else float(np.random.default_rng([int(ctx.var["seed"]), 0x40CA]).uniform(-1.0, 1.0))
    base = S.tables_as_support(S.refine_fingers(S.refine_hand(S.split_large(ctx.scene, keep={key}, max_extent=0.0), ctx.env.sim), ctx.env.sim))
    prm = scaled(replace(ctx.prm, palm_clear=c.moka_palm_clear), ctx.var["speed"])
    sc, g = moka_grasp(base, key, c.moka_grasp, prm, c, u_var)
    ctx.moka_info = dict(g.bounds)
    if not g.bounds["feasible"] and not any(c.moka_perturb):
        return None
    return plan_grasp(sc, g.target, prm, ctx.var, grasp=g)


def _sliced(parts, dz: float):
    """Gripper parts cut along z into slices of at most dz (a leaned part's re-box then hugs the leaned shape: one tall finger
    box leaned by 20 deg re-boxes into a box 50 mm wide that reaches over the lid)."""
    out = []
    for q in parts:
        n = max(1, int(np.ceil((q.z_hi - q.z_lo) / dz)))
        zs = np.linspace(q.z_lo, q.z_hi, n + 1)
        out += [replace(q, name=f"{q.name}:z{j}" if n > 1 else q.name, z_lo=float(zs[j]), z_hi=float(zs[j + 1])) for j in range(n)]
    return out


def _handle2_at(sc, B, P, tk, r_g, prm, c):
    """Grasp of the handle at radius r_g (pads across the handle, centred on the width they pinch there, moka_h2_depth under the
    handle's local top) on the planning scene sc; bounds carry feasibility (common.profile.required_z with the final axis)."""
    from .pan_root import final_axis
    u, t, centre = P["u"], P["t"], P["centre"]
    pads = [q for q in sc.gripper if q.finger and "pad" in q.name]
    pew = max((q.ew for q in pads), default=0.009)
    pz_lo = min((q.z_lo for q in pads), default=-0.005); pz_hi = max((q.z_hi for q in pads), default=0.012)
    cor = lambda i: B.corners[8 * i: 8 * i + 8]
    ru = lambda i: (cor(i)[:, :2] - centre) @ u
    band = [i for i in P["handle"] if ru(i).min() < r_g + pew and ru(i).max() > r_g - pew] or P["handle"]
    top = max(float(cor(i)[:, 2].max()) for i in band)
    z = top - c.moka_h2_depth - sc.pad_center_dz
    core = [i for i in band if ru(i).min() < r_g + 0.5 * pew and ru(i).max() > r_g - 0.5 * pew] or band   # under the pads' middle
    zb = [i for i in core if cor(i)[:, 2].min() < z + pz_hi and cor(i)[:, 2].max() > z + pz_lo] or core
    tt = np.concatenate([(cor(i)[:, :2] - centre) @ t for i in zb])
    width = float(np.ptp(tt)); xy = centre + r_g * u + 0.5 * float(tt.min() + tt.max()) * t
    zf = [i for i in band if cor(i)[:, 2].min() < z + pz_hi and cor(i)[:, 2].max() > z + pz_lo]   # the whole pad band
    w_full = float(np.ptp(np.concatenate([(cor(i)[:, :2] - centre) @ t for i in zf]))) if zf else width
    edge = w_full > width + 0.002     # a wider geom (the root block) under the pads' edge only: the pads would pinch its corner strip
    d_yaw = _yaw_delta(sc, t, prm)
    z_pre = float(max(z, float(B.hi[2]) + prm.margin_z - sc.tip_dz))
    g = Grasp(target=tk, xy=xy, z=float(z), z_pre=z_pre, finger_axis=np.r_[t, 0.0], width=width, height=float(B.hi[2] - B.lo[2]),
              top=float(sc.bodies[tk].hi[2]), yaw_delta=d_yaw, contact_width=width)
    req, who = required_z(sc, g, xy, final_axis(sc, g), replace(prm, palm_clear=c.moka_palm_clear))
    ok = bool(req <= g.z + 1e-6) and not (edge and c.moka_h2_no_edge)
    if edge and c.moka_h2_no_edge:
        who = "edge_contact"
    g.bounds = dict(kind="moka_handle2", feasible=ok, grasp_clear=ok, grasp_binding=("" if ok else who), req_excess_mm=round(1000 * max(0.0, req - g.z), 1),
                    grip_radius=round(float(r_g), 4), local_top=round(top, 4), width_mm=round(1000 * width, 1), handle_dir=u.tolist(),
                    body_centre=centre.tolist(), perturb=list(c.moka_perturb))
    return g


def plan_handle2(ctx, key):
    """approach plan of moka_grasp='handle2' (as the reference dataset: the handle near its root, the hand's top leaned outward), or None."""
    from ...common import posed
    from ...common.rotation import quat_xyzw_to_mat
    from .pan_root import cell_points, final_axis, leaned_parts
    from .rim_pitch import pitched
    c = ctx.ctrl; sim = ctx.env.sim
    base = S.tables_as_support(S.refine_fingers(S.refine_hand_cells(S.split_large(ctx.scene, keep={key}, max_extent=0.0), sim), sim))
    B = base.bodies[key]; P = moka_parts(B); u, t = P["u"], P["t"]
    prm_u = replace(ctx.prm, palm_clear=c.moka_palm_clear); prm = scaled(prm_u, ctx.var["speed"])
    sc0, tk = _split_pot(base, key, P, "handle")
    own = key + "#"
    sc0 = replace(sc0, bodies={k: (replace(Bk, margin_dxy=c.moka_h2_self_margin - prm.margin_xy) if k.startswith(own) and k != tk else Bk)
                               for k, Bk in sc0.bodies.items()})
    ew = max(q.ew for q in base.gripper if q.finger)
    r_lo = P["wall"] + ew + c.moka_h2_self_margin; r_hi = P["r_out"] - c.moka_handle_inset
    fr = [f for f in np.arange(c.moka_h2_frac, 1.0 + 1e-9, max(c.moka_h2_frac_step, 1e-3))]
    R0 = quat_xyzw_to_mat(base.site_quat); pts = cell_points(base); ob = posed.obstacles(sc0, skip={tk})
    info = dict(r_lo=round(r_lo, 4), r_hi=round(r_hi, 4), tried=[])
    sl = _sliced(sc0.gripper, c.moka_h2_slice_dz)
    pert = any(c.moka_perturb)
    for lean in c.moka_h2_leans:
        sc = sc0
        if lean:
            g0 = _handle2_at(replace(sc0, gripper=sl), B, P, tk, r_lo, prm, c)
            fa = final_axis(sc0, g0); w = np.array([-fa[1], fa[0]])
            sc = replace(sc0, gripper=leaned_parts(sl, 1.0 if float(w @ u) >= 0.0 else -1.0, lean))
        for f in fr:
            r_g = r_lo + float(f) * max(0.0, r_hi - r_lo)
            g = _handle2_at(sc, B, P, tk, r_g, prm, c)
            rec = [float(lean), round(float(f), 2), round(1000 * r_g, 1), g.bounds["feasible"], g.bounds["grasp_binding"]]
            if not g.bounds["feasible"]:
                info["tried"].append(rec); continue
            if pert:                                                   # test only: the chosen grasp shifted, no replanning
                dr, dt, dz, dyaw = c.moka_perturb
                g.xy = np.asarray(g.xy, float) + dr * u + dt * t; g.z = float(g.z) + dz
                if dyaw:
                    a = np.radians(dyaw); fa2 = g.finger_axis[:2]
                    g.finger_axis = np.r_[np.cos(a) * fa2[0] - np.sin(a) * fa2[1], np.sin(a) * fa2[0] + np.cos(a) * fa2[1], 0.0]
                    g.yaw_delta = _yaw_delta(sc, g.finger_axis[:2], prm)
            plan = plan_grasp(sc, tk, replace(prm_u, fallback_no_worse=True) if c.moka_h2_app_no_worse else prm_u, ctx.var, grasp=g)
            if lean:
                plan.R = pitched(plan.R, u, np.radians(lean))          # hand's top toward +u (outward), kept through the carry
            clr, at = posed.path_clearance(plan.p, plan.R, R0, pts, ob, every=1)
            rec += [round(1000 * clr, 1), (str(at[1]) + "|" + str(at[2])) if at else ""]
            if lean and clr < c.moka_h2_path_margin and not pert:
                info["tried"].append(rec); continue
            info["tried"].append(rec)
            info.update(lean_deg=float(lean), frac=round(float(f), 2), path_clear_mm=round(1000 * clr, 1))
            ctx.moka_info = dict(g.bounds, **info); ctx.lean_deg = float(lean)
            return plan
    ctx.moka_info = dict(kind="moka_handle2", feasible=False, **info)
    return None


def offset_parts(sim, snap, dz: float):
    """Gripper parts of the current pose for set-down planning: each collision geom's box sampled and cut into z slices of at
    most dz, each slice a rectangle with its own centre offset (du along the finger axis, dw across it; GripperPart.off) and
    half extents. A leaned hand (handle2) re-boxed about the site would reach as far inward as outward (+-89 mm across the finger
    axis for a 30 deg lean): the second moka pot of L-09 then has no touch spot beside the first and is dropped."""
    import mujoco
    m, d = S._raw(sim); sp = snap.site_pos
    fa = np.asarray(snap.finger_axis[:2], float); fa = fa / np.linalg.norm(fa); fw = np.array([-fa[1], fa[0]])
    open_extra = max(0.0, S.Q_OPEN - snap.finger_q)
    s = np.linspace(-1.0, 1.0, 7); grid = np.array(np.meshgrid(s, s, s, indexing="ij")).reshape(3, -1).T
    out = []
    for g in range(m.ngeom):
        if not S.is_collision(m, g):
            continue
        gname = S._name(m, mujoco.mjtObj.mjOBJ_GEOM, g); bname = S._name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g]))
        if not (S.robot_geom(bname) or S.robot_geom(gname)) or not (bname.startswith("gripper") or gname.startswith("gripper")):
            continue
        finger = any(k in gname for k in S.FINGER_KEYS) or any(k in bname for k in S.FINGER_KEYS)
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        P = d.geom_xpos[g] + (c + grid * h) @ d.geom_xmat[g].reshape(3, 3).T - sp
        z0, z1 = float(P[:, 2].min()), float(P[:, 2].max()); n = max(1, int(np.ceil((z1 - z0) / dz)))
        zs = np.linspace(z0, z1, n + 1); cell = (z1 - z0) / 6.0
        for j in range(n):
            sel = (P[:, 2] >= zs[j] - cell) & (P[:, 2] <= zs[j + 1] + cell)
            U = P[sel, :2] @ fa; W = P[sel, :2] @ fw
            eu = 0.5 * float(np.ptp(U)) + (open_extra if finger else 0.0)
            out.append(S.GripperPart(f"{gname or bname}:s{j}", float(zs[j]), float(zs[j + 1]),
                                     float(np.max(np.linalg.norm(P[sel, :2], axis=1))) + (open_extra if finger else 0.0), finger,
                                     eu, 0.5 * float(np.ptp(W)), du=0.5 * float(U.min() + U.max()), dw=0.5 * float(W.min() + W.max()), off=True))
    return out

