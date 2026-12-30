"""Side grasp into an enclosure (pick_and_place grasp kinds 'rim_side' / 'box_side'; ctrl.shelf_side, off by default): for
an object under a board that no vertical hand reaches.

The hand's approach axis is the object's down axis rolled about the finger axis by `shelf_rolls` (90 deg: level). Rim
object: the pads pinch the wall `shelf_depths` below the rim. Box object: the finger axis along a footprint axis that fits
the open gripper. Approach: a straight move along the approach axis from a pre-pose `shelf_ins` back, joined to a move
from the start. Admissible: the hand and the fingers keep `shelf_margin` (3-D, common.posed), the wrist links keep
`shelf_arm_margin` and the inverse kinematics reaches the poses. After the grasp, skills.slide_out takes the object back
out.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import Grasp, Plan
from ...common.grasp_rim import rim_points, wall_radius
from ...common.paths import blend, linear
from ...common.rotation import log_rot, quat_xyzw_to_mat, rodrigues
from ...common.timing import axis_limits
from .rim_pitch import _finger_points, _gaps

_FAILED: dict = {}                                                      # scene states without a plan (this process)


def _frame(f, a):
    """Columns (f, a, f x a) for orthonormal f (finger axis) and a (approach axis)."""
    return np.c_[f, a, np.cross(f, a)]


def hand_mesh_points(sim, hand) -> np.ndarray:
    """Vertices and face centroids of the hand's (non-finger) collision meshes relative to the grip site, world axes at the
    current pose. Read-only."""
    import mujoco
    m, d = S._raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    out = []
    for name in sorted({g.name.split(":")[0] for g in hand.gripper if not g.finger}):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            continue
        if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[gid]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V = m.mesh_vert[a:a + k] @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid] - sp
            fa, fk = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            out.append(V); out.append(V[m.mesh_face[fa:fa + fk]].mean(axis=1))
        else:
            out.append(S.geom_world_box(m, d, gid) - sp)
    if not out:                                                          # no meshes: the snapshot's hand bands
        return np.vstack([q for name, q in posed.part_points(hand, closed=True) if not any(g.name == name and g.finger for g in hand.gripper)])
    return np.vstack(out)


def object_frame(sim, key: str, min_deg: float):
    """(origin, F) of the target's root body when its local z is tilted more than min_deg from the vertical, else None."""
    import mujoco
    m, d = S._raw(sim)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)
    if b < 0:
        return None
    F = d.xmat[b].reshape(3, 3).copy()
    if float(np.degrees(np.arccos(np.clip(F[2, 2], -1.0, 1.0)))) <= min_deg:
        return None
    return d.xpos[b].copy(), F


def _thin(P, n):
    if len(P) <= n:
        return P
    return P[np.linspace(0, len(P) - 1, n).astype(int)]


def plan_side(ctx, key: str, prm, c):
    """(Plan, info) or (None, info)."""
    t0 = time.perf_counter()
    ctx.preshape = None
    sim = ctx.env.sim; sc = ctx.scene
    boxes = S.tables_as_support(S.split_large(sc, keep={key}, max_extent=0.0))
    B = boxes.bodies[key]
    memo_key = (key, tuple(np.round(B.lo, 3)), tuple(np.round(B.hi, 3)), tuple(np.round(sc.site_pos, 3)))
    if memo_key in _FAILED:
        return None, dict(_FAILED[memo_key], cached=True)
    hand = S.refine_fingers(S.refine_hand(sc, sim), sim)
    R0 = quat_xyzw_to_mat(sc.site_quat)
    H_fine = hand_mesh_points(sim, hand)
    frame = object_frame(sim, key, c.shelf_frame_deg)
    shapes = [None]                                                     # the gripper fully open, then (stacked_preshape,
    if getattr(c, "stacked_preshape", False):                            # stacked.py's helper) opened only part way
        from .stacked import preshape_options
        shapes += [o for o in sorted(preshape_options(float(hand.pad_gap)), key=lambda o: -o[2])
                   if o[1] > 0 and o[2] >= float(getattr(c, "stacked_preshape_min_gap", 0.0))]
    tried_shapes = []; info = {}; rim = None; cands = []
    for shape in shapes:
        P = prepare(boxes, hand, R0, H_fine, key, c, frame, gap=None if shape is None else shape[2])
        if frame is not None and c.shelf_relevel > 0:                    # the rotation that turns the object's axis upright
            b = frame[1][:, 2]; ax = np.cross(b, [0.0, 0.0, 1.0]); n_ = float(np.linalg.norm(ax))
            P["st"]["relevel"] = (ax / n_ * np.arctan2(n_, float(b[2])) * c.shelf_relevel).tolist() if n_ > 1e-6 else None
        cands, pose, check, st, rim, entry = P["cands"], P["pose"], P["check"], P["st"], P["rim"], P["entry"]
        gap_open, H_c, obs, sup, clr = P["gap_open"], P["H_c"], P["obs"], P["sup"], P["clr"]
        st["obs_all"] = P["obs_all"]
        passes = [c.shelf_margin] + ([c.shelf_margin_min] if c.shelf_margin_min < c.shelf_margin else [])
        for marg in passes:
            if time.perf_counter() - t0 > c.shelf_budget_s:                # planning time budget (a fail costs the attempt's time)
                break
            st["deadline"] = t0 + c.shelf_budget_s
            plan, info = _search(ctx, c, prm, sim, sc, key, B, cands, pose, check, entry, st, marg, hand, gap_open, H_c, R0, obs, sup, clr)
            if plan is not None:
                if shape is not None:
                    ctx.preshape = dict(cmd=float(shape[0]), steps=int(shape[1]), gap=float(shape[2]), k0=None)
                    plan.grasp.bounds["preshape_gap_mm"] = round(1000 * shape[2], 1)
                return plan, dict(info, margin_mm=round(1000 * marg, 1), gap_mm=round(1000 * gap_open, 1), t_plan_s=round(time.perf_counter() - t0, 1))
        tried_shapes.append(dict(gap_mm=round(1000 * gap_open, 1), rejected=info.get("rejected")))
    out = dict(info, reason="no admissible side grasp", rim=rim, candidates=len(cands), shapes=tried_shapes, t_plan_s=round(time.perf_counter() - t0, 1))
    _FAILED[memo_key] = out
    return None, out


def prepare(boxes, hand, R0, H_fine, key: str, c, frame=None, gap=None) -> dict:
    """Candidates and pose checks of plan_side (no simulator: offline checks use the same function). frame: (origin, F) of a
    tilted object (F's columns = its local axes in world; rim found in that frame, the down axis -F z), None: upright."""
    Bw = boxes.bodies[key]
    if frame is not None:
        o_, F_ = np.asarray(frame[0], float), np.asarray(frame[1], float)
        cl = (Bw.corners - o_) @ F_
        B = replace(Bw, corners=cl, lo=cl.min(0), hi=cl.max(0))
    else:
        o_, F_ = np.zeros(3), np.eye(3); B = Bw
    top = float(B.hi[2])
    W_ = lambda x: o_ + F_ @ x                                           # local point -> world
    V_ = lambda x: F_ @ x                                                # local direction -> world
    a0 = R0[:, 2] * (1.0 if R0[2, 2] < 0 else -1.0)                     # the hand's approach axis now (down)
    f0 = np.r_[hand.finger_axis[:2], 0.0]; f0 = f0 - (f0 @ a0) * a0; f0 /= np.linalg.norm(f0)
    X0 = _frame(f0, a0)
    gap_open = hand.pad_gap + 2 * max(0.0, S.Q_OPEN - hand.finger_q) if gap is None else float(gap)
    H_c = _thin(H_fine, 700)
    F_fine = _finger_points(hand, gap_open, spacing=0.006); F_c = _finger_points(hand, gap_open, spacing=0.012)
    obs_all = posed.obstacles(boxes, skip={key})
    ctr_ = 0.5 * (Bw.lo + Bw.hi)                                         # the pose checks: boxes near the target only (speed)
    sel = np.linalg.norm(obs_all[0] - ctr_, axis=1) - np.linalg.norm(obs_all[2], axis=1) < c.shelf_near
    obs = (obs_all[0][sel], obs_all[1][sel], obs_all[2][sel], [k for k, f_ in zip(obs_all[3], sel) if f_])
    obs_t = posed.obstacles(replace(boxes, bodies={key: Bw}))
    sup = boxes.support_z
    pcd = np.array([0.0, 0.0, boxes.pad_center_dz])

    def clr(P, ob):
        return posed.clearance(P, ob)[0] if len(P) else np.inf

    # ---- the object's grasp candidates: (cost, kind, pad point, finger axis, approach axis, record)
    cands = []
    ang, rad, centre, handles = rim_points(B, top)
    rim = len(ang) >= 6
    rolls = tuple(float(r) for r in c.shelf_rolls)
    tilts = tuple(float(b) for b in c.shelf_tilts)
    if rim:
        zs = top - np.arange(0.0, float(top - B.lo[2]) + 1e-9, 0.004)
        zr = {}
        for zq in zs:
            for a_ in (0.0, 90.0, 180.0, 270.0):
                r_ = wall_radius(B, centre, np.array([np.cos(np.radians(a_)), np.sin(np.radians(a_))]), zq, top, band=top - zq + 0.012)
                if r_ is not None:
                    zr.setdefault(round(float(zq), 4), []).append(r_)
        wz = np.array(sorted(zr)); wr = np.array([float(np.median(zr[k])) for k in sorted(zr)]) if zr else np.array([float(np.median(rad))])
        if len(wz) == 0:
            wz = np.array([top])
        for deg in range(0, 360, int(c.shelf_rim_step)):
            th = np.radians(deg); u = np.array([np.cos(th), np.sin(th)])
            if len(handles) and np.min(np.abs((handles - th + np.pi) % (2 * np.pi) - np.pi)) < np.radians(35):
                continue
            near = np.abs((ang - th + np.pi) % (2 * np.pi) - np.pi) < np.radians(25)
            if not near.any():
                continue
            for depth in c.shelf_depths:
                r_w = wall_radius(B, centre, u, top - depth, top)
                r = r_w if r_w is not None and abs(r_w - float(np.median(rad[near]))) < 0.01 else float(np.median(rad[near]))
                pad = np.r_[centre + r * u, top - depth]
                f0_ = np.r_[u, 0.0]; t_ = np.array([-u[1], u[0], 0.0])
                for beta in tilts:                                       # tilt about the rim tangent: the hand's top away from
                    Rb = rodrigues(t_ * np.radians(beta))                # the centre (approach toward the centre and down)
                    fb, ab = Rb @ f0_, Rb @ np.array([0.0, 0.0, -1.0])
                    for rho in rolls:
                        for s in ((1.0, -1.0) if rho > 0 else (1.0,)):
                            if beta == 0.0 and rho == 0.0 and frame is None:
                                continue                                 # (the ordinary rim grasp)
                            a = rodrigues(fb * np.radians(s * rho)) @ ab
                            cands.append((c.shelf_w_roll * rho + c.shelf_w_tilt * beta + c.shelf_w_depth * 1000 * abs(depth - c.shelf_depth_pref), "rim_side", W_(pad), V_(fb), V_(a),
                                          dict(rim_deg=deg, roll=rho * s, tilt=beta, depth_mm=round(1000 * depth))))
        wall_need = c.under_wall_half + c.under_rim_margin
    else:
        from ...common.geometry import footprint
        ctr, axes, widths = footprint(B.corners)
        half = 0.5 * np.asarray(widths, float)
        Hh = float(B.hi[2] - B.lo[2])
        for i in range(2):
            ef = np.r_[np.asarray(axes[i], float)[:2], 0.0]; ef /= np.linalg.norm(ef)
            eo = np.r_[np.asarray(axes[1 - i], float)[:2], 0.0]; eo /= np.linalg.norm(eo)
            wf, wo = 2 * float(half[i]), 2 * float(half[1 - i])
            if wf > gap_open - c.shelf_box_clear:
                continue
            for rho in rolls:
                for s in (1.0, -1.0):
                    h = s * eo
                    a = np.cos(np.radians(rho)) * np.array([0.0, 0.0, -1.0]) + np.sin(np.radians(rho)) * h
                    sh = max(0.0, 0.5 * wo - c.shelf_box_inset) * np.sin(np.radians(rho))
                    for fr in c.shelf_box_fracs:
                        zp = min(float(B.lo[2]) + fr * Hh, top - c.shelf_box_top_in)
                        pad = np.r_[np.asarray(ctr, float)[:2] - h[:2] * sh, zp]
                        cands.append((c.shelf_w_roll * rho + c.shelf_w_frac * abs(fr - 0.5) * 100, "box_side", W_(pad), V_(ef), V_(a),
                                      dict(axis=i, roll=rho * s, frac=fr, width_mm=round(1000 * wf), shift_mm=round(1000 * sh))))
        wall_need = None
    if getattr(c, "shelf_level", False):                                # shelf_level: the level pinch through the opening (world box)
        from .shelf_level import level_candidates                       # (shelf_level.py), any object whose width fits
        cands += level_candidates(Bw, obs_all, boxes.support_z, gap_open, c)
    if getattr(c, "mw_take_handle", False):                             # mw_take_handle: the handle (microwave_take.py)
        from .microwave_take import handle_candidates
        cands += handle_candidates(B, c, W_, V_)

    def wall_clear(W):
        W = (W - o_) @ F_
        rho_ = np.linalg.norm(W[:, :2] - centre, axis=1)
        rw = np.interp(W[:, 2], wz, wr)
        return float(np.min(np.maximum(W[:, 2] - (top - c.shelf_rim_slack) + wall_need, np.abs(rho_ - rw) - c.under_wall_half)))

    def pose(pad, f, a, sign=None):
        """(site position, orientation, M) for pads at `pad`, finger axis +-f (the smaller turn; `sign` forces one), approach a."""
        best = None
        for sf in ((1.0, -1.0) if sign is None else (float(sign),)):
            M = _frame(sf * f, a) @ X0.T
            angle = float(np.linalg.norm(log_rot(M)))
            if best is None or angle < best[0]:
                best = (angle, M)
        angle, M = best
        return pad - M @ pcd, M @ R0, M, angle

    st = {}

    def check(q, M, fine=False):
        """None if admissible, else the reason."""
        Hp = q + (H_fine if fine else H_c) @ M.T; Fp = q + (F_fine if fine else F_c) @ M.T
        ch, jh = posed.clearance(Hp, obs); cf, jf = posed.clearance(Fp, obs)
        st["last"] = (round(1000 * ch, 1), obs[3][jh] if jh >= 0 else None, round(1000 * cf, 1), obs[3][jf] if jf >= 0 else None)
        if min(ch, cf) < st["margin"]:
            return "hand" if ch <= cf else "fingers"
        if min(float(Hp[:, 2].min()), float(Fp[:, 2].min())) - sup < st["margin"]:
            return "support"
        if clr(Hp, obs_t) < c.shelf_target_clear:
            return "target"
        if rim and not st.get("level"):                                 # (a level pinch is checked as a box pinch)
            if wall_clear(Fp) < wall_need - 0.001:
                return "wall"
        elif clr(Fp, obs_t) < 0.5 * c.shelf_box_clear - 0.001:
            return "box"
        return None

    cands.sort(key=lambda r: r[0])
    def entry(q, M, a):
        """((L, pre, near, record), rejections) or (None, rejections): the hand goes the last L along the approach axis (from
        `near`), before that level along a horizontal direction from `pre` (the straight continuation first, then the others);
        every pose checked every ~1 cm."""
        why = {}
        ah = np.r_[a[:2], 0.0]; n_ = float(np.linalg.norm(ah)); ah = ah / n_ if n_ > 1e-6 else np.array([1.0, 0.0, 0.0])
        th0 = float(np.degrees(np.arctan2(ah[1], ah[0])))
        for L in st.get("ins") or c.shelf_ins:
            near = q - L * a
            bad = None
            for s_ in np.linspace(0.0, 1.0, max(3, int(np.ceil(L / 0.01)) + 1)):
                bad = check(q - s_ * L * a, M)
                if bad is not None:
                    break
            if bad is not None:
                why["line_" + bad] = why.get("line_" + bad, 0) + 1; continue
            if L >= c.shelf_straight_min:
                return (L, near, near, dict(level_mm=0)), why
            for dth in c.shelf_entry_dirs:
                v = np.array([np.cos(np.radians(th0 + dth)), np.sin(np.radians(th0 + dth)), 0.0])
                for Ls in c.shelf_entry_lens:
                    bad = None
                    for s_ in np.linspace(0.0, 1.0, max(3, int(np.ceil(Ls / 0.01)) + 1)):
                        bad = check(near - s_ * Ls * v, M)
                        if bad is not None:
                            break
                    if bad is None:
                        return (L, near - Ls * v, near, dict(level_mm=round(1000 * Ls), level_dir=float(dth))), why
                    why["level_" + bad] = why.get("level_" + bad, 0) + 1
        return None, why

    return dict(cands=cands, pose=pose, check=check, entry=entry, st=st, rim=rim, gap_open=gap_open, H_c=H_c, obs=obs, obs_all=obs_all, sup=sup, clr=clr)

def _exit_path(c, Bh, qg, pre, near, a, M, H_c, obs, sup, clr):
    """([waypoints], out mm) or None: back along the entry (near, pre), then level out of the opening along the entry's
    horizontal direction by the first of shelf_exit_outs whose path keeps the hand and the held object (rigid with the hand)
    shelf_exit_margin from every other body and the support, and from whose end the held object can rise shelf_exit_rise."""
    held = np.vstack([Bh.corners, 0.5 * (Bh.corners[:-1] + Bh.corners[1:])]) - qg
    out = np.r_[pre[:2] - qg[:2], 0.0]
    if float(np.linalg.norm(out)) < 1e-6:
        out = np.r_[-a[:2], 0.0]
    out0 = out / max(float(np.linalg.norm(out)), 1e-9)

    def ok(q, held_too=True):
        Hp = q + H_c @ M.T
        if clr(Hp, obs) < c.shelf_exit_margin or float(Hp[:, 2].min()) - sup < c.shelf_exit_margin:
            return False
        if held_too:
            Op = q + held
            if clr(Op, obs) < c.shelf_exit_margin or float(Op[:, 2].min()) - sup < 0.0:
                return False
        return True
    from ...common.rotation import rot2
    for lz, dth, L in [(lz, d_, L) for lz in c.shelf_exit_lifts for d_ in c.shelf_exit_dirs for L in c.shelf_exit_outs]:
        lift = np.r_[0.0, 0.0, lz]
        base = [near + lift, pre + lift] if float(np.linalg.norm(pre - near)) > 1e-4 else [pre + lift]
        out = np.r_[rot2(out0[:2], np.radians(dth)), 0.0]
        W = base + [base[-1] + L * out]
        P = [qg] + W; good = True
        for i in range(1, len(P)):
            n = max(2, int(np.ceil(float(np.linalg.norm(P[i] - P[i - 1])) / 0.01)) + 1)
            for s_ in np.linspace(0.0, 1.0, n):
                q = P[i - 1] + s_ * (P[i] - P[i - 1])
                if not ok(q, held_too=(i > 1 or s_ > 0.5)):           # the held object rests on its support at the grasp
                    good = False; break
            if not good:
                break
        if good and all(ok(W[-1] + np.r_[0.0, 0.0, dz]) for dz in np.arange(0.0, c.shelf_exit_rise + 1e-9, 0.01)):
            return W, dict(out_mm=round(1000 * L), dir=float(dth), lift_mm=round(1000 * lz))
    return None


def _search(ctx, c, prm, sim, sc, key, B, cands, pose, check, entry, st, marg, hand, gap_open, H_c, R0, obs, sup, clr):
    top = float(B.hi[2])
    st["margin"] = marg
    B_held = sc.bodies[key]
    from ...common.arm import arm_clearance, solve
    m_, d_ = S._raw(sim)
    rej = {}; tried = []; n_ok = 0; best_by = {}
    p0 = sc.site_pos.copy()
    if any(r[5].get("level") for r in cands) and c.shelf_level_jlim > 0:   # shelf_level: both wrist turns of a level pinch
        cands = [x for r in cands for x in ((r[:5] + (dict(r[5], fsign=1.0),), r[:5] + (dict(r[5], fsign=-1.0),)) if r[5].get("level") else (r,))]
    for cost0, kind, pad, f, a, rec in cands:
        if time.perf_counter() > st.get("deadline", np.inf):
            rej["budget"] = 1; break
        qg, Rg, M, turn = pose(pad, f, a, rec.get("fsign"))
        cost = cost0 + c.shelf_w_turn * np.degrees(turn)
        if rec.get("level"):                                             # shelf_level: level pinch (shelf_level.py)
            st["level"] = True; st["ins"] = tuple(c.shelf_level_ins)
        elif st.get("level"):
            st["level"] = False; st["ins"] = None
        r_ = check(qg, M)
        if r_ is not None:
            rej["grasp_" + r_] = rej.get("grasp_" + r_, 0) + 1
            if r_ in ("hand", "fingers"):
                kb = (kind, rec.get("roll"))
                if kb not in best_by or min(st["last"][0], st["last"][2]) > best_by[kb][0]:
                    best_by[kb] = (min(st["last"][0], st["last"][2]), st["last"], {k: v for k, v in rec.items() if k != "roll"})
            continue
        ok_line, why = entry(qg, M, a)
        for k_, v_ in why.items():
            rej[k_] = rej.get(k_, 0) + v_
        if ok_line is None:
            continue
        L, pre, near, ent = ok_line
        if check(qg, M, fine=True) is not None:
            rej["grasp_fine"] = rej.get("grasp_fine", 0) + 1; continue
        ex = _exit_path(replace(c, shelf_exit_lifts=c.shelf_level_exit_lifts) if rec.get("level") else c,   # level pinch: lifted first
                        B_held, qg, pre, near, a, M, H_c, obs, sup, clr)
        if ex is None and rec.get("handle") and getattr(c, "mw_take_handle", False):   # mw_take_handle: lift, then level out
            from .microwave_take import level_exit
            ex = level_exit(c, B_held, qg, a, M, H_c, obs, sup, clr)
        if ex is None and c.shelf_need_exit:                             # no checked way out with the object: next candidate
            rej["exit"] = rej.get("exit", 0) + 1; continue
        d2 = __import__("mujoco").MjData(m_); d2.qpos[:] = d_.qpos
        ik = max(solve(m_, d2, q_, Rg) for q_ in (pre, qg))
        if rec.get("level") and c.shelf_level_jlim > 0:                  # level pinch: the wrist not at a joint limit at the grasp (a
            from ...common.arm import ARM_JOINTS                         # wound-up joint 7 leaves the hand 4 cm off its path)
            import mujoco as _mj
            jl = [_mj.mj_name2id(m_, _mj.mjtObj.mjOBJ_JOINT, n_) for n_ in ARM_JOINTS]
            qv = d2.qpos[[m_.jnt_qposadr[j] for j in jl]]
            jm = float(np.min(np.minimum(qv - m_.jnt_range[jl, 0], m_.jnt_range[jl, 1] - qv)))
            if jm < c.shelf_level_jlim:
                rej["jlim"] = rej.get("jlim", 0) + 1; continue
            rec = dict(rec, jlim_rad=round(jm, 2))
        rec = dict(rec, exit=None if ex is None else ex[1], kind=kind, in_mm=round(1000 * L), entry=ent, turn_deg=round(float(np.degrees(turn)), 1), cost=round(float(cost), 1), ik_mm=round(1000 * ik, 2))
        if ik > c.shelf_ik_tol:
            rej["ik"] = rej.get("ik", 0) + 1; tried.append(rec); continue
        arm = min(arm_clearance(sim, q_, Rg, skip={key}, contacts=True)[0] for q_ in (pre, 0.5 * (pre + qg), qg))
        rec["arm_mm"] = round(1000 * arm, 1)
        if arm < c.shelf_arm_margin:
            rej["arm"] = rej.get("arm", 0) + 1; tried.append(rec); continue
        n_ok += 1
        if n_ok > c.shelf_tries:
            break
        v_in = c.shelf_level_v if rec.get("level") else c.shelf_v          # shelf_level: the level entry's speed
        D = linear(near, Rg, qg, Rg, v_in, prm.a_max)
        if float(np.linalg.norm(pre - near)) > 1e-4:                     # level slide in, then the short move along the approach axis
            D1 = linear(pre, Rg, near, Rg, v_in, prm.a_max)
            D, _ = blend([D1, D], [int(round(c.shelf_entry_blend * min(D1.T, D.T)))])
        apps = [("line", linear(p0, R0, pre, Rg, *axis_limits(prm, pre - p0), kind=prm.timing, w=prm.w_max))]
        for up in c.shelf_L_up:
            w_ = np.r_[pre[:2], max(float(p0[2]), float(pre[2])) + up]
            if float(w_[2] - pre[2]) > 0.01:
                L1 = linear(p0, R0, w_, Rg, *axis_limits(prm, w_ - p0), kind=prm.timing, w=prm.w_max)
                L2 = linear(w_, Rg, pre, Rg, *axis_limits(prm, pre - w_), kind=prm.timing)
                apps.append((f"L+{round(1000 * up)}", blend([L1, L2], [int(round(0.5 * min(L1.T, L2.T)))])[0]))
        found = None
        for app, A in apps:
            for fb in c.shelf_blend:
                J, starts = blend([A, D], [int(round(fb * min(A.T, D.T)))])
                gaps = _gaps(J.T, gap_open, 0.01, c.close_profile, c.close_rate)
                worst = (np.inf, None)
                for k in range(0, len(J.p), 2):
                    Mk = J.R[k] @ R0.T
                    W = np.vstack([J.p[k] + H_c @ Mk.T, J.p[k] + _finger_points(hand, float(gaps[k]), spacing=0.012) @ Mk.T])
                    dd = min(clr(W, st["obs_all"]), float(W[:, 2].min()) - sup)
                    if dd < worst[0]:
                        worst = (dd, k)
                    if dd < marg:
                        break
                if worst[0] >= marg:
                    found = (app, fb, J, starts, A); break
                rec.setdefault("join_rej", []).append(dict(app=app, f=fb, clear_mm=round(1000 * worst[0], 1), k=worst[1]))
            if found is not None:
                break
        if found is None:
            rej["joined"] = rej.get("joined", 0) + 1; tried.append(rec); continue
        app, fb, J, starts, A = found
        if rec.get("level") and c.shelf_level_arm_n > 0:                 # shelf_level: the arm's links along the whole joined
            ks = np.linspace(0, len(J.p) - 1, c.shelf_level_arm_n).astype(int)   # approach (a level reach passes low over the table)
            arm_p = min(arm_clearance(sim, J.p[k], J.R[k], skip={key}, contacts=True)[0] for k in ks)
            rec["arm_path_mm"] = round(1000 * arm_p, 1)
            if arm_p < c.shelf_arm_margin:
                rej["arm_path"] = rej.get("arm_path", 0) + 1; tried.append(rec); continue
        rec.update(approach=app, blend=fb)
        pert = tuple(getattr(prm, "grasp_perturb", ()) or ())
        if any(pert):                                                    # test only (robustness sweep, PlanParams.grasp_perturb):
            du, dw, dz, dyaw = (float(x) for x in pert)                  # the chosen grasp moved rigidly about the pad point by
            fw = np.asarray(f, float); tw = np.cross(fw, a); tw /= max(float(np.linalg.norm(tw)), 1e-9)   # (du along the finger axis, dw
            Ry = rodrigues(np.array([0.0, 0.0, np.radians(dyaw)]))     # across it and the approach, dz up) and turned dyaw about
            d_ = du * fw + dw * tw + np.array([0.0, 0.0, dz])           # the vertical, without any check (an unmodelled pose error)
            T_ = lambda x: pad + Ry @ (np.asarray(x, float) - pad) + d_
            qg, pre, near = T_(qg), T_(pre), T_(near); Rg = Ry @ Rg
            if ex is not None:
                ex = ([T_(w) for w in ex[0]], ex[1])
            D = linear(near, Rg, qg, Rg, v_in, prm.a_max)
            if float(np.linalg.norm(pre - near)) > 1e-4:
                D1 = linear(pre, Rg, near, Rg, v_in, prm.a_max)
                D, _ = blend([D1, D], [int(round(c.shelf_entry_blend * min(D1.T, D.T)))])
            A = linear(p0, R0, pre, Rg, *axis_limits(prm, pre - p0), kind=prm.timing, w=prm.w_max)
            if app.startswith("L"):
                w_ = np.r_[pre[:2], max(float(p0[2]), float(pre[2])) + c.shelf_L_up[0]]
                L1 = linear(p0, R0, w_, Rg, *axis_limits(prm, w_ - p0), kind=prm.timing, w=prm.w_max)
                L2 = linear(w_, Rg, pre, Rg, *axis_limits(prm, pre - w_), kind=prm.timing)
                A = blend([L1, L2], [int(round(0.5 * min(L1.T, L2.T)))])[0]
            J, starts = blend([A, D], [int(round(fb * min(A.T, D.T)))])
            rec["perturb"] = [du, dw, dz, dyaw]
        g = Grasp(target=key, xy=qg[:2].copy(), z=float(qg[2]), z_pre=float(pre[2]), finger_axis=np.r_[f[:2], 0.0],
                  width=0.01 if kind == "rim_side" else float(rec.get("width_mm", 10)) / 1000.0, contact_width=0.01 if kind == "rim_side" else float(rec.get("width_mm", 10)) / 1000.0,
                  height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=0.0,
                  bounds=dict(kind=kind, feasible=True, pre=pre.tolist(), **{k: v for k, v in rec.items() if k != "kind"},
                              relevel=st.get("relevel") if kind == "rim_side" else None, exit_path=None if ex is None else [w.tolist() for w in ex[0]]))
        n = A.T + 1
        plan = Plan(p=J.p, R=J.R, T_h=A.T, T=len(J.p) - 1, stages=[(0, A.T, float(pre[2] - p0[2])), (int(starts[1]), int(D.T), float(qg[2] - pre[2]))],
                    grasp=g, profile=dict(t=np.arange(n, dtype=float), s=np.linalg.norm(A.p[:, :2] - p0[:2], axis=1), xy=A.p[:, :2],
                                          req=np.full(n, np.nan), ground=np.full(n, np.nan), binding=[""] * n),
                    checks=dict(approach=app, side=True, T_down=D.T, starts=starts))
        return plan, dict(rec, candidates=len(cands), rejected=rej)
    return None, dict(best_by_roll={str(k): v[1:] for k, v in best_by.items()}, rejected=rej, tried=tried[:6])


# ---------------------------------------------------------------------------------------------------------------------------
# Place through a side opening (insert grasp kind 'rim_side'; insert ctrl.shelf_place, off by default)
# The mirror of plan_side: the same side grasp, chosen so that it is admissible both where the object stands now and at a
# set-down pose just inside the compartment's open side. At the goal the pick's checked exit (_exit_path: back along the
# entry, then level out of the opening) is the way in with the object (reversed), and the pick's entry (hand only) is the way
# out after the release. The grasp's hand-object relation of a round rim object is fixed by (roll, tilt, depth, gap): any
# rim angle gives the same one turned about the object's axis.

def _goal_poses(c, E, B, origin):
    """[(translation, record)] moving the target so that its origin is `shelf_place_depths` inside the region's open side
    (laterally centred and +-shelf_place_lat), its bottom shelf_place_floor over the interior's floor."""
    out = np.asarray(E.out, float); lat = np.array([-out[1], out[0], 0.0])
    lo_w = E.to_world(np.where(np.arange(3) == 2, E.lo, 0.0))[2]          # interior floor (world z)
    reg_lo = E.pos + E.mat @ E.region_lo; reg_hi = E.pos + E.mat @ E.region_hi
    lo_r, hi_r = np.minimum(reg_lo, reg_hi), np.maximum(reg_lo, reg_hi)
    face = float(np.max((np.c_[lo_r, hi_r].T - E.pos) @ out))            # the region's open side, along `out` from its centre
    rows = []
    for d in c.shelf_place_depths:
        for s in c.shelf_place_lat:
            g = E.pos + (face - d) * out + s * lat
            g[2] = float(lo_w) + c.shelf_place_floor + (origin[2] - float(B.lo[2]))
            if np.all(g[:2] >= lo_r[:2] - 1e-9) and np.all(g[:2] <= hi_r[:2] + 1e-9) and lo_r[2] - 1e-9 <= g[2] <= hi_r[2] + 1e-9:
                rows.append((g - origin, dict(depth_in_mm=round(1000 * d), lat_mm=round(1000 * s))))
    return rows


def plan_place_side(ctx, key: str, dest: str, prm, c):
    """(Plan, info) or (None, info). Plan: the approach to the grasp where the object stands; plan.grasp.bounds['place']: the
    goal pose, its way in (waypoints, object held) and its way out (hand only), for skills.shelf_place.ShelfPlace."""
    from ..insert.enclosure import find_enclosure
    import mujoco
    t0 = time.perf_counter()
    ctx.preshape = None
    sim = ctx.env.sim; sc = ctx.scene
    boxes = S.tables_as_support(S.split_large(sc, keep={key}, max_extent=0.0))
    B = boxes.bodies[key]
    try:
        E = find_enclosure(ctx.env, sc, dest)
    except NotImplementedError as e:
        return None, dict(reason=f"no enclosure: {e}")
    m, d = S._raw(sim)
    origin = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)].copy()
    hand = S.refine_fingers(S.refine_hand(sc, sim), sim)
    R0 = quat_xyzw_to_mat(sc.site_quat)
    H_fine = hand_mesh_points(sim, hand)
    goals = _goal_poses(c, E, B, origin)
    info = dict(goals=len(goals), enclosure=dict(out=np.round(E.out, 3).tolist()))
    if not goals:
        return None, dict(info, reason="no goal pose in the region")
    shapes = [None]
    if getattr(c, "stacked_preshape", False):
        from .stacked import preshape_options
        shapes = [o for o in sorted(preshape_options(float(hand.pad_gap)), key=lambda o: abs(o[2] - c.shelf_place_gap_pref))
                  if o[1] > 0 and o[2] >= float(getattr(c, "stacked_preshape_min_gap", 0.0))] + shapes   # the preferred opening first
    budget = c.shelf_place_budget_s
    tried = []
    for shape in shapes:
        gap = None if shape is None else shape[2]
        # goal side: every (roll, tilt, depth) with a pose, a way in (object held) and a way out (hand only) at some goal pose
        ok_goal = {}
        for dv, grec in goals:
            if time.perf_counter() - t0 > budget or len(ok_goal) >= c.shelf_place_goal_keys:
                break                                                    # enough grasps with a goal: the shallowest goals first
            B2 = replace(B, corners=B.corners + dv, lo=B.lo + dv, hi=B.hi + dv)
            b2 = replace(boxes, bodies={**boxes.bodies, key: B2})
            if posed.clearance(np.vstack([B2.corners, 0.5 * (B2.corners[:-1] + B2.corners[1:])]), posed.obstacles(b2, skip={key}))[0] < c.shelf_place_obj_clear:
                continue                                                 # the object itself does not fit there
            Pg = prepare(b2, hand, R0, H_fine, key, c, None, gap=gap); Pg["st"]["margin"] = c.shelf_margin_min
            for cost, kind, pad, f, a, rec in Pg["cands"]:
                k_ = _pkey(rec)
                if k_ in ok_goal and ok_goal[k_][0] <= cost:
                    continue
                q, Rg, M, turn = Pg["pose"](pad, f, a)
                if Pg["check"](q, M) is not None:
                    continue
                res, _ = Pg["entry"](q, M, a)
                if res is None:
                    continue
                L, pre, near, ent = res
                ex = _exit_path(c, B2, q, pre, near, a, M, Pg["H_c"], Pg["obs"], Pg["sup"], Pg["clr"])
                if ex is None:
                    continue
                ok_goal[k_] = (cost, dict(q=q, R=Rg, pre=pre, near=near, way_in=[w for w in ex[0]][::-1], dv=dv, goal=grec,
                                          rim_deg=rec.get("rim_deg"), entry=ent, exit=ex[1]))
        if not ok_goal:
            tried.append(dict(gap_mm=None if gap is None else round(1000 * gap, 1), goal="none")); continue
        # source side: the ordinary side-grasp search restricted to those (roll, tilt, depth)
        P = prepare(boxes, hand, R0, H_fine, key, replace(c, shelf_level_open=True) if getattr(c, "shelf_level", False) else c, None, gap=gap)
        cands = [r for r in P["cands"] if _pkey(r[5]) in ok_goal]       # (the level pinch also where nothing is over it)
        cands.sort(key=lambda r: r[0] + ok_goal[_pkey(r[5])][0])
        st = P["st"]; st["obs_all"] = P["obs_all"]; st["deadline"] = t0 + budget
        for marg in (c.shelf_margin, c.shelf_margin_min):
            plan, inf2 = _search(ctx, c, prm, sim, sc, key, B, cands, P["pose"], P["check"], P["entry"], st, marg, hand, P["gap_open"],
                                 P["H_c"], R0, P["obs"], P["sup"], P["clr"])
            if plan is None:
                continue
            g = plan.grasp; k_ = _pkey(g.bounds)
            G = ok_goal[k_][1]
            # the held object relative to the hand at the source grasp, carried to the goal's hand pose
            qs = plan.p[-1]; Rs = plan.R[-1]
            held = np.vstack([B.corners, 0.5 * (B.corners[:-1] + B.corners[1:])])
            loc = (held - qs) @ Rs                                        # hand-frame coordinates (rows)
            src_out = [np.asarray(w, float) for w in (g.bounds.get("exit_path") or [])] or [qs + np.r_[0.0, 0.0, 0.05]]
            tr = _transfer(c, src_out[-1], Rs, G["way_in"][0], G["R"], loc, H_fine, R0, P["obs_all"], P["sup"])
            if tr is None:
                inf2 = dict(inf2, reason="no transfer"); continue
            g.bounds["place"] = dict(q=G["q"].tolist(), R=np.asarray(G["R"]).tolist(), way_in=[np.asarray(w).tolist() for w in G["way_in"]],
                                     way_out=[G["near"].tolist(), G["pre"].tolist()], transfer=[w.tolist() for w in tr[0]],
                                     src_out=[w.tolist() for w in src_out], goal=G["goal"], rim_deg=G["rim_deg"], exit=G["exit"],
                                     entry=G["entry"], transfer_z=tr[1])
            if shape is not None:
                ctx.preshape = dict(cmd=float(shape[0]), steps=int(shape[1]), gap=float(shape[2]), k0=None)
                g.bounds["preshape_gap_mm"] = round(1000 * shape[2], 1)
            return plan, dict(info, **inf2, goal=G["goal"], goal_keys=len(ok_goal), margin_mm=round(1000 * marg, 1),
                              gap_mm=round(1000 * P["gap_open"], 1), t_plan_s=round(time.perf_counter() - t0, 1))
        tried.append(dict(gap_mm=None if gap is None else round(1000 * gap, 1), goal_keys=len(ok_goal), source=inf2.get("rejected")))
    return None, dict(info, reason="no side grasp admissible at both ends", tried=tried, t_plan_s=round(time.perf_counter() - t0, 1))


def _pkey(rec):
    """The grasp kind both ends of a place must share: (roll, tilt, depth) of a rim pinch; shelf_level: + the level pinch's
    (pad height rank, near-front) - absent keys are None, so a rim pinch's key is unaffected."""
    return (rec.get("roll"), rec.get("tilt"), rec.get("depth_mm"), rec.get("level"), rec.get("frac_k"), rec.get("near"))


def _transfer(c, p_a, R_a, p_b, R_b, loc, H, R0, obs, sup):
    """([waypoints], cruise z) or None: from (p_a, R_a) up to a cruise height, over, down to (p_b, R_b), the hand turning on the
    way; the hand (mesh points) and the held object (loc: hand-frame points) keep shelf_exit_margin from every other body and
    the support at every ~1 cm (the orientation interpolated as the path will be)."""
    from ...common.paths import slerp
    Hc = _thin(H, 400); Lc = _thin(loc, 200)
    for up in c.shelf_place_cruise:
        zc = max(float(p_a[2]), float(p_b[2])) + up
        W = [p_a, np.r_[p_a[:2], zc], np.r_[p_b[:2], zc], p_b]
        Ls = np.cumsum([0.0] + [float(np.linalg.norm(W[i + 1] - W[i])) for i in range(3)]); tot = Ls[-1]
        good = True
        for s in np.linspace(0.0, tot, max(3, int(tot / 0.01) + 1)):
            i = min(int(np.searchsorted(Ls, s, side="right")) - 1, 2)
            q = W[i] + (W[i + 1] - W[i]) * ((s - Ls[i]) / max(Ls[i + 1] - Ls[i], 1e-9))
            R = R_a if i == 0 else (R_b if i == 2 else slerp(R_a, R_b, np.array([(s - Ls[1]) / max(Ls[2] - Ls[1], 1e-9)]))[0])
            Hp = q + Hc @ (R @ R0.T).T; Op = q + Lc @ R.T
            if (posed.clearance(Op, obs)[0] < c.shelf_exit_margin or float(Op[:, 2].min()) - sup < c.shelf_exit_margin
                    or posed.clearance(Hp, obs)[0] < c.shelf_exit_margin):
                good = False; break
        if good:
            return W[1:], round(zc, 3)
    return None

