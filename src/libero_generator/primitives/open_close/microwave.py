"""Grasp-open option: open a hinged door by grasping its handle bar (open_close mode 'open_door_grasp', CtrlParams
mw_grasp_open, default off).

The hand points into the door with the open fingers straddling the vertical bar, moves straight in from a pre-contact
pose, closes, follows the door rigidly to the open threshold + mw_open_over, opens and backs out along the door's normal.
"""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.rotation import log_rot, rodrigues
from . import motions as M
from .articulation import door_handle, sweep_room


def bar_box(env, J):
    """World corners of the handle's bar: the handle geom (not the panel) with the largest vertical extent; and the free z
    section between the bar's standoffs (the other handle geoms)."""
    m, d = S._raw(env.sim)
    H = door_handle(env, J)
    boxes = {g: S.geom_world_box(m, d, g) for g in J.geoms}
    panel = max(boxes, key=lambda g: float(np.ptp((boxes[g][:, :2] - H.anchor[:2]) @ H.radial[:2])))
    hand = [g for g in boxes if g != panel]
    bar = max(hand, key=lambda g: float(np.ptp(boxes[g][:, 2])))
    B = boxes[bar]; z0, z1 = float(B[:, 2].min()), float(B[:, 2].max())
    for g in hand:                                                     # standoffs: shrink the free section
        if g == bar:
            continue
        zz = boxes[g][:, 2]
        if zz.max() - z0 < 0.5 * (z1 - z0):
            z0 = max(z0, float(zz.max()))
        else:
            z1 = min(z1, float(zz.min()))
    return H, B, (z0, z1)


def _pinch_R(R0, fa0, a_w, f_w, signs=(1.0, -1.0)):
    """Site orientation whose approach axis (site z) is a_w and whose finger axis is +-f_w (the smaller turn from R0)."""
    f_loc = R0.T @ np.r_[fa0, 0.0]
    best = None
    for sg in signs:
        f = sg * f_w
        A = np.stack([a_w, f, np.cross(a_w, f)], 1)
        loc = np.stack([np.array([0.0, 0.0, 1.0]), f_loc, np.cross([0.0, 0.0, 1.0], f_loc)], 1)
        Rt = A @ np.linalg.inv(loc)
        ang = float(np.linalg.norm(log_rot(Rt @ R0.T)))
        if best is None or ang < best[0]:
            best = (ang, Rt, sg)
    return best


def grasp_open_plan(pol, J, p0, R0, fa0, prm):
    """(pre-contact (p, R), contact path, move path) of open_door_grasp; records pol.info['door_grasp'] and pol.mw_k_rel (steps
    of the move path at which the release starts)."""
    c = pol.ctrl
    room, who = sweep_room(pol.env, J, J.open_target)                  # the door's own sweep to the threshold: an object in it is
    pol.info.update(door_sweep=dict(room_mm=round(1000 * room, 1) if np.isfinite(room) else None, body=who))   # pushed whatever the
    if c.mw_sweep_min > -1.0 and room < c.mw_sweep_min:                # robot does (e.g. a mug at the table centre)
        from ...common.infeasible import PlanningInfeasible
        raise PlanningInfeasible(f"open_close: the door's sweep to the open threshold reaches {who} ({1000 * room:.1f} mm)",
                                 dict(primitive="open_close", check="door_sweep", body=who, room_mm=round(1000 * room, 1), needs_skill="layout"))
    over = c.mw_open_over                                              # beyond the threshold only as far as the sweep stays free
    if c.mw_sweep_min > -1.0:
        for o_ in sorted({c.mw_open_over, *[x for x in (0.3, 0.15, 0.08) if x < c.mw_open_over]}, reverse=True):
            over = o_
            if sweep_room(pol.env, J, J.open_target + J.open_sign * o_)[0] >= c.mw_sweep_min:
                break
        pol.info["door_sweep"]["over"] = over
    H, B, (zf0, zf1) = bar_box(pol.env, J)
    a = H.anchor; rad, tg = H.radial, H.tang_open
    pz = np.radians(c.mw_open_pitch)                                   # approach axis: into the door, pitched down (the hand's back
    a_w = np.cos(pz) * -tg + np.sin(pz) * np.array([0.0, 0.0, -1.0])   # end rises over what stands in front of the door)
    ang, Rp, sg = _pinch_R(R0, fa0, a_w, rad, (1.0, -1.0) if c.mw_open_finger_sign == 0 else (float(c.mw_open_finger_sign),))
    pad = pol.scene.pad_center_dz
    r_mid = 0.5 * float(((B - a) @ rad).min() + ((B - a) @ rad).max())
    t_lo, t_hi = float(((B - a) @ tg).min()), float(((B - a) @ tg).max())
    t_c = 0.5 * (t_lo + t_hi) - c.mw_open_depth                        # pad centre depth (toward the panel by mw_open_depth)
    z_c = 0.5 * (zf0 + zf1)
    c0 = np.r_[a[:2] + rad[:2] * r_mid + tg[:2] * t_c, z_c]            # pad centre on the bar (door-fixed point)
    w3 = c0 - a_w * pad                                                # site
    w1 = w3 - a_w * c.mw_open_clear
    a_mv = prm.a_max * float(getattr(c, "mw_open_a_scale", 1.0) or 1.0)   # the contact and home moves' acceleration
    contact = M.linear(w1, Rp, w3, Rp, c.mw_open_v_contact, a_mv)
    hold = M.Path(np.repeat(w3[None], c.mw_open_hold + 1, 0), np.repeat(Rp[None], c.mw_open_hold + 1, 0), {})
    dtheta = J.open_sign * (abs(J.q - J.open_target) + over)
    ax_u = J.axis / np.linalg.norm(J.axis)
    arc = M.follow(c0, w3 - c0, Rp, a, ax_u, dtheta, 1.0, c.mw_open_w, c.mw_open_w * c.mw_open_accel)
    pe, Re = arc.p[-1], arc.R[-1]
    rel = M.Path(np.repeat(pe[None], c.mw_open_release + 1, 0), np.repeat(Re[None], c.mw_open_release + 1, 0), {})
    n_end = rodrigues(ax_u * dtheta) @ tg                              # the door's outer normal at the end
    if c.mw_open_home:                                                 # back out off the bar and up over the door's top in one move,
        z_top = H.panel_z[1] + c.mw_home_up                            # then to a pose in front of the opening turned back to the
        up = np.r_[(pe + n_end * c.mw_open_back)[:2], max(float(pe[2]), z_top)]   # grasp's start orientation (the wrist unwound)
        tgt = np.r_[a[:2] + rad[:2] * c.mw_home_radial + tg[:2] * c.mw_home_out, max(z_top, z_c + c.mw_home_dz)]
        if getattr(c, "mw_home_low", False):                           # mw_home_low: that pose at the bar's grip height + mw_home_dz
            tgt[2] = z_c + c.mw_home_dz                                # (in front of the opening, where the take-out's entry starts)
        L1 = M.linear(pe, Re, up, Re, c.mw_home_v, a_mv, w=c.mw_home_w)
        R_home = Rp
        if getattr(c, "mw_home_face", False):                          # mw_home_face: turned to face the opening level (approach
            a_l = -np.r_[tg[:2], 0.0] / max(float(np.linalg.norm(tg[:2])), 1e-9)   # into it, fingers along the door), the
            R_home = _pinch_R(R0, fa0, a_l, rad, (sg,))[1]               # orientation a handle-out take starts from (less turning)
        if getattr(c, "mw_home_low", False) and tgt[2] < up[2] - 0.02:   # mw_home_low: over the door at the rise's height, then
            hi = np.r_[tgt[:2], up[2]]                                   # down in front of the opening (a diagonal crosses the door)
            L2 = M.linear(up, Re, hi, R_home, c.mw_home_v, a_mv, w=c.mw_home_w)
            L3 = M.linear(hi, R_home, tgt, R_home, c.mw_home_v, a_mv, w=c.mw_home_w)
            J2, _ = M.blend([L1, L2, L3], [int(round(c.mw_home_blend * min(L1.T, L2.T))), int(round(c.mw_home_blend * min(L2.T, L3.T)))])
        else:
            L2 = M.linear(up, Re, tgt, R_home, c.mw_home_v, a_mv, w=c.mw_home_w)
            J2, _ = M.blend([L1, L2], [int(round(c.mw_home_blend * min(L1.T, L2.T)))])
        back = J2
        pol.mw_keep_tilt = True                                        # (a sequence keeps that orientation: no levelling after it)
    else:
        back = M.linear(pe, Re, pe + n_end * c.mw_open_back + np.array([0.0, 0.0, c.mw_open_back_rise]), Re, c.mw_open_v_back, prm.a_max)
        if getattr(c, "mw_back_keep_tilt", False):                     # mw_back_keep_tilt: the next step (the take-out) plans its own
            pol.mw_keep_tilt = True                                    # way over the door from here (no levelling in between)
    parts_m = [arc, rel, back]
    move = M.concat(*parts_m)
    pol.mw_k_rel = arc.T                                               # within the move path
    # records: clearance of the open hand on the way in (scene without the door), and of the closed hand along the arc in the door's
    # frame against the panel (the bar is the contact)
    hand = S.refine_fingers(S.refine_hand(pol.scene, pol.env.sim), pol.env.sim)
    parts_o = posed.part_points(hand, closed=False)
    split = S.tables_as_support(S.split_large(pol.scene, max_extent=0.0)); ob_all = posed.obstacles(split)
    keep = [i for i, k in enumerate(ob_all[3]) if not (set(split.bodies[k].geoms) & set(J.geoms))]
    ob_nd = (ob_all[0][keep], ob_all[1][keep], ob_all[2][keep], [ob_all[3][i] for i in keep])
    clr_in, where_in = posed.path_clearance(contact.p, contact.R, R0, parts_o, ob_nd)
    clr_pre, where_pre = posed.path_clearance(w1[None], Rp[None], R0, parts_o, ob_all)
    ob_p = (H.panel_corners.mean(0)[None], *[np.asarray(x)[None] for x in posed.obb(H.panel_corners)[1:]], ["panel"])
    clr_p, where_p = posed.path_clearance(w3[None], Rp[None], R0, parts_o, ob_p)
    home_clr = None
    if c.mw_open_home:                                                 # the move after the release against the OPENED door (its boxes
                                                                       # turned by dtheta about the hinge): crossing it pushes it shut
        m_, d_ = S._raw(pol.env.sim); Rt = rodrigues(ax_u * dtheta)
        C_ = [a + (S.geom_world_box(m_, d_, g) - a) @ Rt.T for g in J.geoms]
        ob_d = tuple(np.array(x) for x in zip(*[posed.obb(cc) for cc in C_])) + ([f"door~{i}" for i in range(len(C_))],)
        kk = arc.T + rel.T + 4                                         # (the first steps: the fingers still around the bar)
        home_clr, home_at = posed.path_clearance(move.p[kk:], move.R[kk:], R0, parts_o, ob_d, every=2)
        home_clr = round(1000 * home_clr, 1)
    pol.info.update(door_grasp=dict(home_clear_mm=home_clr, rot_deg=round(float(np.degrees(ang)), 1), finger_sign=sg, bar_z=[round(zf0, 3), round(zf1, 3)],
                                    c0=np.round(c0, 4).tolist(), dtheta=round(float(dtheta), 3), arc_T=arc.T,
                                    r_mm=round(1000 * float(np.linalg.norm((c0 - a)[:2])), 1),
                                    in_clear_mm=round(1000 * clr_in, 1), in_at=where_in, pre_clear_mm=round(1000 * clr_pre, 1), pre_at=where_pre, panel_clear_mm=round(1000 * clr_p, 1), panel_at=where_p))
    return (w1, Rp), M.concat(contact, hold), move
