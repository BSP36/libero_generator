"""Rim grasp under an overhang (pick_and_place): the object stands partly under something higher up, so the height-profile
model finds no grasp although the hand fits under the overhang.

The rim grasp of common.grasp_rim is checked in 3-D (common.posed) against every other body's oriented boxes (`margin`).
Approach: the ordinary plan to a pre-pose `slide` beside the grasp along the rim's tangent and `rise` above it, down to
the grasp height and a level slide into the grasp. After the grasp the slide in reverse takes the object out."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import Grasp, Plan, plan_grasp
from ...common.grasp_rim import rim_points, wall_radius
from ...common.paths import Path, blend, linear
from ...common.profile import required_z
from ...common.rotation import rodrigues, wrap


def plan_under(boxes: S.Scene, hand: S.Scene, key: str, prm, c, var, R0, sim=None):
    """(Plan, info) or (None, info). boxes: planning scene (split, tables as support); hand: refined gripper
    scene at the snapshot (vertical hand, orientation R0)."""
    B = boxes.bodies[key] if key in boxes.bodies else None
    if B is None:
        return None, dict(reason="target not a single body")
    top = float(B.hi[2])
    ang, rad, centre, handles = rim_points(B, top)
    if len(ang) < 6:
        return None, dict(reason="no rim")
    palm = min((p.z_lo for p in boxes.gripper if not p.finger), default=0.06)
    z0 = z = float(max(top + c.rim_palm_clear - palm, top - c.rim_depth - boxes.pad_center_dz, boxes.support_z + prm.floor_clear - boxes.tip_dz))
    obs_ = posed.obstacles(boxes, skip={key})
    pts = np.vstack([q for _, q in posed.part_points(hand, closed=False, spacing=0.006)])
    tips = [q for q in hand.gripper if q.finger and ("tip" in q.name or "pad" in q.name)] or [q for q in hand.gripper if q.finger]
    fin = (0.5 * hand.pad_gap, max(q.eu for q in tips), max(q.ew for q in tips))   # each finger: g/2 <= |u| <= eu, |w| <= ew
    Rm = float(np.median(rad)); th = np.radians(np.arange(0.0, 360.0, 1.0))
    ring = centre + Rm * np.c_[np.cos(th), np.sin(th)]                   # the rim (wall mid-line at its top)
    need_r = c.under_wall_half + c.under_rim_margin
    pts_c = np.vstack([q for _, q in posed.part_points(hand, closed=False, spacing=0.015)])

    def reach(pre, u, d, Rz):
        """The descent onto the pre-pose is free: the posed gripper along the vertical above it ("posed"; the height profile
        takes the drawer as a column to the floor) or the profile."""
        if c.under_reach == "posed":
            return min(posed.clearance(pre + np.r_[0.0, 0.0, h] + pts_c @ Rz.T, obs_)[0]
                       for h in np.arange(0.0, c.under_reach_h + 1e-9, 0.02)) >= c.under_margin
        probe = Grasp(target=key, xy=pre[:2], z=float(pre[2]), z_pre=float(pre[2]), finger_axis=np.r_[u, 0.0], width=0.0,
                      height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d)
        return required_z(boxes, probe, pre[:2], u, replace(prm, palm_clear=c.rim_palm_clear))[0] <= pre[2] + 1e-6
    fa0 = hand.finger_axis[:2]; a0 = float(np.arctan2(fa0[1], fa0[0]))
    rows = []; best_g = (-1.0, None); best_s = (-1.0, None); best_r = (-1.0, None)
    from collections import Counter
    dips = []; rim_fallback = False
    rej = Counter()                                                      # rejections by (check, slide mm, chord factor)
    for deg in range(0, 360, 5):
        th = np.radians(deg); u = np.array([np.cos(th), np.sin(th)])
        if len(handles) and np.min(np.abs(wrap(handles - th))) < np.radians(35):
            continue
        near = np.abs(wrap(ang - th)) < np.radians(25)
        if not near.any():
            continue
        r_w = wall_radius(B, centre, u, z0 + boxes.pad_center_dz, top)
        r = r_w if r_w is not None and abs(r_w - float(np.median(rad[near]))) < 0.01 else float(np.median(rad[near]))
        d = float(wrap(th - a0)); d = (d + np.pi / 2) % np.pi - np.pi / 2           # finger axis half-turn symmetric
        Rz = rodrigues([0.0, 0.0, d])
        for out, dz in [(o, h) for h in c.under_dzs for o in c.under_outs]:   # the site outward of the wall (the inner finger meets
            xy = centre + (r + out) * u                                  # it first and draws the bowl out):
            z = z0 + dz                                                  # room for the wrist beside the drawer (arm_clearance below);
            clr, jb = posed.clearance(np.r_[xy, z] + pts @ Rz.T, obs_)   # higher: the fingers over a low neighbour
            if clr > best_g[0]:
                best_g = (clr, (deg, round(1000 * out), obs_[3][jb]))
            if clr < c.under_margin:
                continue
            t = np.array([-u[1], u[0]])
            dirs = [t, -t, -u, (t - u) / np.sqrt(2), (-t - u) / np.sqrt(2)]   # slide in along the tangent (either way), along the
            for v in dirs[: c.under_dirs]:                               # finger axis from outside, or between: beyond ~32 mm of
                # tangent the rim's curve passes under a finger, while along the finger axis the wall stays between the fingers
                # for ~30 mm
                for slide in c.under_slides:
                    pre = np.r_[xy - slide * v, z + c.under_rise]
                    low = np.r_[pre[:2], z]
                    rc = _rim_clear(ring, fin, u, [low[:2] + f * (xy - low[:2]) for f in np.linspace(0.0, 1.0, 10)])
                    if rc < need_r:                                      # a finger would come down onto the rim:
                        best_r = max(best_r, (rc, (deg, slide, round(1000 * out)))); rej[f"rim {round(1000 * slide)}"] += 1
                        dips.append((abs(np.degrees(d)) + 1000 * float(np.linalg.norm(pre[:2] - boxes.site_pos[:2])) * 0.05 + 1000 * slide * 0.5
                                     + 1000 * out * c.under_out_w + 1000 * dz * c.under_dz_w, deg, xy, u, d, Rz, pre, slide, v, clr, out, z))
                        continue                                         # a fallback, tried last
                    if not reach(pre, u, d, Rz):
                        rej[f"reach {round(1000 * slide)}"] += 1
                        continue                                         # the pre-pose must be reachable from above
                    P = np.vstack([linear(pre, Rz @ R0, low, Rz @ R0, c.under_v, prm.a_max).p, linear(low, Rz @ R0, np.r_[xy, z], Rz @ R0, c.under_v, prm.a_max).p])
                    pc = min(posed.clearance(q + pts @ Rz.T, obs_)[0] for q in P)
                    if pc > best_s[0]:
                        best_s = (pc, (deg, slide, np.round(v, 2).tolist()))
                    if pc < c.under_margin:
                        rej[f"slide {round(1000 * slide)}"] += 1
                        continue
                    cost = (abs(np.degrees(d)) + 1000 * float(np.linalg.norm(pre[:2] - boxes.site_pos[:2])) * 0.05 + 1000 * slide * 0.5
                            + 1000 * out * c.under_out_w + 1000 * dz * c.under_dz_w)
                    rows.append((cost, deg, xy, u, d, pre, slide, v, clr, pc, out, z, low))
                    break
    if not rows and dips:                                                # no clean straddle anywhere (some G-04 scenes: every pre-pose
        dips.sort(key=lambda q: q[0])                                    # within ~30 mm of the grasp is under the drawer): the cheapest
        for cost, deg, xy, u, d, Rz, pre, slide, v, clr, out, z in dips:   # reachable one, a finger touching the rim
            rd = _over_rim(ring, fin, u, pre, xy, need_r) if c.under_down_step else 0.0
            if rd > 0.0:                                                 # a finger passes over the rim on the slide in:
                for s2 in np.arange(slide - c.under_down_step, min(c.under_slides) - 1e-9, -c.under_down_step):   # the shorter
                    pre2 = np.r_[xy - s2 * v, z + c.under_rise]          # reachable slide with the least of it
                    r2 = _over_rim(ring, fin, u, pre2, xy, need_r)
                    if r2 < rd - 1e-4 and reach(pre2, u, d, Rz):
                        cost -= 1000 * (slide - s2) * 0.5; pre, slide, rd = pre2, float(s2), r2
            if not reach(pre, u, d, Rz):
                continue
            low = np.r_[pre[:2], z]
            P = np.vstack([linear(pre, Rz @ R0, low, Rz @ R0, c.under_v, prm.a_max).p, linear(low, Rz @ R0, np.r_[xy, z], Rz @ R0, c.under_v, prm.a_max).p])
            pc = min(posed.clearance(q + pts @ Rz.T, obs_)[0] for q in P)
            if pc >= c.under_margin:
                rows.append((cost, deg, xy, u, d, pre, slide, v, clr, pc, out, z, low)); rim_fallback = True
                if len(rows) >= c.under_arm_tries:
                    break
    if not rows:
        return None, dict(reason="no admissible rim angle / slide", best_grasp_mm=round(1000 * best_g[0], 1), best_grasp=best_g[1],
                          best_slide_mm=round(1000 * best_s[0], 1), best_slide=best_s[1], best_rim_mm=round(1000 * best_r[0], 1),
                          best_rim=best_r[1], z=z0, finger_q=hand.finger_q, rejected=dict(rej))
    rows.sort(key=lambda q: q[0])
    arm = []
    if sim is not None and c.under_arm_margin is not None:               # the arm above the hand (wrist links) at the grasp and at the
        from ...common.arm import arm_clearance                          # bottom of the down move, from the arm's joints solved for
        for i, row in enumerate(rows[: c.under_arm_tries]):              # those poses (G-04: link6 meets the open drawer's side wall)
            _, deg_i, xy_i, _, d_i, pre_i, *_, z_i, low_i = row
            Rg_i = rodrigues([0.0, 0.0, d_i]) @ R0
            ca = min(arm_clearance(sim, q, Rg_i, skip={key}, contacts=c.under_arm_contacts)[0] for q in (np.r_[xy_i, z_i], low_i))
            arm.append((int(deg_i), round(1000 * row[10]), round(1000 * (z_i - z0)), round(1000 * row[6]), round(1000 * ca, 1)))
            if ca >= c.under_arm_margin:
                rows = [row]; break
        else:
            return None, dict(reason="arm (wrist) clearance", arm=arm, candidates=len(rows))
    cost, deg, xy, u, d, pre, slide, v, clr, pc, out, z, low = rows[0]
    g_pre = Grasp(target=key, xy=pre[:2], z=float(pre[2]), z_pre=float(pre[2]), finger_axis=np.r_[u, 0.0], width=0.0,
                  height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d)
    p1 = plan_grasp(boxes, key, replace(prm, palm_clear=c.rim_palm_clear), var, grasp=g_pre)
    Rg = p1.R[-1]
    down = linear(p1.p[-1], Rg, low, Rg, c.under_v, prm.a_max); s = linear(low, Rg, np.r_[xy, z], Rg, c.under_v, prm.a_max)
    P = np.vstack([p1.p, down.p[1:], s.p[1:]]); R = np.concatenate([p1.R, down.R[1:], s.R[1:]])
    starts = [0, p1.T, p1.T + down.T]; bl = None
    if c.under_blend:                                                    # join approach, down and slide (rest-to-rest otherwise)
        P, R, starts, bl = _blend(Path(p1.p, p1.R, {}), down, s, P, R, hand, R0, obs_, c)
    g = Grasp(target=key, xy=xy, z=z, z_pre=float(pre[2]), finger_axis=np.r_[u, 0.0], width=0.01, contact_width=0.01,
              height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d,
              bounds=dict(kind="rim_under", rim_deg=int(deg), out_mm=round(1000 * out, 1), feasible=True, grasp_clear_mm=round(1000 * clr, 1), slide_clear_mm=round(1000 * pc, 1),
                          slide=slide, slide_dir=v.tolist(), pre=pre.tolist()))
    plan = Plan(p=P, R=R, T_h=p1.T_h, T=len(P) - 1, stages=p1.stages, grasp=g, profile=p1.profile,
                checks=dict(p1.checks, under=True, T_down=down.T, T_slide=s.T, starts=starts))
    return plan, dict(rim_deg=int(deg), out_mm=round(1000 * out, 1), low_dz_mm=round(1000 * (float(low[2]) - z), 1), slide_dir=np.round(v, 3).tolist(), dz_mm=round(1000 * (z - z0), 1), slide=slide, pre=pre.tolist(), grasp_clear_mm=round(1000 * clr, 1), slide_clear_mm=round(1000 * pc, 1),
                      candidates=len(rows), blend=bl, arm=arm, rim_fallback=rim_fallback, rejected=dict(rej))


def _over_rim(ring, fin, u, pre, xy, need, n=41) -> float:
    """Length (m) of the slide from `pre` to `xy` along which a finger's footprint is within `need` of the rim."""
    f = np.linspace(0.0, 1.0, n); L = float(np.linalg.norm(xy[:2] - pre[:2]))
    return L / (n - 1) * sum(_rim_clear(ring, fin, u, [pre[:2] + t * (xy[:2] - pre[:2])]) < need for t in f)


def _rim_clear(ring, fin, u, sites) -> float:
    """Smallest distance from the rim's points to either finger's footprint (fingers along u; site positions `sites`,
    horizontal). The posed model and MuJoCo's distances cannot tell this: the bowl's collision pieces fill the inside of
    its wall."""
    g2, eu, ew = fin; w = np.array([-u[1], u[0]]); best = np.inf
    for q in sites:
        a = np.abs((ring - q) @ u); b = np.abs((ring - q) @ w)
        du = np.maximum(np.maximum(g2 - a, a - eu), 0.0); dw = np.maximum(b - ew, 0.0)
        best = min(best, float(np.min(np.hypot(du, dw))))
    return best


def _blend(A, down, s, P0, R0s, hand, R0, obs_, c):
    """Approach, down and slide joined (common.paths.blend): the down starts while the approach still descends to the pre-pose
    (collinear), the slide while the down still runs. Overlaps (under_blend x the shorter piece), each reduced until the joined path keeps
    min(under_margin, the chain's own clearance) - under_blend_tol to every other body (the drawer above the slide)."""
    parts = posed.part_points(hand, closed=False, spacing=0.006)
    ref, _ = posed.path_clearance(P0, R0s, R0, parts, obs_)
    need = min(c.under_margin, ref) - c.under_blend_tol; tried = []
    for sc in ((1, 1), (1, .5), (1, .25), (1, 0), (.5, .5), (.5, .25), (.5, 0), (.25, .25), (.25, 0)):   # each joint on its own (the
        ov = [int(round(x * f * min(a.T, b.T))) for x, f, a, b in zip(sc, c.under_blend, (A, down), (down, s))]   # first is collinear)
        J, starts = blend([A, down, s], ov)
        clr, where = posed.path_clearance(J.p, J.R, R0, parts, obs_)
        tried.append(dict(overlaps=ov, T=J.T, clearance_mm=round(1000 * clr, 1), binding=where))
        if clr >= need:
            return J.p, J.R, starts, dict(ref_mm=round(1000 * ref, 1), tried=tried, used=True)
    return P0, R0s, [0, A.T, A.T + down.T], dict(ref_mm=round(1000 * ref, 1), tried=tried, used=False)
