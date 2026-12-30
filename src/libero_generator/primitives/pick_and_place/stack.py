"""Grasp a stack of nested hollow objects (two bowls) by its rims.

The pads pinch both walls together, the inner pad on the upper object's inner wall and the outer pad on the lower
object's outer wall just below its rim, with the hand leaning so that its palm clears the upper rim.
Search (stack_grasp): rim angle x lean (stack_leans); per pair the lowest pad height whose palm keeps stack_palm_clear
while the outer pad reaches stack_pad_overlap below the lower rim. The approach (common.approach.plan_grasp on the stack
as one target) must keep stack_margin from every other body."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common.approach import Grasp, plan_grasp
from ...common.grasp_rim import rim_points
from ...common.rotation import quat_xyzw_to_mat, rodrigues, wrap
from ...common.scene import Q_OPEN, Body
from . import rim_pitch


def merged(B: Body, others) -> Body:
    """One Body holding B and the nested objects (the stack carried as one)."""
    C = np.vstack([B.corners] + [o.corners for o in others])
    return Body(B.name, C.min(0), C.max(0), C, list(B.geoms) + [g for o in others for g in o.geoms])


def _obbs(B):
    C, E, H = [], [], []
    for i in range(len(B.geoms)):
        c, e, h = posed.obb(B.corners[8 * i: 8 * i + 8]); C.append(c); E.append(e); H.append(h)
    return np.array(C), np.array(E), np.array(H)


def _solid(P, boxes) -> np.ndarray:
    """(n,) bool: point inside any of the boxes (C, E, H)."""
    C, E, H = boxes
    loc = np.einsum("pok,ojk->poj", P[:, None, :] - C[None], E)
    return np.any(np.all(np.abs(loc) <= H[None] + 1e-6, axis=2), axis=1)


def _pinch(P_out, f, boxes, step=0.0005, reach=0.05):
    """March from P_out + 10 mm along f (outside) inward along -f: (outer entry t, inner exit t) of the solid run that ends in a
    free stretch of >= 15 mm (the upper bowl's interior), measured from P_out, or None."""
    t = np.arange(-0.010, reach, step)
    s = _solid(P_out[None] - t[:, None] * f[None], boxes)
    if not s.any():
        return None
    i0 = int(np.argmax(s))                                          # first solid point
    free_run = 0; last_solid = i0
    for i in range(i0, len(t)):
        if s[i]:
            last_solid = i; free_run = 0
        else:
            free_run += 1
            if free_run * step >= 0.015:
                return float(t[i0]), float(t[last_solid])
    return None


def _band(cpt, f, up, boxes, half: float, step: float = 0.0005, free: float = 0.010):
    """Pads' band centred at cpt (finger axis f outward, the pads' height along up, +-half): (outermost solid point along f,
    innermost point of the walls before the inner object's interior, pinched thickness), in f-coordinates from cpt; None when
    no line of the band meets a wall."""
    t = np.arange(-0.05, 0.05, step)
    outs, ins = [], []
    for sgn in np.linspace(-1.0, 1.0, 5):
        s = _solid(cpt[None] + up[None] * sgn * half + t[:, None] * f[None], boxes)
        if not s.any():
            continue
        io = int(np.max(np.nonzero(s)[0])); outs.append(t[io])
        k = io; run = 0; last = io                                     # inward from the outer surface to a free stretch
        while k > 0:
            k -= 1
            if s[k]:
                last = k; run = 0
            else:
                run += 1
                if run * step >= free:
                    break
        ins.append(t[last])
    if not outs:
        return None
    o, i_ = float(max(outs)), float(min(ins))
    return o, i_, o - i_


def stack_grasp(ctx, boxes, key: str, nested: list, prm, c):
    """(Plan, info) of the pinch grasp of the stack `key` + `nested`, or (None, info)."""
    sc = ctx.scene
    B = sc.bodies[key]; tops = [sc.bodies[n] for n in nested]
    stack = merged(B, tops)
    ang, rad, centre, _ = rim_points(B, float(B.hi[2]))
    walls = _obbs(stack)
    top_B = float(B.hi[2]); top_all = float(stack.hi[2])
    gap_open = sc.pad_gap + 2 * max(0.0, Q_OPEN - sc.finger_q)
    R0 = quat_xyzw_to_mat(sc.site_quat)
    fa0 = sc.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    base = np.asarray(ctx._base_xy(), float)
    from ...common import scene as S
    hand_scene = S.refine_fingers(S.refine_hand(sc, ctx.env.sim), ctx.env.sim)
    palm_pts = np.vstack([p for n, p in posed.part_points(hand_scene, spacing=0.006) if not any(q.name == n and q.finger for q in hand_scene.gripper)])
    stack_obs = posed.obstacles(S.Scene(bodies={"stack": stack}, support_z=sc.support_z, gripper=sc.gripper, site_pos=sc.site_pos,
                                        site_quat=sc.site_quat, finger_axis=sc.finger_axis, pad_gap=sc.pad_gap, pad_center_dz=sc.pad_center_dz,
                                        tip_dz=sc.tip_dz, finger_q=sc.finger_q))
    others = posed.obstacles(boxes, skip={key, *nested})
    rows = []
    tilt = float(np.degrees(np.arccos(np.clip(-R0[2, 2], -1.0, 1.0))))
    if c.stack_keep and tilt > 1.0:                                   # the hand as it is (tilted after the stacking step's pitched rim
        i_f = int(np.argmax([abs(float(R0[:2, i] @ fa0)) for i in (0, 1)]))   # grasp): no turn before the grasp (turning back the pitch
        f = R0[:, i_f].copy(); up = -R0[:, 2]                          # swings the hand off its path)
        if float(f[:2] @ (sc.site_pos[:2] - centre)) < 0:
            f = -f
        u = np.r_[f[:2] / np.linalg.norm(f[:2]), 0.0]
        r_far = 0.5 * float(np.ptp(stack.corners[:, :2], axis=0).max()) + 0.02
        h = _pinch(np.r_[centre + u[:2] * r_far, top_B - 0.006], u, walls, reach=r_far)
        if h is not None:
            r_mid = r_far - 0.5 * (h[0] + h[1])
            for z_c in np.arange(top_B - 0.016, top_B + 0.006, 0.001):
                cpt = np.r_[centre + u[:2] * r_mid, z_c]
                band = _band(cpt, f, up, walls, c.stack_pad_half)
                if band is None:
                    continue
                o, i_, g = band
                mid = cpt + f * 0.5 * (o + i_); site = mid - sc.pad_center_dz * up
                low = float(np.min([(mid + f * o + up * sgn * c.stack_pad_half)[2] for sgn in (-1.0, 1.0)]))
                if top_B - low < c.stack_pad_overlap:
                    break
                d_palm, _ = posed.clearance(site + palm_pts, stack_obs)
                if d_palm < c.stack_palm_clear:
                    continue
                rows.append(dict(deg=int(round(float(np.degrees(np.arctan2(u[1], u[0]))))) % 360, lean=-tilt, overlap=float(top_B - low), g=g,
                                 site=site, d_yaw=0.0, u=u, palm=float(d_palm), ok=bool(g + c.stack_gap_margin <= gap_open), cost=-1.0, keep=True))
                break
    for deg in range(0, 360, int(c.stack_deg_step)):
        th = np.radians(deg); u = np.array([np.cos(th), np.sin(th), 0.0])
        if np.min(np.abs(wrap(ang - th))) > np.radians(25):
            continue
        tang = np.cross([0.0, 0.0, 1.0], u)
        d_yaw = float(np.degrees(wrap(th - yaw0))); d_yaw = (d_yaw + 90.0) % 180.0 - 90.0
        Ry = rodrigues(np.array([0.0, 0.0, np.radians(d_yaw)]))
        r_far = 0.5 * float(np.ptp(stack.corners[:, :2], axis=0).max()) + 0.02
        h = _pinch(np.r_[centre + u[:2] * r_far, top_B - 0.006], u, walls, reach=r_far)   # the walls' radial position under the rim
        if h is None:
            continue
        r_mid = r_far - 0.5 * (h[0] + h[1])
        for lean in c.stack_leans:                                    # + : the hand's top toward the stack's centre
            Rl = rodrigues(tang * np.radians(-lean))                  # turns the radial finger axis and the approach axis together
            f = Rl @ u; up = Rl @ np.array([0.0, 0.0, 1.0])            # finger axis (outward) and the hand's up, tilted
            Rh = Rl @ Ry                                               # hand orientation relative to the snapshot's
            for z_c in np.arange(top_B - 0.016, top_B + 0.006, 0.001):  # pads' centre height, lowest first
                cpt = np.r_[centre + u[:2] * r_mid, z_c]
                band = _band(cpt, f, up, walls, c.stack_pad_half)
                if band is None:
                    continue
                o, i_, g = band
                mid = cpt + f * 0.5 * (o + i_)
                site = mid - sc.pad_center_dz * up
                low = float(np.min([(mid + f * o + up * sgn * c.stack_pad_half)[2] for sgn in (-1.0, 1.0)]))   # outer pad's lowest point
                if top_B - low < c.stack_pad_overlap:
                    break                                              # the outer pad would only graze the lower rim
                d_palm, _ = posed.clearance(site + palm_pts @ Rh.T, stack_obs)
                if d_palm < c.stack_palm_clear:
                    continue                                           # higher pads (the palm over the upper rim)
                reach = float(np.linalg.norm(site[:2] - base) - np.linalg.norm(centre - base))
                cost = (abs(d_yaw) + c.stack_w_reach * 1000 * max(0.0, reach) + c.stack_w_lean * abs(lean)
                        + c.stack_w_path * 1000 * float(np.linalg.norm(site[:2] - sc.site_pos[:2])))
                rows.append(dict(deg=deg, lean=lean, overlap=float(top_B - low), g=g, site=site, d_yaw=d_yaw, u=u, palm=float(d_palm),
                                 ok=bool(g + c.stack_gap_margin <= gap_open), cost=cost))
                break
    info = dict(candidates=len(rows), admissible=sum(r["ok"] for r in rows))
    from dataclasses import replace as _rep
    plan_boxes = _rep(boxes, bodies={**{k: b for k, b in boxes.bodies.items() if S.owner(k) not in nested and k not in nested}})
    if key in plan_boxes.bodies:                                       # the stack as the target (its fingers exempt near the grasp)
        plan_boxes.bodies[key] = merged(plan_boxes.bodies[key], [b for k, b in boxes.bodies.items() if k in nested or S.owner(k) in nested])
    for r in sorted([r for r in rows if r["ok"]], key=lambda r: r["cost"]):
        u = r["u"]
        grasp = Grasp(target=key, xy=r["site"][:2].copy(), z=float(r["site"][2]), z_pre=float(max(r["site"][2], top_all + prm.margin_z - sc.tip_dz)),
                      finger_axis=u.copy(), width=float(r["g"]), contact_width=float(r["g"]), height=float(stack.hi[2] - stack.lo[2]),
                      top=top_all, yaw_delta=float(np.radians(r["d_yaw"])),
                      bounds=dict(kind="rim_stack", rim_deg=int(r["deg"]), lean_deg=float(r["lean"]), overlap_mm=round(1000 * r["overlap"], 1),
                                  pinch_mm=round(1000 * r["g"], 1), palm_mm=round(1000 * r["palm"], 1), feasible=True, grasp_clear=True))
        plan = plan_grasp(plan_boxes, key, prm, ctx.var, grasp=grasp)
        plan.R = rim_pitch.pitched(plan.R, -u[:2], np.radians(r["lean"]))   # top toward the centre (-u) by `lean`
        if r.get("keep"):                                              # the hand keeps its orientation: only the straight move
            from ...common.paths import linear
            L = linear(sc.site_pos, R0, r["site"], R0, prm.v_max * c.stack_direct_v, prm.a_max * c.stack_direct_a, w=prm.w_max)
            plan.p, plan.R, plan.T = L.p, L.R, L.T
        elif c.stack_direct:                                             # the hand is already at the stack (after the stacking step):
            from ...common.paths import linear                         # one straight move to the grasp when it keeps the margins
            Rg = plan.R[-1]
            L = linear(sc.site_pos, R0, plan.p[-1], Rg, prm.v_max * c.stack_direct_v, prm.a_max * c.stack_direct_a, w=prm.w_max)
            if L.T < plan.T:
                gaps_d = rim_pitch._gaps(L.T, gap_open, r["g"], c.close_profile, c.close_rate)
                d = type("P", (), dict(p=L.p, R=L.R))()
                clr_d, _, where_d = _approach_check(d, R0, boxes, key, nested, gaps_d, palm_pts, stack_obs, others, hand_scene)
                r.update(direct_mm=round(1000 * clr_d[0], 1), direct_palm_mm=round(1000 * clr_d[1], 1), direct_T=L.T, chain_T=plan.T)
                if clr_d[0] >= min(prm.margin_xy, c.stack_margin) and clr_d[1] >= c.stack_palm_clear * 0.5:
                    plan.p, plan.R, plan.T = L.p, L.R, L.T
        gaps = rim_pitch._gaps(plan.T, gap_open, r["g"], c.close_profile, c.close_rate)
        clr, low, where = _approach_check(plan, R0, boxes, key, nested, gaps, palm_pts, stack_obs, others, hand_scene)
        r.update(approach_mm=round(1000 * clr[0], 1), approach_palm_mm=round(1000 * clr[1], 1), binding=where)
        if clr[0] >= min(prm.margin_xy, c.stack_margin) and clr[1] >= c.stack_palm_clear * 0.5:
            info.update(chosen={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()})
            return plan, info
    info["rejected"] = [{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else (v.tolist() if isinstance(v, np.ndarray) else v))
                         for k, v in r.items() if k not in ("site", "u")} for r in sorted(rows, key=lambda r: r["cost"])[:6]]
    return None, info


def _approach_check(plan, R0, boxes, key, nested, gaps, palm_pts, stack_obs, others, hand_scene):
    """((clearance of the whole gripper to every other body, of the palm to the stack) along the approach, lowest point,
    binding): the fingers at the planned pad gap per step (rim_pitch._finger_points)."""
    best = [np.inf, np.inf]; where = None; low = np.inf
    for k in range(len(plan.p)):
        Rk = plan.R[k] @ R0.T
        fp = rim_pitch._finger_points(hand_scene, float(gaps[k]))
        W = plan.p[k] + np.vstack([palm_pts, fp]) @ Rk.T
        dd, j = posed.clearance(W, others)
        if dd < best[0]:
            best[0] = dd; where = (k, others[3][j] if j >= 0 else "")
        dp, _ = posed.clearance(plan.p[k] + palm_pts @ Rk.T, stack_obs)
        best[1] = min(best[1], dp)
        low = min(low, float(W[:, 2].min()))
    return best, low, where
