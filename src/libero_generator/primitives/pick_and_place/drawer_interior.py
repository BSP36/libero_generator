"""Drawer interior grasp (flag `drawer_interior`): at the grasp both fingers must be inside the drawer's interior.

With the flag, drawer.plan_drawer rejects every grasp pose whose fingers or hand parts below the rim are not
`drawer_inside_margin` inside the interior (common.enclosure.inside_margin), searches a wider range of finger-axis
offsets (`drawer_yaws_wide`) and also a grasp raised over the rim (grasp_heights). When it finds nothing, the ordinary
grasp chain runs and its pose is accepted only under the same criterion (gate_plan); otherwise PlanningInfeasible.
"""
from __future__ import annotations

import numpy as np

from ...common import enclosure as EN
from ...common import scene as S


def enclosure_at(boxes, key: str):
    """The interior box of the container the target lies in (cast from 5 mm over the target's bottom at its footprint centre),
    or None."""
    B = boxes.bodies[key]
    p = 0.5 * (np.asarray(B.lo, float) + np.asarray(B.hi, float)); p[2] = float(B.lo[2]) + 0.005
    return EN.interior_box(boxes, p, skip={key, S.owner(key)})


def grasp_heights(z: float, enc, hand, top: float, palm: float, c):
    """[(site height, raise)] for plan_drawer: the nominal z, then (when the hand's bottom at z is below the rim + drawer_rim_clear)
    the height that brings it there, if the pads still overlap the object's top by drawer_min_pinch."""
    out = [(float(z), 0.0)]
    if enc is None or not np.isfinite(enc.hi[2]):
        return out
    rim = float(enc.origin[2] + enc.hi[2])
    z_up = rim + c.drawer_rim_clear - palm
    pad_lo = min((q.z_lo for q in hand.gripper if q.finger and "pad" in q.name), default=-0.005)
    if z_up > z + 1e-4 and z_up + pad_lo <= top - c.drawer_min_pinch:
        out.append((float(z_up), float(z_up - z)))
    return out


def gate_plan(ctx, key: str, plan, c):
    """(ok, info) for an ordinary grasp plan of a target lying in a drawer: the open gripper at the plan's grasp pose (its last
    point) has its fingers and the hand parts below the rim `drawer_inside_margin` inside the interior."""
    from ...common.rotation import quat_xyzw_to_mat
    sc = ctx.scene
    boxes = S.split_large(sc, keep={key}, max_extent=0.0)
    enc = enclosure_at(boxes, key)
    if enc is None:
        return True, dict(interior=None)
    hand = S.refine_fingers(S.refine_hand(sc, ctx.env.sim), ctx.env.sim)
    gap = hand.pad_gap + 2 * max(0.0, S.Q_OPEN - hand.finger_q)
    R0 = quat_xyzw_to_mat(sc.site_quat)
    m, part = EN.gripper_inside(hand, plan.p[-1], plan.R[-1], R0, enc, gap)
    info = dict(interior=enc.summary(), inside_mm=round(1000 * m, 1) if np.isfinite(m) else None, part=part)
    if m < c.drawer_inside_margin:
        return False, info
    from ...common import posed                                         # the column-model plan, checked in 3-D (posed boxes): the
    from .rim_pitch import _finger_points                               # hand above the interior may still meet an overhang
    obs = posed.obstacles(boxes, skip={key, S.owner(key)})             # (a bottle can stand under the cabinet's top board)
    hp = np.vstack([q for n, q in posed.part_points(hand, closed=False, spacing=0.012) if not any(g.name == n and g.finger for g in hand.gripper)])
    pts = np.vstack([hp, _finger_points(hand, gap, spacing=0.012)])
    worst = (np.inf, -1, "")
    for k in range(0, len(plan.p), 2):
        W = plan.p[k] + pts @ (plan.R[k] @ R0.T).T
        d, j = posed.clearance(W, obs)
        if d < worst[0]:
            worst = (d, k, obs[3][j] if j >= 0 else "")
    info.update(path_clear_mm=round(1000 * worst[0], 1), path_binding=worst[2], path_step=worst[1])
    return bool(worst[0] >= c.drawer_gate_clear), info


def gated_fallback(grasp, ctx, key: str, c):
    """PlaceGrasp.plan once more without the drawer branch (the ordinary grasp chain), kept only when gate_plan accepts its grasp
    pose; when it does not, once more with the grasp raised so the hand's bottom passes drawer_rim_clear over the rim (the
    planning floor clearance lifted to that height; only if the pads still overlap the object's top by drawer_min_pinch).
    None otherwise (ctx.drawer_info records why). `grasp` is the PlaceGrasp; c the ctrl the drawer branch ran with."""
    from dataclasses import replace
    from ...common.infeasible import PlanningInfeasible
    prm0 = ctx.prm
    gates = []
    for attempt in ("nominal", "raised"):
        if attempt == "raised":
            sc = ctx.scene; B = sc.bodies[key]
            enc = enclosure_at(S.split_large(sc, keep={key}, max_extent=0.0), key)
            if enc is None or not np.isfinite(enc.hi[2]):
                break
            hand = S.refine_fingers(S.refine_hand(sc, ctx.env.sim), ctx.env.sim)
            palm = min((q.z_lo for q in hand.gripper if not q.finger), default=0.03)
            pad_lo = min((q.z_lo for q in hand.gripper if q.finger and "pad" in q.name), default=-0.005)
            z_up = float(enc.origin[2] + enc.hi[2]) + c.drawer_rim_clear - palm
            over = float(B.hi[2]) - (z_up + pad_lo)
            if over < c.drawer_min_pinch:
                gates.append(dict(attempt=attempt, ok=False, reason="pinch %.1f mm < drawer_min_pinch" % (1000 * over)))
                break
            fc = z_up + float(sc.tip_dz) - float(S.tables_as_support(sc).support_z)
            ctx.prm = replace(prm0, floor_clear=max(prm0.floor_clear, fc),   # (the low-box depth rules set a flat box's height
                              **{k: () for k in ("low_box_depth", "floor_clear_low") if hasattr(prm0, k)})   # from its bottom: off here)
        ctx.ctrl = replace(c, drawer_grasp=False)
        try:
            plan = grasp.plan(ctx)
        except PlanningInfeasible as ex:
            gates.append(dict(attempt=attempt, ok=False, reason="ordinary grasp infeasible", info=str(ex)[:200]))
            plan = None
        finally:
            ctx.ctrl = replace(ctx.ctrl, drawer_grasp=c.drawer_grasp)
        if plan is not None:
            ok, info = gate_plan(ctx, key, plan, c)
            gates.append(dict(attempt=attempt, ok=ok, kind=getattr(ctx, "grasp_kind", None), **info))
            if ok:
                if attempt == "raised":                                  # the raise was for this grasp only
                    ctx.prm = replace(ctx.prm, floor_clear=prm0.floor_clear,
                                      **{k: getattr(prm0, k) for k in ("low_box_depth", "floor_clear_low") if hasattr(prm0, k)})
                ctx.drawer_info = dict(ctx.drawer_info, gate=gates)
                return plan
        ctx.prm = prm0
    ctx.prm = prm0
    ctx.drawer_info = dict(ctx.drawer_info, gate=gates)
    return None


def really_inside(ctx, key: str, support, floor_tol: float = 0.015, margin: float = 0.0):
    """drawer.drawer_support's answer kept only when the target lies inside that drawer: its bottom within floor_tol of the
    interior's floor and its footprint centre inside the interior's walls (common.enclosure); else None (an
    object standing in a container beside the cabinet can touch an open drawer, and would otherwise be planned as lying in it)."""
    sc = ctx.scene
    boxes = S.split_large(sc, keep={key}, max_extent=0.0)
    jn = str(support.get("joint", "")); fx = jn.rsplit("_", 2)[0] if jn.count("_") >= 2 else S.owner(support["body"])
    roots = {k for k in sc.bodies if k.startswith(fx)}                  # only the drawer's fixture bounds the interior (a bowl
    B = sc.bodies[key]                                                  # under the target is not a drawer floor)
    p = 0.5 * (np.asarray(B.lo, float) + np.asarray(B.hi, float)); p[2] = float(B.lo[2]) + 0.005
    enc = EN.interior_box(boxes, p, skip={key, S.owner(key)}, keys=roots) if roots else None
    info = dict(support, checked=True)
    if enc is None:
        ctx.drawer_rejected = dict(info, why="no floor under the target"); return None
    c = 0.5 * (np.asarray(B.lo, float) + np.asarray(B.hi, float)); c[2] = float(B.lo[2])
    q = enc.local(c)[0]
    inside = enc.lo[0] + margin <= q[0] <= enc.hi[0] - margin and enc.lo[1] + margin <= q[1] <= enc.hi[1] - margin
    on_floor = abs(q[2] - enc.lo[2]) <= floor_tol
    if inside and on_floor and np.isfinite(enc.hi[2]):
        return support
    ctx.drawer_rejected = dict(info, why="not inside the drawer's interior", inside=bool(inside), bottom_above_floor_mm=round(1000 * float(q[2] - enc.lo[2]), 1))
    return None


def setdown_spot_ok(ctx, snap, dkey, pos, lb, ub, low, o_xy, surface_at, c):
    """drawer_setdown: q -> admissible low-drop spot (object origin xy) for In(obj, drawer region): the origin inside LIBERO's
    region box (drawer_setdown_inset in from it, so In holds) and the held object's bottom footprint (its lowest geoms, carried
    by translation) drawer_setdown_margin inside the drawer's interior (common.enclosure, the fixture's geoms only). Without it
    the footprint is kept inside LIBERO's region box, which is 40 mm across the bottom drawer: no spot, so the plan falls
    back to a drop at the region centre."""
    pos = np.asarray(pos, float); key_root = S.owner(dkey).split("~")[0] if dkey else ""
    fx = key_root[: -len("_main")] if key_root.endswith("_main") else key_root
    boxes = S.split_large(snap, keep={ctx.tkey}, max_extent=0.0)
    roots = {k for k in snap.bodies if fx and k.startswith(fx)}
    p = np.r_[pos[:2], float(surface_at(pos[:2])) + 0.005]
    enc = EN.interior_box(boxes, p, skip={ctx.tkey, S.owner(ctx.tkey)}, keys=roots) if roots else None
    ins = c.drawer_setdown_inset
    pts = np.vstack([cr for cr in low]) if low else np.zeros((0, 3))
    rel = pts[:, :2] - np.asarray(o_xy, float)[:2]
    st = ctx.setdown_stats = dict(interior=None if enc is None else enc.summary(), tried=0, in_region=0, ok=0, best_margin_mm=None)

    def margin_at(q):
        W = np.c_[q + rel, np.full(len(rel), enc.origin[2] + enc.lo[2] + c.drawer_setdown_margin + 0.004)]   # (lateral test only)
        return EN.inside_margin(W, enc)
    need = c.drawer_setdown_margin; extra = []
    if enc is not None and len(rel):                                    # a footprint that cannot keep the margin anywhere (a
        g = [np.array([x, y]) for x in np.linspace(lb[0] + ins, ub[0] - ins, 25) for y in np.linspace(lb[1] + ins, ub[1] - ins, 25)]
        ms = [margin_at(q) for q in g]; i_best = int(np.argmax(ms)); m_best = ms[i_best]   # 139 mm plate in the 152 mm drawer):
        need = min(need, m_best - 0.001)                                # the spots within 1 mm of the most inside one, which
        extra.append(g[i_best])                                         # is also offered as a candidate
        st["need_mm"] = round(1000 * need, 1); st["grid_best_mm"] = round(1000 * m_best, 1)

    def ok(q):
        q = np.asarray(q, float); st["tried"] += 1
        if not (np.all(q >= lb[:2] + ins) and np.all(q <= ub[:2] - ins)):
            return False
        st["in_region"] += 1
        if enc is None:                                                  # no interior found: the region-box rule
            r = float(np.max(np.linalg.norm(rel, axis=1), initial=0.0))
            return bool(np.all(q - r >= lb[:2]) and np.all(q + r <= ub[:2]))
        m = margin_at(q)
        if st["best_margin_mm"] is None or 1000 * m > st["best_margin_mm"]:
            st["best_margin_mm"] = round(1000 * m, 1)
        st["ok"] += int(m >= need)
        return m >= need
    ok.extra = extra
    return ok
