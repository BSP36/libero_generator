"""Stacked pick: pick an object resting in / on a movable support without touching the support (ctrl.stacked_*, all off by
default).

Pre-shaped opening (ctrl.stacked_preshape): the hand opens only as wide as the object needs. The gripper command moves
the finger target by a fixed increment per step and a 0 command holds it, so a few opening commands followed by 0 give a
repeatable opening. The grasp search is rerun with the fingers' reach set to that opening, widest first; the approach
commands the opening steps and holds the gripper until the close trigger fires.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import scene as S

# pad gap (m) reached by n opening commands from the episode's reset state (gap ~40 mm, finger target at the middle of its range)
OPEN_FROM_RESET = ((0, 0.0399), (1, 0.0470), (2, 0.0570), (3, 0.0670))
# ... and by n closing commands from fully open (~77 mm)
CLOSE_FROM_OPEN = ((1, 0.0710), (2, 0.0610))
RESET_GAP, OPEN_GAP = 0.0399, 0.0770


def preshape_options(gap_now: float):
    """[(command sign, n steps, pad gap)] reachable from the current pad gap: from the reset state (+-3 mm of 40 mm) by opening
    steps, from fully open (> 74 mm) by closing steps; [] otherwise (an unknown finger target: no pre-shape)."""
    if abs(gap_now - RESET_GAP) <= 0.003:
        return [(-1.0, n, g) for n, g in OPEN_FROM_RESET]
    if gap_now >= OPEN_GAP - 0.003:
        return [(1.0, n, g) for n, g in CLOSE_FROM_OPEN]
    return []


def finger_q_for(gap_now: float, finger_q_now: float, gap_target: float) -> float:
    """finger_q to pass to common.scene.snapshot so that its 'opening still to come' (Q_OPEN - finger_q, per finger) widens the
    fingers from the current gap to gap_target (a narrower target: the parts' reach shrinks, finger_q above Q_OPEN)."""
    return float(S.Q_OPEN - 0.5 * (gap_target - gap_now))


def movable_support(ctx, key):
    """Key of the movable object the target rests on or in: the target's footprint centre inside its xy box, its
    bottom lower than the target's bottom by > 2 mm and its top above the target's bottom - 5 mm. The one whose
    bottom is highest when several qualify; None when there is none."""
    from ...skills.scenes import inner_env
    e = inner_env(ctx.env, "objects_dict")
    objects = {S.find_body(ctx.scene, n) for n in getattr(e, "objects_dict", {})}
    B = ctx.scene.bodies[key]; c = 0.5 * (B.lo[:2] + B.hi[:2]); best = None
    for k, O in ctx.scene.bodies.items():
        if k == key or k not in objects:
            continue
        if not (O.lo[2] < B.lo[2] - 0.002 and B.lo[2] <= O.hi[2] + 0.005 and np.all(c >= O.lo[:2]) and np.all(c <= O.hi[:2])):
            continue
        if best is None or O.lo[2] > ctx.scene.bodies[best].lo[2]:
            best = k
    return best


def _local_points(sc, sim, spacing: float = 0.006):
    """(fingers (n, 3), hand (m, 3)) in (finger axis u, across w, z) coordinates about the grip site: the fingers' collision mesh
    points opened to the snapshot's assumed opening (common.scene.finger_cloud, Q_OPEN - finger_q), the hand from its mesh
    parts (common.scene.refine_hand) as point grids."""
    fing = S.finger_cloud(sc, sim)
    hand = S.refine_hand(sc, sim)
    out = []
    for q in hand.gripper:
        if q.finger:
            continue
        a, b, c = np.meshgrid(np.linspace(-q.eu, q.eu, max(2, int(np.ceil(2 * q.eu / spacing)) + 1)),
                              np.linspace(-q.ew, q.ew, max(2, int(np.ceil(2 * q.ew / spacing)) + 1)),
                              np.linspace(q.z_lo, q.z_hi, max(2, int(np.ceil((q.z_hi - q.z_lo) / spacing)) + 1)), indexing="ij")
        out.append(np.c_[a.reshape(-1), b.reshape(-1), c.reshape(-1)])
    return fing, (np.vstack(out) if out else np.zeros((0, 3)))


def _posed(L, xy, z, u):
    u = np.r_[np.asarray(u, float)[:2], 0.0]; u = u / max(float(np.linalg.norm(u)), 1e-12); w = np.array([-u[1], u[0], 0.0])
    return np.r_[xy[0], xy[1], z][None, :] + L[:, :1] * u[None, :] + L[:, 1:2] * w[None, :] + L[:, 2:3] * np.array([0.0, 0.0, 1.0])[None, :]


def inner_grasp(ctx, boxes, key: str, sup: str, sc, gap: float, prm):
    """Box grasp of a target lying in a movable support, checked in 3-D: the fingers' mesh points at the assumed
    opening `gap` and the hand's mesh parts, at the grasp pose and on the vertical descent to it, keep
    ctrl.stacked_inner_margin from every collision geom but the target's. Searched: finger yaw along either
    principal axis of the footprint, grasp height upward in 2 mm steps while the fingers still reach min_overlap
    below the target's top. Returns (Grasp, record) or (None, record)."""
    from ...common import posed
    from ...common.approach import grasp_pose
    from ...common.rotation import wrap
    c = ctx.ctrl; sim = ctx.env.sim
    nosup = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k).split("~")[0] != sup})
    g0 = grasp_pose(nosup, key, replace(prm, open_gap=gap), yaw_pref=ctx.var["yaw"])
    B = boxes.bodies[key]; top = float(B.hi[2]); S_top = float(boxes.bodies[[k for k in boxes.bodies if S.owner(k).split("~")[0] == sup][0]].hi[2])
    for k_, O in boxes.bodies.items():
        if S.owner(k_).split("~")[0] == sup:
            S_top = max(S_top, float(O.hi[2]))
    obs = posed.obstacles(boxes, skip={key, S.owner(key)})
    obs_t = posed.obstacles(replace(boxes, bodies={k: v for k, v in boxes.bodies.items() if S.owner(k).split("~")[0] == key}))
    fing, hand = _local_points(sc, sim)
    tip = float(fing[:, 2].min()) if len(fing) else float(sc.tip_dz)
    pts = np.vstack([fing, hand])
    margin = float(c.stacked_inner_margin)
    fa0 = sc.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    from ...common.posed import obb
    gr = np.linspace(-1.0, 1.0, 9); body_pts = []
    for i in range(len(B.geoms)):                                       # the target's geom boxes as point grids (a tilted box:
        cc, Ex, Hx = obb(B.corners[8 * i: 8 * i + 8])                   # only its part at the pads' height counts for the fit)
        body_pts += [cc + (a * Hx[0]) * Ex[0] + (b * Hx[1]) * Ex[1] + (q * Hx[2]) * Ex[2] for a in gr for b in gr for q in gr]
    body_pts = np.array(body_pts)
    rows = []; best = None; why = {}
    raises = np.arange(0.0, 0.0301, 0.002)
    from ...common.geometry import footprint
    _, axes, _ = footprint(B.corners)
    degs = []                                                          # the finger axis exactly along a principal axis of the
    for ax in axes:                                                    # footprint: closing off-axis turns the box, and its ends
        dd = float(np.degrees(wrap(np.arctan2(ax[1], ax[0]) - yaw0)))  # swing into the walls
        dd = (dd + 90.0) % 180.0 - 90.0
        degs.append(round(dd, 2))
    if getattr(c, "stacked_inner_short", False) and len(degs) > 1:    # (a box in a bowl): only the finger axis across
        def _w(d_):                                                    # the box's SHORT horizontal side (pads on its long faces);
            yy = wrap(yaw0 + np.radians(d_)); uu = np.array([np.cos(yy), np.sin(yy)])   # the other pinches a leaning box end to end,
            pp = body_pts[:, :2] @ uu; return float(pp.max() - pp.min())             # its low end in the bowl's floor corner
        degs = [min(degs, key=_w)]
        why["short_deg"] = degs[0]
    offs = tuple(getattr(c, "stacked_inner_offsets", (0.0,)) or (0.0,))
    for deg, off in [(d_, o_) for d_ in degs for o_ in offs]:
        yaw = wrap(yaw0 + np.radians(deg)); u = np.array([np.cos(yaw), np.sin(yaw)])
        wl = np.array([-u[1], u[0]])                                   # the box's long axis (across the fingers), toward its high end
        if float(np.polyfit((body_pts[:, :2] - g0.xy) @ wl, body_pts[:, 2], 1)[0]) < 0.0:
            wl = -wl
        gxy = np.asarray(g0.xy, float) + float(off) * wl               # (ctrl.stacked_inner_offsets: the pinch moved toward the high
        proj_all = (body_pts[:, :2] - gxy) @ u                         # end, where a steep box stands clear of the bowl floor)
        if float(proj_all.max() - proj_all.min()) + float(c.stacked_preshape_slack) > gap + 0.010:
            continue                                                   # (cheap pre-test: too wide at any height)
        cost0 = abs(deg - float(ctx.var.get("yaw", 0.0) or 0.0)) + 0.5 * 1000 * abs(float(off))
        if best is not None and cost0 >= best[0]:
            continue
        zs = [float(g0.z + r) for r in raises]
        if getattr(c, "stacked_pad_band", False):                      # the pads (not only the fingertips) on the box's faces at the
            wv = np.array([-u[1], u[0]])                               # grasp line: a tilted box's local top / bottom there, not
            near = np.abs((body_pts[:, :2] - gxy) @ wv) <= 0.008     # its AABB's (box lying in the bowl: the pads pass over
            if near.any():                                             # the box's lower end, the tips squeeze it out sideways)
                lt, lb = float(body_pts[near, 2].max()), float(body_pts[near, 2].min())
                pc = float(sc.pad_center_dz); mid = 0.5 * (lt + lb) - pc + float(getattr(c, "stacked_pad_up", 0.0) or 0.0)
                                                                       # (stacked_pad_up: centred pads on a leaning box
                                                                       # press it into the bowl)
                lo_z, hi_z = lb + 0.002 - pc, lt + 0.004 - pc
                band_z = sorted({round(float(np.clip(mid + dz, lo_z, hi_z)), 4) for dz in np.arange(-0.02, 0.0301, 0.002)},
                                key=lambda zz: abs(zz - mid))
                zs = band_z + [zz for zz in zs if zz not in band_z]     # then the ordinary heights (the pads over the top edge),
                pad_lo = min((q.z_lo for q in sc.gripper if q.finger and "pad" in q.name), default=-0.005)
                zs = [zz for zz in zs if zz + pad_lo <= lt - 0.006]    # but the pads' lower edge >= 6 mm under the local top
                                                                       # (box leaning on one wall: a raised height over the
                                                                       # leaning box closes the pads on air)
        for z in zs:
            r = max(0.0, z - float(g0.z))
            if top - (z + tip) < prm.min_overlap:
                if getattr(c, "stacked_pad_band", False):
                    continue
                break
            band = body_pts[:, 2] >= z + tip                           # the target's points the fingers reach
            if not band.any():
                break
            pr = proj_all[band]; width = float(pr.max() - pr.min())
            if width + float(c.stacked_preshape_slack) > gap:
                why["width"] = why.get("width", 0) + 1; continue
            d = posed.clearance(_posed(pts, gxy, z, u), obs)[0]
            if d < margin:
                why["clear"] = why.get("clear", 0) + 1; why["best_clear_mm"] = max(why.get("best_clear_mm", -99.0), round(1000 * d, 1))
                continue
            if getattr(c, "stacked_target_clear", 0.0) > 0.0 and \
                    posed.clearance(_posed(pts, gxy, z, u), obs_t)[0] < float(c.stacked_target_clear):
                why["target"] = why.get("target", 0) + 1; continue     # the open fingers / hand must straddle the box, not land on it
                                                                       # (box leaning on one wall: a finger would come down onto the
                                                                       # box's high end)
            zz = z; ok = True
            while zz + tip < S_top + margin:                           # the vertical descent into the support
                zz += 0.004
                if posed.clearance(_posed(pts, gxy, zz, u), obs)[0] < margin or (getattr(c, "stacked_target_clear", 0.0) > 0.0 and
                        posed.clearance(_posed(pts, gxy, zz, u), obs_t)[0] < float(c.stacked_target_clear)):
                    ok = False; break
            if not ok:
                why["descent"] = why.get("descent", 0) + 1; continue
            cost = cost0 + 0.5 * 1000 * r
            rows.append(dict(deg=deg, off_mm=round(1000 * float(off)), raise_mm=round(1000 * r), clear_mm=round(1000 * d, 1), width_mm=round(1000 * width, 1)))
            if best is None or cost < best[0]:
                best = (cost, deg, u, z, width, d, gxy)
            break
    rec = dict(gap_mm=round(1000 * gap, 1), support_top=round(S_top, 4), admissible=len(rows), rows=rows[:6], g0_z=round(float(g0.z), 4),
               rejected=why)
    if best is None:
        return None, rec
    _, deg, u, z, width, d, gxy = best
    z_pre = float(max(g0.z_pre, z, S_top + prm.margin_z - sc.tip_dz))
    g = replace(g0, xy=np.asarray(gxy, float).copy(), z=z, z_pre=z_pre, finger_axis=np.r_[u, 0.0], width=width, contact_width=width, yaw_delta=float(np.radians(deg)),
                bounds=dict(g0.bounds, kind="box", feasible=True, grasp_clear=True, grasp_binding="", gap_open=float(gap),
                            finger_overlap=float(top - (z + tip)), stacked_inner=dict(deg=deg, clear_mm=round(1000 * d, 1), z=round(z, 4))))
    tilt = 0.0
    if len(B.geoms) == 1:                                              # the box's own axis nearest the finger axis (a box lying
        _, Ex, _ = obb(B.corners[:8])                                  # tilted on the bowl's wall: its faces lean)
        u3 = np.r_[u, 0.0]
        e = Ex[int(np.argmax(np.abs(Ex @ u3)))]; e = e if float(e @ u3) > 0 else -e
        tilt = float(-np.arcsin(np.clip(e[2], -1.0, 1.0)))             # rim_pitch.pitched angle that turns u onto e
    rec.update(chosen=dict(deg=deg, z=round(z, 4), clear_mm=round(1000 * d, 1), width_mm=round(1000 * width, 1),
                           face_tilt_deg=round(float(np.degrees(tilt)), 2)))
    g.bounds["face_tilt"] = tilt
    return g, rec


def _sup_parts(boxes, sup):
    return replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k).split("~")[0] == sup})


def support_check(ctx, boxes, key, sup, sc, g, margin: float, raise_max: float):
    """3-D check of a grasp against the movable support only: the fingers' mesh points (open, and closed onto the
    grasp's contact width) and the hand's mesh parts at the grasp, raised in 2 mm steps up to raise_max, and on the
    vertical descent until the fingertips are margin above the support's top. Returns (z or None, record)."""
    from ...common import posed
    obs = posed.obstacles(_sup_parts(boxes, sup))
    fing, hand = _local_points(sc, ctx.env.sim)
    tip = float(fing[:, 2].min())
    inner = float(np.min(np.abs(fing[:, 0])))
    shift = max(0.0, inner - 0.5 * float(g.contact_width or g.width or 0.0))
    fing_c = np.c_[fing[:, 0] - np.sign(fing[:, 0]) * shift, fing[:, 1:]]
    S_top = max(float(O.hi[2]) for O in _sup_parts(boxes, sup).bodies.values())
    u = np.asarray(g.finger_axis, float)[:2]
    rim = g.bounds.get("kind") == "rim"
    best = (-np.inf, None)
    for r in np.arange(0.0, raise_max + 1e-9, 0.002):
        z = float(g.z + r)
        if not rim and g.top - (z + tip) < 0.010:
            break
        d_open = posed.clearance(_posed(np.vstack([fing, hand]), g.xy, z, u), obs)[0]
        d_closed = posed.clearance(_posed(fing_c, g.xy, z, u), obs)[0]
        d = min(d_open, d_closed)
        if d > best[0]:
            best = (d, r)
        if d < margin:
            continue
        zz = z; ok = True
        while zz + tip < S_top + margin:
            zz += 0.004
            if posed.clearance(_posed(np.vstack([fing, hand]), g.xy, zz, u), obs)[0] < margin:
                ok = False; break
        if ok:
            return z, dict(raise_mm=round(1000 * r), clear_mm=round(1000 * d, 1))
    return None, dict(best_clear_mm=round(1000 * best[0], 1), at_raise_mm=(None if best[1] is None else round(1000 * best[1])))


def path_check(ctx, nosup, boxes, sup, g, plan_prm) -> float:
    """Smallest 3-D clearance (m) of the hand's mesh parts (fingers excluded: their closing is checked at the grasp by
    support_check) to the support's geoms along the approach that plan_grasp makes for grasp g in the support-free scene."""
    from ...common import posed
    from ...common.approach import plan_grasp
    from ...common.rotation import quat_xyzw_to_mat
    plan = plan_grasp(nosup, g.target, plan_prm, ctx.var, grasp=g)
    parts = [(n, q) for n, q in posed.part_points(boxes) if not any(gp.name == n and gp.finger for gp in boxes.gripper)]
    obs = posed.obstacles(_sup_parts(boxes, sup))
    d, _ = posed.path_clearance(plan.p, plan.R, quat_xyzw_to_mat(ctx.scene.site_quat), parts, obs, every=2)
    return float(d)


def _adopt_lift_off(ctx, key, sup):
    """A stacked grasp off / out of `sup`: hand the lift to skills/lift_off.py (grip gate, straight lift until clear) when its
    detection missed the support (a box 35 mm deep in the bowl, a bowl nested 30 mm in another: outside its 30 mm window)."""
    from ...skills.lift_off import held_clear_height
    if getattr(ctx, "lift_off_support", None) or not getattr(ctx.ctrl, "lift_off", False):
        return
    B, O = ctx.scene.bodies[key], ctx.scene.bodies[sup]
    ctx.lift_off_support = sup
    ctx.lift_off_info = dict(support=sup, nested_mm=round(1000 * float(O.hi[2] - B.lo[2]), 1), by="stacked",
                             clear_h_mm=round(1000 * held_clear_height(float(B.lo[2]), float(O.hi[2]), ctx.ctrl.lift_off_margin), 1))


def stacked_grasp(planner, ctx, key, inner_only: bool = False):
    """PlaceGrasp's grasp for a target on / in a movable support when the ordinary search found none at the full
    margins. Variants in order: (1, ctrl.stacked_support3d) the ordinary box / rim search with the support left out,
    then support_check, at the margin levels ctrl.stacked_levels; (2, ctrl.stacked_preshape) inner_grasp at the
    openings reachable from the current finger state, widest first.
    Returns (grasp, plan_prm, boxes, margin_level, info) or None; sets ctx.scene to the snapshot the plan was
    checked with and ctx.preshape for a pre-shape."""
    from ...common.approach import plan_grasp
    from ...common.variation import scaled
    from ...skills.scenes import fine_planning_scene
    c = ctx.ctrl
    m, d = S._raw(ctx.env.sim)
    _, gap_now = S.pad_state(m, d)
    q_now = float(ctx.obs["robot0_gripper_qpos"][0])
    sup = movable_support(ctx, key)
    info = dict(gap_now_mm=round(1000 * gap_now, 1), support=sup, tried=[])
    ctx.stacked_info = info
    if sup is None:
        info["reason"] = "no movable support"; return None
    scene0, site0 = ctx.scene, ctx.scene.site_pos
    if getattr(c, "stacked_support3d", False) and not inner_only:
        Bt = scene0.bodies[key]
        low = float(Bt.hi[2] - Bt.lo[2]) < float(c.stacked_low_h)
        if low:                                                        # a low target (the plate) raised on its support: the grasp
            scene0 = replace(scene0, support_z=max(float(scene0.support_z), float(Bt.lo[2])))   # height floor-limited at its own
            ctx.scene = scene0                                         # bottom, as on the table (fingertips under the edge)
        boxes = S.tables_as_support(fine_planning_scene(ctx, scene0, keep={key}))
        if low:
            boxes = replace(boxes, support_z=max(float(boxes.support_z), float(Bt.lo[2])))
        nosup = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k).split("~")[0] != sup})
        for level in c.stacked_levels:
            base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
            excl = []
            for _ in range(int(c.stacked_tries)):
                planner._exclude_degs = tuple(excl)
                try:
                    g, plan_prm = planner._grasp(ctx, nosup, key, base)
                finally:
                    planner._exclude_degs = ()
                row = dict(variant="support3d", level=level, kind=g.bounds.get("kind", "box"), feasible=bool(g.bounds.get("feasible", False)),
                           rim_deg=g.bounds.get("rim_deg"), yaw=round(float(np.degrees(g.yaw_delta)), 1))
                info["tried"].append(row)
                if not g.bounds.get("feasible", False):
                    break
                if low and row["kind"] == "rim":                  # a tilted plate (23 mm AABB for a 19 mm plate on the
                    from ...common.posed import obb                    # bowl's rim): the floor is its underside near the grasp
                    near = [B8 for B8 in (Bt.corners[8 * i: 8 * i + 8] for i in range(len(Bt.geoms)))
                            if np.linalg.norm(obb(B8)[0][:2] - np.asarray(g.xy, float)[:2]) <= float(c.stacked_low_local)]
                    if near:
                        dz = float(min(B8[:, 2].min() for B8 in near) - Bt.lo[2])
                        if dz > 0.0:
                            g = replace(g, z=float(g.z + dz), z_pre=float(max(g.z_pre, g.z + dz)),
                                        bounds=dict(g.bounds, stacked_local_floor_mm=round(1000 * dz, 1)))
                            row["local_floor_mm"] = round(1000 * dz, 1)
                z, rec = support_check(ctx, boxes, key, sup, scene0, g, float(c.stacked_support_margin),
                                       float(c.stacked_rim_raise_max) if row["kind"] == "rim" else 0.010)
                row.update(rec)
                if z is not None:
                    z_pre = float(max(g.z_pre, z, max(float(O.hi[2]) for O in _sup_parts(boxes, sup).bodies.values())
                                      + ctx.prm.margin_z - scene0.tip_dz))
                    g = replace(g, z=z, z_pre=z_pre, bounds=dict(g.bounds, stacked_support3d=rec))
                    d_path = path_check(ctx, nosup, boxes, sup, g, plan_prm)   # the approach itself (the hand's mesh parts
                    row["path_mm"] = round(1000 * d_path, 1)            # against the support)
                    if d_path < float(c.stacked_support_margin) - 1e-9:
                        z = None
                        row["why"] = "approach path"
                if z is not None:
                    row["ok"] = True; info["chosen"] = row; ctx.preshape = None
                    _adopt_lift_off(ctx, key, sup)
                    if row["kind"] == "rim":                           # the flare pitch / lean are applied after the plan against
                        if ctx.ctrl.rim_pitch:                         # the planning boxes (here without the support: the pitched
                            ctx.stacked_pitch_boxes = boxes            # outer finger dips onto the lower bowl's rim): the
                        ctx.ctrl = replace(ctx.ctrl, rim_pitch=False, rim_lean_deg=0.0)   # pitch is chosen by pitch_after with the
                                                                       # support in; unpitched, the pads' couple on the flared wall
                                                                       # presses the upper bowl into the lower one
                    return g, plan_prm, nosup, level, info
                if row["kind"] != "rim" or g.bounds.get("rim_deg") is None:
                    break
                excl.append(int(g.bounds["rim_deg"]))
    if getattr(c, "stacked_preshape", False):
        opts = [(-1.0, 0, OPEN_GAP)] + sorted(preshape_options(gap_now), key=lambda o: -o[2])
        opts = [o for o in opts if o[2] >= float(c.stacked_preshape_min_gap) and not (o[1] == 0 and o[2] < OPEN_GAP - 1e-6)]
        for sgn, n, gap in opts:
            full = n == 0
            sc = scene0 if full else S.snapshot(ctx.env.sim, finger_q=finger_q_for(gap_now, q_now, gap))
            if not full:
                sc.site_pos = np.asarray(site0, float).copy()
            ctx.scene = sc
            boxes = S.tables_as_support(fine_planning_scene(ctx, sc, keep={key}))
            prm = scaled(ctx.prm, ctx.var["speed"])
            g, rec = inner_grasp(ctx, boxes, key, sup, sc, gap if not full else (sc.pad_gap + 2 * max(0.0, S.Q_OPEN - sc.finger_q)), prm)
            info["tried"].append(dict(variant="inner", cmd=sgn, steps=n, **rec))
            if g is not None:
                info["chosen"] = dict(variant="inner", cmd=sgn, steps=n, gap_mm=rec["gap_mm"], **rec["chosen"])
                ctx.preshape = None if full else dict(cmd=float(sgn), steps=int(n), gap=float(gap), k0=None)
                _adopt_lift_off(ctx, key, sup)
                if getattr(c, "stacked_face_pitch", False) and abs(float(g.bounds.get("face_tilt", 0.0))) > np.radians(1.0):
                    ctx.stacked_face = dict(u=np.asarray(g.finger_axis, float)[:2].copy(), tilt=float(g.bounds["face_tilt"]),
                                            boxes=boxes, sup=sup, pc=float(sc.pad_center_dz))
                nosup = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k).split("~")[0] != sup})
                return g, replace(ctx.prm, open_gap=float(g.bounds["gap_open"])), nosup, 1.0, info
    ctx.scene = scene0
    info["reason"] = "no stacked grasp"
    return None


def preshape_command(ctx, k: int) -> float:
    """Gripper command of a pre-shaped approach before the close: the opening (closing) steps from the plan's first step, then 0
    (the finger target held)."""
    ps = ctx.preshape
    if ps["k0"] is None:
        ps["k0"] = int(k)
    return ps["cmd"] if k - ps["k0"] < ps["steps"] else 0.0


def pitch_after(planner, ctx, plan) -> None:
    """The rim flare pitch (PlaceGrasp._pitch, rim_pitch.choose) of a support3d rim grasp, checked with the support included."""
    boxes = getattr(ctx, "stacked_pitch_boxes", None)
    ctx.stacked_pitch_boxes = None
    if boxes is None:
        return
    from ...common import posed
    from ...common.rotation import quat_xyzw_to_mat
    ctrl0 = ctx.ctrl; R_before = plan.R.copy(); info = ctx.stacked_info or {}
    ctx.ctrl = replace(ctrl0, rim_pitch=True, rim_pitch_clear=float(ctrl0.stacked_pitch_clear))
    try:
        planner._pitch(ctx, plan, boxes)
    finally:
        ctx.ctrl = ctrl0
    if np.allclose(plan.R, R_before):
        return
    sup = info.get("support")                                          # rim_pitch.choose keeps the unpitched clearance, which its
    parts = [(n, q) for n, q in posed.part_points(boxes) if not any(gp.name == n and gp.finger for gp in boxes.gripper)]   # fat open
    obs = posed.obstacles(_sup_parts(boxes, sup))                      # finger boxes put at 0 mm next to the support: the pitch is
    d, _ = posed.path_clearance(plan.p, plan.R, quat_xyzw_to_mat(ctx.scene.site_quat), parts, obs, every=2)   # kept only if the
    if d < float(ctrl0.stacked_support_margin):                        # hand's mesh parts keep the support margin along the pitched
        plan.R = R_before; ctx.pitch_deg = 0.0                         # approach
        info["pitch_reverted_mm"] = round(1000 * float(d), 1)



def face_pitch(ctx, plan) -> None:
    """ctrl.stacked_face_pitch (a box leaning in a bowl): the approach is turned about the pad centre
    (rim_pitch.pitched) so the closing axis lies along the leaning faces' normal; kept only if the hand's and
    fingers' mesh parts keep min(unpitched clearance, ctrl.stacked_inner_margin) to the support along the path,
    else half the angle, else unchanged."""
    from ...common import posed
    from ...common.rotation import quat_xyzw_to_mat, rodrigues
    from .rim_pitch import pitched, mj
    f = getattr(ctx, "stacked_face", None)
    ctx.stacked_face = None
    if f is None:
        return
    info = ctx.stacked_info if isinstance(getattr(ctx, "stacked_info", None), dict) else {}
    boxes, sup, u = f["boxes"], f["sup"], f["u"]
    R0 = quat_xyzw_to_mat(ctx.scene.site_quat)
    parts = posed.part_points(boxes); obs = posed.obstacles(_sup_parts(boxes, sup))
    d0, _ = posed.path_clearance(plan.p, plan.R, R0, parts, obs, every=2)
    need = min(float(d0), float(ctx.ctrl.stacked_inner_margin)) - 0.0005
    a = np.cross([0.0, 0.0, 1.0], np.r_[u, 0.0]); a = a / np.linalg.norm(a)
    sk = mj(np.arange(len(plan.R)) / max(len(plan.R) - 1, 1)); off = np.array([0.0, 0.0, f["pc"]])
    tried = []
    for scale in (1.0, 0.5):
        th = f["tilt"] * scale
        Rs = pitched(plan.R, u, th)
        P = np.stack([p_ + off - rodrigues(a * th * x) @ off for p_, x in zip(plan.p, sk)])   # turned about the pad centre
        d, _ = posed.path_clearance(P, Rs, R0, parts, obs, every=2)
        tried.append((round(float(np.degrees(th)), 1), round(1000 * float(d), 1)))
        if d >= need:
            plan.p, plan.R = P, Rs
            info["face_pitch"] = dict(deg=round(float(np.degrees(th)), 2), clear_mm=round(1000 * float(d), 1), ref_mm=round(1000 * float(d0), 1))
            return
    info["face_pitch"] = dict(deg=0.0, rejected=tried, ref_mm=round(1000 * float(d0), 1))


# ---------------------------------------------------------------------------------------------------------------- plate pinch
CLOSE_FROM_RESET = ((1, 0.030), (2, 0.020))     # pad gap after n closing commands from the reset (40 mm), then 0


def plate_slabs(B, centre):
    """The rim slabs of a plate-like body: geoms whose thinnest axis is within 35 deg of vertical and whose centre lies off the
    footprint centre; [(c, n_up, a_out, w_tan, H_thin, H_long, H_wide)]."""
    from ...common.posed import obb
    out = []
    for i in range(len(B.geoms)):
        c, E, H = obb(B.corners[8 * i: 8 * i + 8])
        o = np.argsort(H); n = E[o[0]]; n = n if n[2] > 0 else -n
        if n[2] < np.cos(np.radians(35.0)):
            continue
        r = c[:2] - centre
        if np.linalg.norm(r) < 0.015:
            continue                                                   # the base disc
        a = E[o[2]]; a = a if float(a[:2] @ r) > 0 else -a
        out.append((c, n, a, E[o[1]], float(H[o[0]]), float(H[o[2]]), float(H[o[1]])))
    return out


def plate_pinch(planner, ctx, key, boxes, nosup, prm):
    """ctrl.stacked_plate: a plate (a low body with rim slabs) pinched across a slab near its outer end: the hand
    pitched about the rim tangent (ctrl.stacked_plate_pitches), the lower finger under the slab's edge, the upper
    one on its top face, the pads pre-shaped near the slab. The hand reaches the pinch by a straight insertion along
    its approach axis from stacked_plate_insert back. Checked in 3-D (finger and hand meshes): every non-target geom
    keeps stacked_inner_margin, the support plane stacked_plate_floor; the wrist links and the IK are checked too.
    Returns (Plan, info) or (None, info)."""
    from ...common import posed
    from ...common.approach import Grasp, Plan, orientation_target, plan_grasp
    from ...common.arm import arm_clearance, solve
    from ...common.geometry import footprint
    from ...common.rotation import quat_xyzw_to_mat, rodrigues, wrap
    from ...common.timing import mj
    from .rim_pitch import pitched
    import mujoco
    c = ctx.ctrl; sc = ctx.scene; sim = ctx.env.sim
    B = sc.bodies[key]
    info = dict(tried=0)
    if float(B.hi[2] - B.lo[2]) >= float(c.stacked_low_h):
        info["reason"] = "not low"; return None, info
    centre, _, _ = footprint(B.corners)
    slabs = plate_slabs(B, centre)
    if len(slabs) < 6:
        info["reason"] = "no rim slabs"; return None, info
    m, d0 = S._raw(sim)
    _, gap_now = S.pad_state(m, d0)
    if abs(gap_now - RESET_GAP) > 0.003:
        info["reason"] = "unknown finger state"; return None, info
    R0 = quat_xyzw_to_mat(sc.site_quat)
    fa0 = np.r_[sc.finger_axis[:2], 0.0]; fa0 /= np.linalg.norm(fa0); fw0 = np.array([-fa0[1], fa0[0], 0.0]); ez = np.array([0.0, 0.0, 1.0])
    fing, hand = _local_points(sc, sim)
    gap_full = float(sc.pad_gap + 2 * max(0.0, S.Q_OPEN - sc.finger_q))
    to_w = lambda L: L[:, :1] * fa0 + L[:, 1:2] * fw0 + L[:, 2:3] * ez
    hand_w = to_w(hand)
    obs = posed.obstacles(boxes, skip={key, S.owner(key)})
    obs_t = posed.obstacles(replace(boxes, bodies={k: v for k, v in boxes.bodies.items() if S.owner(k).split("~")[0] == key}))
    margin = float(c.stacked_inner_margin); floor = float(boxes.support_z) + float(c.stacked_plate_floor)
    yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    base = np.asarray(ctx._base_xy(), float)
    cands = []
    for (cs, n, a, w, Ht, Hl, Hw) in slabs:
        u_r = np.r_[(cs[:2] - centre) / np.linalg.norm(cs[:2] - centre), 0.0]
        q = cs + a * (Hl - float(c.stacked_plate_inset))
        dyaw = float(wrap(np.arctan2(u_r[1], u_r[0]) - yaw0)); dyaw = (dyaw + np.pi / 2) % np.pi - np.pi / 2   # half-turn symmetric
        reach = float(np.linalg.norm(q[:2] - base))
        for beta in c.stacked_plate_pitches:
            for n_close, gap in CLOSE_FROM_RESET[::-1] + ((0, RESET_GAP),):
                if gap < 2 * Ht + 0.006:
                    continue
                cost = abs(np.degrees(dyaw)) + 0.3 * abs(70.0 - beta) + 200.0 * max(0.0, reach - 0.65) + 0.2 * 1000 * gap
                cands.append((cost, q, u_r, dyaw, beta, n_close, gap, Ht))
    cands.sort(key=lambda r: r[0])
    rows = []
    for cost, q, u_r, dyaw, beta, n_close, gap, Ht in cands[: int(c.stacked_plate_tries)]:
        info["tried"] += 1
        Rv = orientation_target(R0, dyaw, True)
        ax = np.cross(ez, u_r); ax /= np.linalg.norm(ax)
        sgn = 1.0 if float((Rv @ R0.T @ fa0) @ u_r) >= 0 else -1.0     # (pitched: + tilts the finger axis down along u)
        Rg = rodrigues(ax * np.radians(beta)) @ Rv
        M = (Rg @ R0.T).T
        shift = 0.5 * (gap_full - gap)
        fl = np.c_[fing[:, 0] - np.sign(fing[:, 0]) * shift, fing[:, 1:]]
        fw = to_w(fl)
        f_dir = Rg[:, 2]                                               # the approach axis (fingers' pointing direction)
        row = dict(beta=beta, gap_mm=round(1000 * gap, 1), deg=round(float(np.degrees(np.arctan2(u_r[1], u_r[0]))), 1))
        def pose_ok(p, chk_target=True):
            Wf = p + fw @ M; Wh = p + hand_w @ M; W = np.vstack([Wf, Wh])
            d_o = posed.clearance(W, obs)[0]
            if d_o < margin or float(W[:, 2].min()) < floor:
                return False, ("other", round(1000 * d_o, 1), round(1000 * (float(W[:, 2].min()) - floor), 1))
            if chk_target:
                d_t = posed.clearance(W, obs_t)[0]
                if d_t < 0.001:
                    return False, ("plate", round(1000 * d_t, 1))
            return True, None
        ok, why = pose_ok(q)
        if not ok:
            rows.append(dict(row, why=why)); continue
        L = float(c.stacked_plate_insert)
        bad = None
        for s in np.linspace(0.0, L, 7)[1:]:
            ok, why = pose_ok(q - f_dir * s)
            if not ok:
                bad = (round(1000 * s), why); break
        if bad:
            rows.append(dict(row, why=("insert",) + bad)); continue
        a_cl = arm_clearance(sim, q, Rg, skip={key, S.owner(key)}, contacts=True)[0]
        dd = mujoco.MjData(m); dd.qpos[:] = d0.qpos; dd.qvel[:] = 0.0
        ik = float(solve(m, dd, q, Rg))
        if a_cl < 0.003 or ik > 0.002:
            rows.append(dict(row, why=("arm", round(1000 * a_cl, 1), round(1000 * ik, 1)))); continue
        p_pre = q - f_dir * L
        g_pre = Grasp(target=key, xy=p_pre[:2].copy(), z=float(p_pre[2]), z_pre=float(p_pre[2]), finger_axis=u_r.copy(), width=2 * Ht,
                      height=float(B.hi[2] - B.lo[2]), top=float(B.hi[2]), yaw_delta=dyaw, contact_width=2 * Ht,
                      bounds=dict(kind="rim_plate", feasible=True, grasp_clear=True))
        try:
            pl = plan_grasp(nosup, key, replace(prm, open_gap=gap), ctx.var, grasp=g_pre)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(row, why=("plan", type(e).__name__))); continue
        Rs = pitched(pl.R, u_r, np.radians(beta))
        Rs[-1] = Rg
        n_in = max(4, int(np.ceil(L / float(c.stacked_plate_v))))
        sgrid = mj(np.arange(1, n_in + 1) / n_in)
        P_in = p_pre[None] + np.outer(sgrid, f_dir * L)
        P = np.vstack([pl.p, P_in]); R = np.concatenate([Rs, np.repeat(Rg[None], n_in, 0)])
        fpts = [(nm, qq) for nm, qq in posed.part_points(boxes) if not any(gp.name == nm and gp.finger for gp in boxes.gripper)]
        d_path, wpath = posed.path_clearance(pl.p, Rs, R0, fpts, obs, every=2)
        if d_path < margin:
            rows.append(dict(row, why=("approach", round(1000 * d_path, 1), str(wpath[2]) if wpath else ""))); continue
        g = replace(g_pre, xy=q[:2].copy(), z=float(q[2]), z_pre=float(p_pre[2]),
                    bounds=dict(g_pre.bounds, plate=dict(beta=beta, gap_mm=round(1000 * gap, 1), inset_mm=round(1000 * float(c.stacked_plate_inset)),
                                                         arm_mm=round(1000 * a_cl, 1), path_mm=round(1000 * d_path, 1), sgn=sgn)))
        plan = Plan(p=P, R=R, T_h=pl.T_h, T=len(P) - 1, stages=pl.stages, grasp=g, profile=pl.profile,
                    checks=dict(pl.checks, plate_insert_steps=n_in))
        info.update(chosen=dict(row, arm_mm=round(1000 * a_cl, 1), path_mm=round(1000 * d_path, 1), n_close=n_close), rows=rows[-6:])
        ctx.preshape = None if n_close == 0 else dict(cmd=1.0, steps=int(n_close), gap=float(gap), k0=None)
        return plan, info
    info.update(reason="no plate pinch", rows=rows[-8:])
    return None, info


def close_gate(ctx, skill, k, p) -> bool:
    """A stacked grasp's close command waits until the hand is within ctrl.stacked_close_tol (horizontally) of the
    grasp point, at most stacked_close_wait steps after the plan's arrival."""
    tol = float(getattr(ctx.ctrl, "stacked_close_tol", 0.0) or 0.0)
    if tol <= 0.0:
        return True
    g = skill.plan.grasp
    err = float(np.linalg.norm(np.asarray(p, float)[:2] - np.asarray(g.xy, float)[:2]))
    late = k >= skill.plan.T + int(ctx.ctrl.stacked_close_wait)
    info = ctx.stacked_info.setdefault("close_gate", dict(held=0))
    if err > tol and not late and getattr(ctx.ctrl, "s10_gate_pred", False):   # s10_gate_pred: the error predicted at
        from ...skills.stills10 import gate_predicted                            # the pads' contact
        if gate_predicted(ctx, skill, k, err, tol, p):
            info.update(err_mm=round(1000 * err, 2), k=int(k), late=False, pred=True)
            return True
    if err > tol and not late:
        info["held"] += 1
        return False
    info.update(err_mm=round(1000 * err, 2), k=int(k), late=bool(late and err > tol))
    return True


def support_push(sim, key, sup) -> np.ndarray:
    """Net contact force (N, world) that the support's bodies exert on the target's bodies at the current state (read-only)."""
    import mujoco
    m, d = S._raw(sim)
    key, sup = S.owner(key).split("~")[0], S.owner(sup).split("~")[0]
    out = np.zeros(3); f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        o1 = S._name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[int(m.geom_bodyid[c.geom1])]))
        o2 = S._name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[int(m.geom_bodyid[c.geom2])]))
        if {o1, o2} != {key, sup}:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        fw = np.asarray(c.frame).reshape(3, 3).T @ f6[:3]               # the force on geom2 from geom1 (normal from geom1 to geom2)
        out += fw if o2 == key else -fw
    return out


def slow_lift(ctx, pl) -> None:
    """ctrl.stacked_slow_lift (m/step, 0 off): after a stacked grasp the place path's first rise (until the held
    object's bottom is ctrl.stacked_slow_clear over the support's top) is re-timed to at most this speed, straight
    up from the grasp. Records pl.checks['stacked_slow_lift']."""
    from ...common.timing import mj
    v = float(getattr(ctx.ctrl, "stacked_slow_lift", 0.0) or 0.0)
    if v <= 0.0 or not ((getattr(ctx, "stacked_info", None) or {}).get("chosen")):
        return
    sup = ctx.stacked_info.get("support")
    sc = S.snapshot(ctx.env.sim)
    if sup not in sc.bodies or ctx.tkey not in sc.bodies:
        return
    H = max(0.0, float(sc.bodies[sup].hi[2]) + float(ctx.ctrl.stacked_slow_clear) - float(sc.bodies[ctx.tkey].lo[2]))
    P, R = np.asarray(pl.p, float), np.asarray(pl.R, float)
    rise = P[:, 2] - P[0, 2]
    idx = np.nonzero(rise >= H)[0]
    if H <= 0.0 or not len(idx):
        return
    j1 = int(idx[0])
    n = max(j1, int(np.ceil(1.5 * H / v)))                             # min-jerk peak speed 1.875 x the mean: about v at 1.5 H / v
    if n <= j1:
        return
    s = mj(np.arange(1, n + 1) / n)
    seg = P[0][None] + s[:, None] * (np.r_[P[0, :2], P[j1, 2]] - P[0])[None]
    seg[:, :2] = P[0, :2]
    rest = P[j1 + 1:].copy()
    un = float(getattr(ctx.ctrl, "stacked_unload", 0.0) or 0.0)
    if un > 0.0:                                                       # (a box in a bowl): the closed grip leaves the
        f = support_push(ctx.env.sim, ctx.tkey, sup)                   # box pressed against the bowl's wall; lifting drags the
        fh = f[:2]; nh = float(np.linalg.norm(fh))                     # light bowl by that friction. The rise also moves the hand
        if nh >= float(ctx.ctrl.stacked_unload_min_n):                 # `un` along the wall's horizontal push on the box (away from
            sh = un * fh / nh                                          # the wall), blended out over the next 10 steps of the path
            seg[:, :2] += s[:, None] * sh[None]
            w = np.clip(1.0 - np.arange(1, len(rest) + 1) / 10.0, 0.0, 1.0)
            rest[:, :2] += w[:, None] * sh[None]
        pl.checks["stacked_unload"] = dict(push_n=np.round(f, 2).tolist(), shift_mm=round(1000 * un, 1) if nh >= float(ctx.ctrl.stacked_unload_min_n) else 0.0)
    pl.p = np.vstack([P[:1], seg, rest])
    pl.R = np.concatenate([R[:1], np.repeat(R[:1], n, 0), R[j1 + 1:]])
    add = n - j1
    pl.T = len(pl.p) - 1; pl.t_d = int(pl.t_d) + add; pl.t_h = int(pl.t_h) + add
    pl.checks["stacked_slow_lift"] = dict(H_mm=round(1000 * H, 1), steps=n, was=j1)


def inner_first(planner, ctx, key):
    """ctrl.stacked_inner_first: a box (no rim) lying IN a movable support (its bottom more than 5 mm below the support's top)
    is planned with stacked_grasp's inner variant only, before PlaceGrasp's margin-ladder column search, which is slow in such
    scenes and finds no grasp there. None (the ordinary flow) when that does not apply or no inner grasp exists."""
    from ...common.grasp_rim import rim_points
    sup = movable_support(ctx, key)
    if sup is None:
        return None
    B, O = ctx.scene.bodies[key], ctx.scene.bodies[sup]
    if not (float(B.lo[2]) < float(O.hi[2]) - 0.005):
        return None
    ang, _, _, _ = rim_points(B, float(B.hi[2]))
    if len(ang) >= 6:
        return None                                                    # a rim object (a bowl in a bowl): not this path
    c0 = ctx.ctrl
    ctx.ctrl = replace(c0, stacked_preshape=True)
    r = None
    try:
        r = stacked_grasp(planner, ctx, key, inner_only=True)
    finally:
        if r is None:
            ctx.ctrl = c0
    if r is None and getattr(c0, "stacked_inner_no_fallback", False):  # no 3-D inner grasp for a box in the bowl: the column ladder
        from ...common.infeasible import PlanningInfeasible             # would pinch the wall:
        raise PlanningInfeasible(                                       # a planning rejection instead
            f"pick_and_place: no 3-D inner grasp for {key} in {sup}; needs a new skill",
            dict(primitive="pick_and_place", check="stacked_inner", target=key, needs_skill="stacked_inner_grasp", support=sup,
                 tried=(getattr(ctx, "stacked_info", None) or {}).get("tried"), depends_on=dict(stacked_inner_no_fallback=True)))
    if r is not None:
        r[4]["inner_first"] = True
    return r
