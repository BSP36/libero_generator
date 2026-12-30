"""caddy: pick an object out of a tight compartment (desk caddy).

`exposed_top` is the box grasp (common.approach.grasp_pose) searched over the object's exposed top: the grasp may rise as
far as the pads still cover `caddy_pad_overlap` of the object below its top, so the fingers stay above the compartment
walls. The vertical margin over fixture bodies is `caddy_fixture_margin_z` instead of margin_z; movable neighbours keep
the full margins.

Gate: ctrl.caddy_grasp (off by default), the ordinary grasp infeasible at every margin level, and the target enclosed by
a fixture (`enclosure`).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..common import scene as S
from ..common.profile import required_z
from ..common.geometry import footprint
from ..common.variation import scaled
from .scenes import inner_env


def fixture_roots(ctx, scene) -> set:
    """Owner keys of the env's fixtures present in the scene."""
    e = inner_env(ctx.env, "fixtures_dict")
    out = set()
    for n in getattr(e, "fixtures_dict", {}):
        try:
            out.add(S.owner(S.find_body(scene, n)).split("~")[0])
        except Exception:  # noqa: BLE001  (a fixture without a collision body in the snapshot)
            pass
    return out


def enclosure(scene, key: str, fixtures: set, wall_dist: float, tol: float = 0.005) -> dict | None:
    """The fixture walls around the target: for each horizontal axis (the footprint's principal axes, then the world
    x / y axes), the nearest fixture geom box on each side within wall_dist of the footprint that rises above the
    target's mid height and overlaps it along the other axis. None unless both sides of at least one axis are
    walled. Returns {axis i: (gap -, gap +, wall top -, wall top +)} (i = 0 / 1: footprint axes, 2 / 3: world x / y)."""
    B = scene.bodies[key]
    c, axes, widths = footprint(B.corners)
    zmid = 0.5 * (B.lo[2] + B.hi[2])
    frames = [(axes[0], axes[1], widths[0], widths[1]), (axes[1], axes[0], widths[1], widths[0])]
    rel_t = B.corners[:, :2] - c
    for e in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        o = np.array([-e[1], e[0]])
        frames.append((e, o, float(np.ptp(rel_t @ e)), float(np.ptp(rel_t @ o))))
    side = {}
    for k, O in scene.bodies.items():
        if k == key or S.owner(k).split("~")[0] not in fixtures or O.hi[2] <= zmid or O.lo[2] >= B.hi[2]:
            continue
        rel = O.corners[:, :2] - c
        for i, (a, b, wa, wb) in enumerate(frames):
            ma = 0.5 * ((rel_t @ a).max() + (rel_t @ a).min()) if i >= 2 else 0.0   # world axes: the extent's middle
            mb = 0.5 * ((rel_t @ b).max() + (rel_t @ b).min()) if i >= 2 else 0.0
            pa, pb = rel @ a - ma, rel @ b - mb
            if pb.max() < -0.5 * wb or pb.min() > 0.5 * wb:
                continue                                           # no overlap along the other axis
            for sgn in (-1, 1):
                d = (sgn * pa).min() - 0.5 * wa                     # gap from the footprint's face to the box's near face
                if -tol <= d <= wall_dist:
                    cur = side.get((i, sgn))
                    if cur is None or d < cur[0]:
                        side[(i, sgn)] = (float(d), float(O.hi[2]), k)
    walled = [i for i in range(4) if (i, -1) in side and (i, 1) in side]
    if not walled:
        return None
    return {i: (side[(i, -1)][0], side[(i, 1)][0], side[(i, -1)][1], side[(i, 1)][1]) for i in walled}


def _fixture_scene(scene, fixtures: set, dz: float):
    """Planning copy with every fixture body's top lowered by dz (its vertical margin becomes margin_z - dz in required_z)."""
    if dz <= 0.0:
        return scene
    out = {}
    for k, B in scene.bodies.items():
        if S.owner(k).split("~")[0] in fixtures:
            hi = B.hi.copy(); hi[2] -= dz
            cr = B.corners.copy(); cr[:, 2] = np.minimum(cr[:, 2], hi[2])
            B = replace(B, hi=hi, corners=cr)
        out[k] = B
    return replace(scene, bodies=out)


def _fixture_margins(scene, fixtures: set, margin_xy_fixture: float, margin_xy: float):
    """Planning copy with Body.margin_dxy so that fixture bodies keep margin_xy_fixture horizontally (movable bodies: margin_xy)."""
    d = margin_xy_fixture - margin_xy
    return replace(scene, bodies={k: (replace(B, margin_dxy=d) if S.owner(k).split("~")[0] in fixtures else B)
                                  for k, B in scene.bodies.items()})


def _aperture_scene(scene, d: float):
    """The fingers' parts as they are with the pads opened only to (full opening - 2 d): eu shrunk by d."""
    if d <= 0.0:
        return scene
    return replace(scene, gripper=[replace(p, eu=max(p.eu - d, 0.0)) if p.finger else p for p in scene.gripper])


def exposed_top(ctx, boxes, key: str, base):
    """(grasp, planning parameters, planning scene, info) of the exposed-top box grasp, or (None, None, None, info).

    Search: finger axis = the footprint's thin axis turned by caddy_skews, grasp point = the footprint centre moved
    along the long axis by caddy_offsets; per pose the lowest grip-site height whose hand and fingers clear every
    other body, admissible when the pads still cover caddy_pad_overlap of the object. When nothing fits the full
    opening, the pads open only to each of caddy_apertures that the object fits with caddy_width_margin."""
    from ..common.approach import Grasp
    from ..common.rotation import rot2, wrap
    c = ctx.ctrl
    fixtures = fixture_roots(ctx, boxes)
    enc = enclosure(boxes, key, fixtures, c.caddy_wall_dist)
    info = dict(enclosure=None if enc is None else {str(i): [round(1000 * v, 1) if j < 2 else round(v, 4) for j, v in enumerate(e)]
                                                    for i, e in enc.items()})
    if enc is None:
        info["reason"] = "not enclosed"
        return None, None, None, info
    prm = scaled(base, ctx.var["speed"])
    sc = _fixture_scene(boxes, fixtures, max(0.0, prm.margin_z - c.caddy_fixture_margin_z))
    sc = _fixture_margins(sc, fixtures, c.caddy_fixture_margin_xy, prm.margin_xy)
    B = sc.bodies[key]
    centre, axes, widths = footprint(B.corners)
    i = int(np.argmin(widths)); thin = axes[i] / np.linalg.norm(axes[i]); major = axes[1 - i] / np.linalg.norm(axes[1 - i])
    top = float(B.hi[2])
    pads = [p for p in sc.gripper if p.finger and p.radius < 0.04] or [p for p in sc.gripper if "pad" in p.name] or \
        [p for p in sc.gripper if p.finger]
    pad_lo = min(p.z_lo for p in pads)
    palm = min((p.z_lo for p in sc.gripper if not p.finger), default=0.06)
    z_palm = top + prm.palm_clear - palm
    z_floor = sc.support_z + prm.floor_clear - sc.tip_dz
    full = prm.open_gap or (sc.pad_gap + 2 * max(0.0, S.Q_OPEN - sc.finger_q))
    xy_c = B.corners[:, :2] - centre
    fa0 = sc.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    reach = max(0.0, 0.5 * widths[1 - i] - 0.012)
    offs = [o for o in c.caddy_offsets if abs(o) <= reach + 1e-9]
    rows = []
    for ap in (full,) + tuple(a for a in c.caddy_apertures if a < full):
        scA = _aperture_scene(sc, 0.5 * (full - ap))
        for sk in c.caddy_skews:
            u = rot2(thin, np.radians(sk)); u = u / np.linalg.norm(u)
            proj = xy_c @ u; width = float(proj.max() - proj.min())
            if width + (prm.width_margin if ap == full else c.caddy_width_margin) > ap:
                continue
            for off in offs:
                cxy = centre + major * off
                probe = Grasp(target=key, xy=cxy, z=top, z_pre=top, finger_axis=np.r_[u, 0.0], width=width, height=float(B.hi[2] - B.lo[2]),
                              top=top, yaw_delta=0.0)
                rz, who = required_z(scA, probe, cxy, u, prm)
                z = float(max(rz, z_palm, z_floor))
                ov = top - (z + pad_lo)
                if ov < c.caddy_pad_overlap:
                    continue
                cost = (-c.caddy_w_overlap * 1000 * min(ov, c.caddy_overlap_sat) + c.caddy_w_offset * 1000 * abs(off)
                        + c.caddy_w_skew * abs(sk) + c.caddy_w_aperture * 1000 * (full - ap))
                rows.append((cost, ap, sk, off, u, width, cxy, z, ov, who))
    info["candidates"] = len(rows)
    if not rows:
        info["reason"] = "no exposed-top grasp"
        return None, None, None, info
    cost, ap, sk, off, u, width, cxy, z, ov, who = min(rows, key=lambda r: r[0])
    dy = float(wrap(np.arctan2(u[1], u[0]) - yaw0))
    if dy > np.pi / 2:                                                 # half-turn symmetric: the smaller wrist turn
        dy -= np.pi; u = -u
    elif dy < -np.pi / 2:
        dy += np.pi; u = -u
    info.update(feasible=True, aperture_mm=round(1000 * ap, 1), full_mm=round(1000 * full, 1), skew_deg=sk, offset_mm=round(1000 * off, 1),
                yaw_deg=round(float(np.degrees(dy)), 1), width_mm=round(1000 * width, 1), z=round(z, 4), pad_overlap_mm=round(1000 * ov, 1),
                binding=who, cost=round(float(cost), 2))
    g = Grasp(target=key, xy=np.asarray(cxy, float), z=z, z_pre=float(max(z, top + prm.margin_z - sc.tip_dz)), finger_axis=np.r_[u, 0.0],
              width=width, contact_width=width, height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=dy,
              bounds=dict(kind="box", feasible=True, grasp_clear=True, z_floor=float(z_floor), z_palm=float(z_palm),
                          finger_overlap=float(top - (z + sc.tip_dz)), gap_open=float(ap), widths=list(map(float, widths)),
                          grasp_binding="", caddy=dict(info)))
    if any(getattr(prm, "grasp_perturb", ()) or ()):                 # test only: the robustness sweep (PlanParams.grasp_perturb)
        from ..common.approach import _perturbed
        g = _perturbed(g, prm.grasp_perturb, sc, prm)
    if ap < full:
        ctx.caddy_aperture = float(ap)                                 # the approach holds the pads at this gap (aperture_command)
    return g, base, _aperture_scene(sc, 0.5 * (full - ap)), info


def aperture_command(ctx, gap: float) -> float:
    """Gripper command before the close while a reduced aperture is planned (ctx.caddy_aperture): open (-1) below the aperture
    minus caddy_ap_band, close (+1) above it plus the band, hold (0) in between (the Panda gripper integrates the sign of
    the command, so 0 keeps the fingers where they are)."""
    ap = getattr(ctx, "caddy_aperture", None)
    if ap is None:
        return -1.0
    band = float(ctx.ctrl.caddy_ap_band)
    return -1.0 if gap < ap - band else (1.0 if gap > ap + band else 0.0)


def exposed_top_plan(ctx, key: str):
    """TopGrasp (pick_and_drop) entry: (approach plan, info) of the exposed-top grasp, or (None, info). The planning scene keeps
    only the target whole (TopGrasp's own scene keeps the destination whole too, and the destination may be the caddy itself)."""
    from ..common.approach import plan_grasp
    from .base import planning_scene
    sc = planning_scene(ctx.env.sim, ctx.scene, {key}, "on")
    g, prm, sc2, info = exposed_top(ctx, sc, key, ctx.prm)
    if g is None:
        return None, info
    return plan_grasp(sc2, key, prm, ctx.var, grasp=g), info


def _base_xy(ctx):
    import mujoco
    m, d = S._raw(ctx.env.sim)
    return d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")][:2].copy()


def rim_plan(ctx, key: str):
    """TopGrasp (pick_and_drop) entry for a hollow object that no top grasp fits: pick_and_place's rim grasp
    (common.grasp_rim.rim_grasp_pose with pick_and_place's rim defaults), full margins, then the margin levels.
    Returns (plan, info) or (None, info); sets ctx.grasp_kind = "rim" on success."""
    from ..common.approach import plan_grasp
    from ..common.grasp_rim import rim_grasp_pose
    from ..primitives.pick_and_place.params import CtrlParams as PP
    from .scenes import fine_planning_scene
    pc = PP()
    sc_ctx = type("C", (), {})(); sc_ctx.env = ctx.env; sc_ctx.prm = ctx.prm; sc_ctx.ctrl = pc   # pick_and_place's scene options
    boxes = S.tables_as_support(fine_planning_scene(sc_ctx, ctx.scene, keep={key}))
    rim_sc = S.tables_as_support(fine_planning_scene(sc_ctx, ctx.scene, keep={key}, split=False))
    info = dict(kind="rim")
    for level in pc.margin_levels:
        prm = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
        prm_s = scaled(prm, ctx.var["speed"])
        g = rim_grasp_pose(rim_sc, key, replace(prm_s, palm_clear=pc.rim_palm_clear), yaw_pref=ctx.var["yaw"], obstacles=boxes,
                           depth=pc.rim_depth, palm_clear=pc.rim_palm_clear, base_xy=_base_xy(ctx), w_reach=pc.rim_w_reach,
                           reach_soft=pc.rim_reach_soft, w_far=pc.rim_w_far, radius_bias=pc.rim_radius_bias,
                           snap_normals=pc.rim_snap_normals, handle_clear=pc.rim_handle_clear, handle_offsets=pc.rim_handle_offsets,
                           w_offset=pc.rim_w_offset, handle_w_rot=pc.rim_handle_w_rot)
        if g is None:
            info["reason"] = "no rim"
            return None, info
        if g.bounds.get("feasible", False):
            info.update(level=level, rim_deg=g.bounds.get("rim_deg"), yaw_deg=round(float(np.degrees(g.yaw_delta)), 1))
            ctx.grasp_kind = "rim"
            return plan_grasp(boxes, key, replace(prm, palm_clear=pc.rim_palm_clear), ctx.var, grasp=g), info
    info["reason"] = "no admissible rim angle"
    return None, info


def infeasible(target: str, info: dict):
    """ctrl.caddy_no_fallback: the target is enclosed by a fixture's walls and no exposed-top grasp fits: raise PlanningInfeasible
    (needs_skill "caddy_grasp") instead of flying the margin-0.3 fallback that closes on air (as drawer_no_fallback)."""
    from ..common.infeasible import PlanningInfeasible
    raise PlanningInfeasible(f"caddy: no exposed-top grasp for {target} in its compartment ({info.get('reason')}); needs a new skill",
                             dict(primitive="pick", check="caddy_grasp", target=target, needs_skill="caddy_grasp",
                                  enclosure=info.get("enclosure"), depends_on=dict(caddy_no_fallback=True)))


def compartment_interior(snap, region, dest_key: str):
    """(lo, hi) world box of the free interior of the compartment whose contain region is `region` (common.enclosure.interior_box
    cast from the region's centre, 20 mm above its floor, against the destination body's own geoms: its walls and floor), or None.
    The contain region's site box (LIBERO) is smaller than the real interior (the caddy's right compartment: 124 mm vs 126 x 129 mm)."""
    from ..common.enclosure import interior_box
    lo, hi = region
    pt = np.r_[0.5 * (lo[:2] + hi[:2]), float(lo[2]) + 0.02]
    sc = S.split_large(snap, keep=set(), max_extent=0.0)
    enc = interior_box(sc, pt, keys={S.owner(dest_key)})
    if enc is None or not np.all(np.isfinite(enc.lo[:2])) or not np.all(np.isfinite(enc.hi)):
        return None
    q = np.array([[a, b] for a in (enc.lo[0], enc.hi[0]) for b in (enc.lo[1], enc.hi[1])])
    W = enc.world(np.c_[q, np.zeros(4)])
    z0 = float(enc.world(np.r_[0.0, 0.0, enc.lo[2]])[0, 2]); z1 = float(enc.world(np.r_[0.0, 0.0, enc.hi[2]])[0, 2])
    return np.r_[W[:, :2].min(0), z0], np.r_[W[:, :2].max(0), z1]


def lowered_release(skill, snap, prm):
    """LiftArcDrop.start (ctrl.caddy_lower): when the held object does not fit the contain region's site box, fit it
    into the compartment's real interior (compartment_interior) with caddy_lower_wall to spare and carry it in with
    the plunge transport against that interior (plunge_depth 'deep').
    Returns (site goal xy, yaw turn, interior (lo, hi), planning parameters, info) or None."""
    from ..common.carry import held_part_obb
    from ..common.geometry import _rect_inside
    from ..common.rotation import rot2
    ctx = skill.ctx; c = ctx.ctrl
    dkey = S.find_body_prefix(snap, skill.dest)
    box = compartment_interior(snap, skill.region, dkey)
    if box is None:
        skill.caddy_lower_info = dict(reason="no interior"); return None
    lo, hi = box; ctr = 0.5 * (lo[:2] + hi[:2])
    part = held_part_obb(snap, ctx.tkey, snap.site_pos); u0 = snap.finger_axis[:2] / max(np.linalg.norm(snap.finger_axis[:2]), 1e-9)
    wall = float(c.caddy_lower_wall)
    a0 = float(np.arctan2(u0[1], u0[0])) + float(part.rot)            # the held rectangle's axis now
    exact = [float(np.arctan2(np.sin(t - a0), np.cos(t - a0))) for t in (0.0, np.pi / 2, np.pi, -np.pi / 2)]   # its axis on x / y
    for o in sorted(list(np.radians(np.arange(-90, 91, 5))) + exact, key=abs):
        d = (o + np.pi / 2) % np.pi - np.pi / 2
        u = rot2(u0, d); w = np.array([-u[1], u[0]])
        off = part.du * u + part.dw * w
        if _rect_inside(ctr, rot2(u, part.rot), part.eu + wall, part.ew + wall, lo, hi):
            info = dict(interior=[np.round(lo, 4).tolist(), np.round(hi, 4).tolist()], yaw_deg=round(float(np.degrees(d)), 1),
                        held_mm=[round(2000 * part.eu, 1), round(2000 * part.ew, 1)])
            return ctr - off, float(d), (lo, hi), replace(prm, place="plunge", plunge_depth="deep", plunge_wall=wall), info
    skill.caddy_lower_info = dict(reason="does not fit", interior=[np.round(lo, 4).tolist(), np.round(hi, 4).tolist()],
                                  held_mm=[round(2000 * part.eu, 1), round(2000 * part.ew, 1)], wall_mm=1000 * wall)
    return None


def internal_top(ctx, boxes, key: str, base):
    """(grasp, planning parameters, planning scene, info) of the internal grasp of a hollow object enclosed by a
    fixture's walls, or (None, None, None, info). The fingers come down closed into the object's mouth, then open
    until their outer faces press the inner wall; the chain's gripper commands are mirrored (SkillChain.gripper,
    ctx.caddy_internal). Admissible: the closed fingers fit the mouth with caddy_int_clear per side, the fingertips
    reach caddy_int_depth below the rim and stay caddy_int_floor above the inner bottom. Finger axis: along the
    handle when there is one, else the smallest wrist turn."""
    from ..common.approach import Grasp
    from ..common.grasp_rim import rim_points, wall_radius
    from ..common.rotation import wrap
    c = ctx.ctrl
    fixtures = fixture_roots(ctx, boxes)
    enc = enclosure(boxes, key, fixtures, c.caddy_wall_dist)
    info = dict(kind="internal", enclosure=None if enc is None else True)
    if enc is None:
        info["reason"] = "not enclosed"; return None, None, None, info
    B = boxes.bodies[key]; top = float(B.hi[2])
    ang, rad, centre, handles = rim_points(B, top)
    if len(ang) < 6:
        info["reason"] = "no rim"; return None, None, None, info
    prm = scaled(base, ctx.var["speed"])
    full = prm.open_gap or (boxes.pad_gap + 2 * max(0.0, S.Q_OPEN - boxes.finger_q))
    sc = _fixture_scene(boxes, fixtures, max(0.0, prm.margin_z - c.caddy_fixture_margin_z))
    sc = _fixture_margins(sc, fixtures, c.caddy_fixture_margin_xy, prm.margin_xy)
    sc = S.refine_fingers(sc, ctx.env.sim)                             # fingers as tip / base bands (the tips are thinner)
    scC = _aperture_scene(sc, 0.5 * full)                              # ... closed
    fa0 = sc.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    dxy = _dest_xy(ctx, centre) if c.caddy_int_axis == "dest" else None
    if dxy is not None:                                                # the contact line along the carry: its accelerations do
        u = dxy / np.linalg.norm(dxy)                                  # not swing the object about the line (a carry across it loses it)
    elif len(handles):
        th = float(np.mean(np.unwrap(handles))); u = np.array([np.cos(th), np.sin(th)])
    else:
        u = fa0 / np.linalg.norm(fa0)
    rw = [wall_radius(B, centre, sg * u, top - c.caddy_int_depth, top) for sg in (1.0, -1.0)]
    rw += [wall_radius(B, centre, sg * np.array([-u[1], u[0]]), top - c.caddy_int_depth, top) for sg in (1.0, -1.0)]
    rw = [r for r in rw if r is not None and r > 0.0]
    r_in = (min(rw) if rw else float(np.median(rad))) - c.caddy_int_wall   # the wall's mid-surface radius minus its half thickness
    dy = float(wrap(np.arctan2(u[1], u[0]) - yaw0))
    if dy > np.pi / 2:
        dy -= np.pi; u = -u
    elif dy < -np.pi / 2:
        dy += np.pi; u = -u
    probe = Grasp(target=key, xy=np.asarray(centre, float), z=top, z_pre=top, finger_axis=np.r_[u, 0.0], width=0.0,
                  height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=dy)
    rz, who = required_z(scC, probe, probe.xy, u, prm)
    tip = min(p.z_lo for p in scC.gripper if p.finger)
    z_floor = float(B.lo[2]) + c.caddy_int_bottom + c.caddy_int_floor - tip
    z = float(max(rz, z_floor))
    depth = top - (z + tip)
    inside = [p for p in scC.gripper if p.finger and z + p.z_lo < top]   # the closed finger parts that enter the mouth
    half = max((p.eu for p in inside), default=0.0)
    diag = max((float(np.hypot(p.eu, p.ew)) for p in inside), default=0.0)
    gap_need = 2.0 * max(0.0, r_in - half)
    info.update(r_in_mm=round(1000 * r_in, 1), wall_r_mm=[round(1000 * r, 1) for r in rw], z=round(z, 4), depth_mm=round(1000 * depth, 1),
                binding=who, inside=[p.name for p in inside], closed_half_mm=round(1000 * half, 1), gap_need_mm=round(1000 * gap_need, 1),
                yaw_deg=round(float(np.degrees(dy)), 1))
    if depth < c.caddy_int_depth:
        info["reason"] = "fingers cannot reach into the mouth"; return None, None, None, info
    if half + c.caddy_int_clear > r_in or diag + 0.5 * c.caddy_int_clear > r_in:
        info["reason"] = "closed fingers do not fit the mouth"; return None, None, None, info
    if gap_need > full - 0.002:
        info["reason"] = "mouth wider than the opening"; return None, None, None, info
    info["feasible"] = True
    g = Grasp(target=key, xy=np.asarray(centre, float), z=z, z_pre=float(max(z, top + prm.margin_z - sc.tip_dz)), finger_axis=np.r_[u, 0.0],
              width=0.0, contact_width=0.0, height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=dy,
              bounds=dict(kind="internal", feasible=True, grasp_clear=True, finger_overlap=float(depth), gap_open=0.0,
                          grasp_binding="", caddy=dict(info)))
    if any(getattr(prm, "grasp_perturb", ()) or ()):                 # test only: the robustness sweep (du, dw, dz, dyaw)
        du, dw, dz, dyaw = (float(x) for x in prm.grasp_perturb)
        from ..common.rotation import rot2
        t = np.array([-u[1], u[0]]); u2 = rot2(u, np.radians(dyaw))
        g = replace(g, xy=g.xy + du * u + dw * t, z=float(g.z + dz), finger_axis=np.r_[u2, 0.0], yaw_delta=float(g.yaw_delta + np.radians(dyaw)),
                    bounds=dict(g.bounds, perturb=[du, dw, dz, dyaw]))
    ctx.caddy_internal = True
    if c.caddy_int_accel < 1.0:                                        # the carry at a gentler acceleration (approach unchanged)
        ctx._carry_prm = replace(ctx.prm, a_max=ctx.prm.a_max * c.caddy_int_accel)
    return g, base, scC, info


def _dest_xy(ctx, centre):
    """Horizontal vector from `centre` to the destination's goal point (an On site / object or an In contain region), or None."""
    dest = getattr(ctx, "dest", None)
    if not dest:
        return None
    xy = None
    try:
        from .place_on import resolve_destination
        xy = np.asarray(resolve_destination(ctx.env, ctx.scene, dest)[1], float)
    except Exception:  # noqa: BLE001
        from ..common.regions import contain_region
        r = contain_region(ctx.env, dest)
        if r is not None:
            xy = 0.5 * (np.asarray(r[0], float)[:2] + np.asarray(r[1], float)[:2])
    if xy is None:
        return None
    v = xy - np.asarray(centre, float)[:2]
    return v if np.linalg.norm(v) > 0.02 else None


def internal_plan(ctx, key: str):
    """TopGrasp (pick_and_drop) entry of internal_top: (approach plan, info) or (None, info)."""
    from ..common.approach import plan_grasp
    from .base import planning_scene
    sc = planning_scene(ctx.env.sim, ctx.scene, {key}, "on")
    g, prm, sc2, info = internal_top(ctx, sc, key, ctx.prm)
    if g is None:
        return None, info
    ctx.grasp_kind = "internal"
    return plan_grasp(sc2, key, prm, ctx.var, grasp=g), info
