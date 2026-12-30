"""Tilted handle insert: grasp the mug's handle with the hand already tilted `handle_tilt` about the finger axis, carry it
into the enclosure in that posture, release, and back out of the opening while levelling the hand.

Planning models: the gripper parts come from the episode-start snapshot and are posed with the planned orientation
(common.posed); the held object's geom boxes move rigidly with the site; the wrist links are checked with
common.arm.arm_clearance at the grasp and release.
"""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import Grasp, Plan, orientation_target
from ...common.paths import blend, concat, linear
from ...common.rotation import quat_xyzw_to_mat, rodrigues, wrap
from ...common.timing import axis_limits
from .handle import handle_geometry


def _subset_obstacles(B, keep_idx):
    C, E, H, K = [], [], [], []
    for i in keep_idx:
        c, e, h = posed.obb(B.corners[8 * i: 8 * i + 8]); C.append(c); E.append(e); H.append(h); K.append(f"{B.name}~{i}")
    return np.array(C), np.array(E), np.array(H), K


def tilted(Rv: np.ndarray, t: np.ndarray, lean: np.ndarray, tilt: float) -> np.ndarray:
    """Rv (approach axis down, finger axis t) turned by `tilt` (rad) about t so that the approach axis leans toward `lean`
    (horizontal unit vector)."""
    for s in (1.0, -1.0):
        Rg = rodrigues(np.r_[t[:2], 0.0] * s * tilt) @ Rv
        if float(Rg[:2, 2] @ lean[:2]) > 0.0:
            return Rg
    return Rg


def hand_mesh_points(sim, spacing: float = 0.004, geom: str = "gripper0_hand_collision"):
    """Surface samples of the hand's collision mesh (triangles sampled every ~`spacing`) relative to the grip site,
    world axes at the current orientation: the part frame of common.posed."""
    import mujoco
    m, d = S._raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom)
    mid = m.geom_dataid[g]; va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]; fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    V = m.mesh_vert[va:va + vn] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - sp
    pts = [V]
    for f in m.mesh_face[fa:fa + fn]:
        A, B, C = V[f[0]], V[f[1]], V[f[2]]
        n = int(np.ceil(max(np.linalg.norm(B - A), np.linalg.norm(C - A), np.linalg.norm(C - B)) / spacing))
        if n < 2:
            continue
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij"); ok = (i + j) <= n
        u, v = i[ok] / n, j[ok] / n
        pts.append(A + np.outer(u, B - A) + np.outer(v, C - A))
    return np.vstack(pts)


class Checker:
    """Posed clearances of the open gripper around the handle: the hand (no fingers) against everything incl. the object,
    the open fingers (one block spanning the gap, which holds the handle) against everything but the object, and against
    the object's pieces other than the handle (the fingertips must not reach the wall)."""

    def __init__(self, hand: S.Scene, R0, boxes: S.Scene, key: str, handle_idx, mesh: np.ndarray):
        self.R0 = R0
        op = posed.part_points(hand, closed=False, spacing=0.006)
        self.hand = [("gripper0_hand_collision:mesh", mesh)]
        self.fingers = [(n, q) for n, q in op if "finger" in n or "pad" in n]
        self.all = posed.obstacles(boxes)
        self.other = posed.obstacles(boxes, skip={key})
        B = boxes.bodies[key]
        self.wall = _subset_obstacles(B, [i for i in range(len(B.geoms)) if i not in set(handle_idx)])

    def open_clear(self, P, Rs, every=1):
        """(hand vs all, fingers vs others, fingers vs wall) as (mm, binding) tuples."""
        return (posed.path_clearance_exact_fast(P, Rs, self.R0, self.hand, self.all, every),
                posed.path_clearance_exact_fast(P, Rs, self.R0, self.fingers, self.other, every),
                posed.path_clearance_exact_fast(P, Rs, self.R0, self.fingers, self.wall, every))


def tilted_parts(ctx, closed: bool):
    """Gripper model of the tilted skills (start-snapshot frame): the hand's mesh samples and the finger / pad boxes (closed:
    together on the site plane; open: one block spanning the gap)."""
    tm = ctx.tilt_models
    fingers = [(n, q) for n, q in posed.part_points(tm["hand"], closed=closed, spacing=0.006 if not closed else 0.008)
               if "finger" in n or "pad" in n]
    return [("gripper0_hand_collision:mesh", tm["mesh"])] + fingers


def _yaw_choice(sim, R0, g0, t, lean, tilt):
    """Of the two hand yaws that put the finger axis along t (half-turn apart), the one whose tilted grasp pose the arm
    reaches with the smaller joint motion (common.arm.solve from the current joints; the turn the vertical grasp's
    wrist-neutral rule picks can swing joints 5 and 7 widely once tilted).
    Returns (vertical orientation with that yaw, the yaw turn, info)."""
    import mujoco
    from ...common.arm import ARM_JOINTS, solve
    m, d0 = S._raw(sim)
    qa = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
    q0 = d0.qpos[qa].copy()
    out = []
    for yd in (g0.yaw_delta, g0.yaw_delta - np.sign(g0.yaw_delta or 1.0) * np.pi):
        Rv = orientation_target(R0, yd, True); Rg = tilted(Rv, t, lean, tilt)
        d = mujoco.MjData(m); d.qpos[:] = d0.qpos; d.qvel[:] = 0.0
        err = solve(m, d, np.r_[g0.xy, g0.z], Rg)
        dq = float(np.sum(np.abs(d.qpos[qa] - q0)))
        out.append((dq + (10.0 if err > 0.005 else 0.0), yd, Rv, round(dq, 2), round(1000 * err, 1)))
    best = min(out, key=lambda x: x[0])
    return best[2], best[1], dict(yaw_delta_deg=round(float(np.degrees(best[1])), 1),
                         options=[dict(yaw_delta_deg=round(float(np.degrees(o[1])), 1), joint_motion=o[3], ik_err_mm=o[4]) for o in out])


def plan_grasp_tilted(ctx, target: str, dest: str, c, prm):
    """(Plan, info) of the tilted handle grasp, or (None, info) when no candidate passes (the caller falls back to the
    vertical handle grasp). prm: speed-scaled planning parameters."""
    from ...common.arm import arm_clearance
    from .enclosure import find_enclosure
    from .handle import handle_grasp
    sim = ctx.env.sim
    snap = ctx.scene
    key = S.find_body(snap, target)
    boxes = S.tables_as_support(S.refine_hand(S.split_large(snap, keep={key}, max_extent=0.0), sim))
    g0 = handle_grasp(boxes, target, prm, c)                        # the vertical grasp: finger axis, yaw choice, handle data
    info = dict(tilt_deg=c.handle_tilt)
    if g0 is None or not g0.bounds.get("wall_ok", False):
        info["reject"] = "no handle"; return None, info
    B = boxes.bodies[key]
    hg = handle_geometry(B, float(B.hi[2]))
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    u3 = np.r_[u, 0.0]; t = np.array([-u[1], u[0], 0.0])
    E = find_enclosure(ctx.env, snap, dest)
    turn = float(np.degrees(abs(wrap(np.arctan2(E.out[1], E.out[0]) - np.arctan2(u[1], u[0])))))
    info["carry_turn_deg"] = round(turn, 1)
    if turn > c.tilt_max_turn:                                      # the handle does not face the opening: the carry would turn
        info["reject"] = "handle not facing the opening"; return None, info     # the tilted hand about the vertical
    R0 = quat_xyzw_to_mat(snap.site_quat)
    Rv, yaw_delta, info["yaw"] = _yaw_choice(sim, R0, g0, t, -u3, np.radians(c.handle_tilt))
    hand = S.refine_fingers(S.refine_hand(snap, sim), sim)
    mesh = hand_mesh_points(sim)
    chk = Checker(hand, R0, boxes, key, idx, mesh)
    ctx.tilt_models = dict(hand=hand, R0=R0, mesh=mesh)             # the later tilted skills pose these (vertical-hand) parts
    closed = tilted_parts(ctx, closed=True)
    p0 = snap.site_pos.copy()
    tried = []
    chosen = None; best = None
    # the smallest tilt whose deepest release (expected from the grasp: the object moves rigidly with the site) puts the
    # handle door_margin inside the opening plane: the 20 cm wide hand fits the 21 cm opening only with ~3 mm a side, so the
    # hand stays outside and only the tilt lets the fingertips (and the handle they hold) reach past the opening plane
    for tilt in np.arange(c.handle_tilt, c.tilt_max + 1e-6, c.tilt_step):
        Rg = tilted(Rv, t, -u3, np.radians(tilt))
        a = Rg[:, 2]                                                # approach axis (fingertips lead)
        for inset, depth in c.tilt_grips:
            pad = np.r_[centre + (r_out - inset) * u + t_mid * t[:2], h_top - depth]
            pg = pad + a * snap.pad_center_dz
            if pg[2] - (snap.support_z + snap.tip_dz) < 0.0:
                continue
            (ch, wh), (cf, wf), (cw, ww) = chk.open_clear(pg[None], Rg[None])
            row = dict(tilt=float(tilt), inset=inset, depth=depth, hand_mm=round(1000 * ch, 1), fingers_mm=round(1000 * cf, 1),
                       wall_mm=round(1000 * cw, 1), binding=(wh if ch < c.tilt_margin else wf if cf < c.tilt_margin else ww))
            tried.append(row)
            if not (ch >= c.tilt_margin and cf >= c.tilt_margin and cw >= c.tilt_wall_margin):
                continue
            exp = expected_release(E, B, hg, pg, Rg, closed, R0, chk.other, c)
            row["inside_mm"] = None if exp is None else exp["handle_inside_mm"]
            if exp is None:
                continue
            arm, aw = arm_clearance(sim, pg, Rg, skip={key}, contacts=True)
            row["arm_mm"] = round(1000 * arm, 1)
            if arm < c.tilt_arm_margin:
                continue
            cand = (float(tilt), inset, depth, pad, pg, Rg, exp)
            if best is None or exp["handle_inside_mm"] > best[6]["handle_inside_mm"]:
                best = cand
            if exp["handle_inside_mm"] >= 1000 * c.door_margin:
                chosen = cand; break
        if chosen is not None:
            break
    info["tried"] = tried
    if chosen is None:
        info["reject"] = "no tilt puts the handle inside" if best is not None else "no admissible tilted grasp"
        return None, info
    tilt, inset, depth, pad, pg, Rg, exp = chosen
    if any(getattr(c, "tilt_perturb", ())):                          # test only: the grasp shifted (radial along the handle, across
        dr, dt, dz, dyaw = c.tilt_perturb                           # it = finger axis, z m; yaw deg about the vertical through the pad)
        sh = dr * u3 + dt * t + np.array([0.0, 0.0, dz])
        Rz = rodrigues(np.array([0.0, 0.0, np.radians(dyaw)]))
        pg = pad + sh + Rz @ (pg - pad); Rg = Rz @ Rg; pad = pad + sh
        info["perturb"] = list(c.tilt_perturb)
    a = Rg[:, 2]
    info.update(tilt_deg=tilt, expected=exp)
    # approach: a free move to the pre-grasp pose (pre_d back along the approach axis), turned on the way, then in along the
    # approach axis; joined (common.paths.blend) as far as the clearances allow
    pp = pg - a * c.tilt_pre
    vh, ah = axis_limits(prm, pp - p0)
    A = linear(p0, R0, pp, Rg, vh, ah, w=prm.w_max)
    Bm = linear(pp, Rg, pg, Rg, c.tilt_v_in, prm.a_max)
    pieces = []
    for f in c.tilt_blend:
        o = int(round(f * min(A.T, Bm.T)))
        P, starts = blend([A, Bm], [o])
        (ch, wh), (cf, wf), (cw, ww) = chk.open_clear(P.p, P.R, every=1)
        pieces.append(dict(overlap=o, hand_mm=round(1000 * ch, 1), fingers_mm=round(1000 * cf, 1), wall_mm=round(1000 * cw, 1)))
        if ch >= c.tilt_margin and cf >= c.tilt_margin and cw >= c.tilt_wall_margin:
            break
    else:
        P = None
        for rise in tuple(getattr(c, "tilt_via_rises", ()) or ()):        # over an obstacle (the door's top) to above the pre-grasp
            v = pp + np.array([0.0, 0.0, float(rise)])                   # pose, down to it and in (the hardest tilted-insert scenes)
            vh1, ah1 = axis_limits(prm, v - p0)
            A1 = linear(p0, R0, v, Rg, vh1, ah1, w=prm.w_max)
            vh2, ah2 = axis_limits(prm, pp - v)
            A2 = linear(v, Rg, pp, Rg, vh2, ah2, w=prm.w_max)
            for f in c.tilt_blend:
                o1 = int(round(f * min(A1.T, A2.T))); o2 = int(round(f * min(A2.T, Bm.T)))
                Pv, starts = blend([A1, A2, Bm], [o1, o2])
                (ch, wh), (cf, wf), (cw, ww) = chk.open_clear(Pv.p, Pv.R, every=1)
                pieces.append(dict(rise=float(rise), overlap=[o1, o2], hand_mm=round(1000 * ch, 1), fingers_mm=round(1000 * cf, 1),
                                   wall_mm=round(1000 * cw, 1), binding=(wh if ch < c.tilt_margin else wf if cf < c.tilt_margin else ww)))
                if ch >= c.tilt_margin and cf >= c.tilt_margin and cw >= c.tilt_wall_margin:
                    P = Pv; break
            if P is not None:
                break
        if P is None:
            info.update(approach=pieces, reject="approach blocked"); return None, info
    info.update(grip=dict(inset=inset, depth=depth), approach=pieces, T=P.T, pre=pp.tolist())
    g = Grasp(target=key, xy=pg[:2].copy(), z=float(pg[2]), z_pre=float(pp[2]), finger_axis=t, width=thick, height=float(B.hi[2] - B.lo[2]),
              top=float(B.hi[2]), yaw_delta=float(yaw_delta), contact_width=thick,
              bounds=dict(g0.bounds, kind="handle_tilted", tilt_deg=tilt, pad=pad.tolist(), approach_axis=a.tolist(),
                          inset=inset, depth=depth))
    plan = Plan(p=P.p, R=P.R, T_h=int(P.T), T=int(P.T), stages=[], grasp=g, profile={}, checks=dict(tilted=info))
    return plan, info


def release_goals(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c):
    """_release_goals at the interior's middle, or (tilt_lat_shifts) the first of release_candidates: computed lazily, the
    lateral offsets only while none before them qualifies (release_candidates(...)[0] exactly; the grasp search's
    expected_release needs no more)."""
    shifts = tuple(getattr(c, "tilt_lat_shifts", ()) or ())
    first = _release_goals(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c)
    if not shifts or _door_ok(first, c):
        return first
    for sh in shifts:
        if abs(sh) > _lat_room(E, radius, c) + 1e-9:
            continue
        goals = _release_goals(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c, lat_shift=float(sh))
        if _door_ok(goals, c):
            return [(st, dict(gi, lat_shift=round(float(sh), 3))) for st, gi in goals]
    return first


def _door_ok(goals, c) -> bool:
    """The deepest goal puts the handle door_margin inside the opening plane."""
    return bool(goals) and goals[-1][1]["handle_inside_mm"] >= 1000 * c.door_margin


def _lat_room(E, radius, c) -> float:
    """Largest lateral offset of the body centre that keeps carry_margin to the side walls."""
    lat = 1 - E.axis if E.axis < 2 else 0
    return 0.5 * (E.hi[lat] - E.lo[lat]) - radius - c.carry_margin


def release_candidates(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c):
    """[goals]: the middle's _release_goals alone, or (tilt_lat_shifts) the goals at every lateral offset, the middle
    first, whose deepest goal puts the handle door_margin inside; none: [the middle's goals]."""
    shifts = tuple(getattr(c, "tilt_lat_shifts", ()) or ())
    first = _release_goals(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c)
    if not shifts:
        return [first]
    ok = lambda g: _door_ok(g, c)
    out = [first] if ok(first) else []
    room = _lat_room(E, radius, c)                                      # the body keeps carry_margin to the side walls
    for sh in shifts:
        if abs(sh) > room + 1e-9:
            continue
        goals = _release_goals(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c, lat_shift=float(sh))
        if ok(goals):
            out.append([(st, dict(gi, lat_shift=round(float(sh), 3))) for st, gi in goals])
    return out or [first]


_GOALS_CACHE: dict = {}
_GOALS_CACHE_MAX = 4096


def _release_goals(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c, lat_shift: float = 0.0):
    """_release_goals_sweep memoised on the exact values of every input it reads (the enclosure's pos / mat / lo / hi / axis /
    sign, the poses, parts, obstacles, body_inside / hand_margin / carry_margin, lat_shift): a candidate mode or fail-retry of
    the same start state repeats the tilted grasp search with identical inputs. Returns a copy."""
    key = posed.fingerprint(E.pos, E.mat, E.lo, E.hi, int(E.axis), int(E.sign), Rc, r_c, float(radius), float(z_carry), float(z_rel), h_rel,
                       [(n, q) for n, q in parts], R_parts, list(obs_[:3]), list(obs_[3]),
                       float(c.body_inside), float(c.hand_margin), float(c.carry_margin), float(lat_shift))
    hit = _GOALS_CACHE.get(key)
    if hit is None:
        hit = _release_goals_sweep(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c, lat_shift)
        if len(_GOALS_CACHE) >= _GOALS_CACHE_MAX:
            _GOALS_CACHE.clear()
        _GOALS_CACHE[key] = hit
    return [(st.copy(), dict(gi)) for st, gi in hit]


def _release_goals_sweep(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c, lat_shift: float = 0.0,
                         pruned: bool = True):
    """Site goals along the opening axis, shallowest first, down to the deepest at which the tilted hand keeps
    hand_margin from the enclosure at the carry and release heights and the object keeps carry_margin from the back
    wall: [(site, info)]. h_rel: the handle's outer point relative to the site, turned. pruned=False uses
    posed.path_clearance instead of its pruned equivalent."""
    pc = posed.clusters_of(parts) if pruned else None
    ax = E.axis; lat = 1 - ax if ax < 2 else 0
    mid_lat = 0.5 * (E.lo[lat] + E.hi[lat]) + lat_shift
    edge = E.hi[ax] if E.sign > 0 else E.lo[ax]; far = E.lo[ax] if E.sign > 0 else E.hi[ax]
    out = []
    for s in np.arange(edge - E.sign * c.body_inside, far + E.sign * radius, -E.sign * 0.002):
        cl = np.zeros(3); cl[ax] = s; cl[lat] = mid_lat
        cw = E.to_world(cl); cw[2] = 0.0
        site = np.r_[cw[:2] - r_c[:2], z_carry]
        back = float(E.sign * (s - far)) - radius
        Ps, Rs2 = np.array([site, np.r_[site[:2], z_rel]]), np.array([Rc, Rc])
        hc, hw = (posed.path_clearance_pruned(Ps, Rs2, R_parts, pc, obs_) if pruned else posed.path_clearance(Ps, Rs2, R_parts, parts, obs_))
        h_out = site + h_rel
        inside = float(E.sign * (edge - E.to_local(np.r_[h_out[:2], E.pos[2]])[ax]))
        if hc < c.hand_margin or back < c.carry_margin:
            break
        out.append((site, dict(depth=round(float(s), 3), hand_clear_mm=round(1000 * hc, 1), hand_binding=hw, back_mm=round(1000 * back, 1),
                               handle_inside_mm=round(1000 * inside, 1))))
    return out


def expected_release(E, B, hg, pg, Rg, closed, R0, obs_, c):
    """The deepest release of plan_tilted_carry's rule for an object grasped with the site at (pg, Rg) (its geometry B, hg
    at rest; it moves rigidly with the site): info of release_goals' deepest goal, or None."""
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    dpsi = float(wrap(np.arctan2(E.out[1], E.out[0]) - np.arctan2(u[1], u[0])))
    Rz = rodrigues([0.0, 0.0, dpsi])
    r_c = Rz @ np.r_[centre - pg[:2], 0.0]
    h_rel = Rz @ np.r_[centre + r_out * u + t_mid * np.array([-u[1], u[0]]) - pg[:2], 0.0]
    h_obj = float(B.hi[2] - B.lo[2]); above = float(pg[2] - B.lo[2])
    floor = float(E.pos[2] + E.lo[2]); ceil = float(E.pos[2] + E.hi[2])
    z_carry = floor + 0.5 * max(0.0, ceil - floor - h_obj) + above; z_rel = floor + c.floor_gap + above
    goals = release_goals(E, Rz @ Rg, r_c, float(hg[6]), z_carry, z_rel, h_rel, closed, R0, obs_, c)
    return goals[-1][1] if goals else None


def plan_tilted_carry(ctx, k, p, R):
    """insert_carry's plan (policy._plan_carry) for the tilted hand: the same release rule (body centre in the middle of the
    opening's height window, as deep as the hand allows) with the tilted hand posed from the start snapshot's parts; the
    deepest goal whose wrist links keep tilt_arm_margin (common.arm, contacts). Sets ctx.carry, k_lowered, carry_from, info."""
    from ...common.arm import arm_clearance
    from .enclosure import find_enclosure
    from .policy import _box_points
    c = ctx.ctrl; sim = ctx.env.sim
    p, R = (np.asarray(x, float).copy() for x in ctx.hand_ref)       # from the held reference pose, not the measured one: the
    # tracker's feed-forward then sees no orientation step at the hand-over; the hand is within ~1 mm / 1 deg of it after
    # the hold
    snap = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    E = ctx.enc = find_enclosure(ctx.env, snap, ctx.dest)
    Bh = snap.bodies[ctx.tkey]
    hg = handle_geometry(Bh, float(Bh.hi[2]))
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    dpsi = float(wrap(np.arctan2(E.out[1], E.out[0]) - np.arctan2(u[1], u[0])))
    Rz = rodrigues([0.0, 0.0, dpsi]); Rc = Rz @ R
    r_c = Rz @ np.r_[centre - p[:2], 0.0]
    h_xy = centre + r_out * u + t_mid * np.array([-u[1], u[0]])
    h_rel = Rz @ np.r_[h_xy - p[:2], 0.0]
    radius = float(hg[6])
    h_obj = float(Bh.hi[2] - Bh.lo[2]); site_above_bottom = float(p[2] - Bh.lo[2])
    floor = float(E.pos[2] + E.lo[2]); ceil = float(E.pos[2] + E.hi[2])
    z_bottom = floor + 0.5 * max(0.0, ceil - floor - h_obj)
    z_carry = z_bottom + site_above_bottom; z_rel = floor + c.floor_gap + site_above_bottom
    boxes = S.tables_as_support(S.split_large(snap, keep={ctx.tkey}, max_extent=0.0))
    obs_ = posed.obstacles(boxes, skip={ctx.tkey})
    R_parts = ctx.tilt_models["R0"]
    parts = tilted_parts(ctx, closed=True)
    held = np.vstack([_box_points(Bh.corners[8 * i: 8 * i + 8]) for i in range(len(Bh.geoms))])
    held_loc = (held - p) @ R
    cands = release_candidates(E, Rc, r_c, radius, z_carry, z_rel, h_rel, parts, R_parts, obs_, c)
    if not cands[0]:
        raise NotImplementedError(f"insert (tilted): no release pose inside {ctx.dest} keeps the hand outside")
    first = None; lat_tried = []
    for goals in cands:                                              # tilt_lat_shifts: the first offset whose carry clears (else the first)
        arm_tried = []
        for site, gi in reversed(goals):
            arm, aw = arm_clearance(sim, np.r_[site[:2], z_rel], Rc, skip={ctx.tkey}, contacts=True)
            arm_tried.append((gi["depth"], round(1000 * arm, 1)))
            if arm >= c.tilt_arm_margin:
                break
        gi = dict(gi, arm_mm=round(1000 * arm, 1), arm_binding=aw, arm_tried=arm_tried[:4], n_goals=len(goals))
        carry = ctx._carry_path(p, R, site, Rc, parts, held_loc, obs_, R_parts=R_parts, a_scale=c.tilt_carry_accel)
        if carry.info.get("fallback") and getattr(c, "tilt_carry_vias", ()):
            alt = _carry_via(ctx, p, R, site, Rc, parts, held_loc, obs_, R_parts, E, z_carry)
            if alt is not None:
                carry = alt
        if len(cands) == 1:
            break
        lat_tried.append((gi.get("lat_shift", 0.0), carry.info.get("fallback")))
        if first is None:
            first = (site, gi, carry)
        if not carry.info.get("fallback"):
            break
    else:
        site, gi, carry = first
    if lat_tried:
        gi["lat_tried"] = lat_tried
    lower = linear(site, Rc, np.r_[site[:2], z_rel], Rc, 0.006, ctx.prm.a_max)
    ctx.carry, binfo = _blend_lower(carry, lower, E, held_loc, parts, R_parts, obs_, floor, c)
    g_l = float(getattr(c, "tilt_sharp_lift", 0.0) or 0.0)
    if g_l > 0:                                                      # the carry's first rise retimed (common.timing.sharpen_start)
        from ...common.paths import Path
        from ...common.timing import sharpen_start
        P2, R2, saved = sharpen_start(ctx.carry.p, ctx.carry.R, gain=g_l)
        if saved > 0:
            ctx.carry = Path(P2, R2, dict(ctx.carry.info, sharp_lift_saved=int(saved)))
    ctx.k_lowered = k + ctx.carry.T
    ctx.carry_from = k
    ctx.info.update(carry=dict(**carry.info, T_lower=lower.T, lower_blend=binfo), goal=dict(site=site.tolist(), turn_deg=float(np.degrees(dpsi)), z_carry=z_carry,
                    z_release=z_rel, window_mm=1000 * (ceil - floor - h_obj), **gi),
                    enclosure=dict(lo=E.lo.tolist(), hi=E.hi.tolist(), out=E.out.tolist(), fixture=E.fixture))


def _carry_via(ctx, p0, R0, p1, R1, parts, held_loc, obs_, R_parts, E, z_carry):
    """The tilted carry through a via point (tilt_carry_vias: (d, l) = d outside the release pose p1 along the opening
    axis, l laterally): lift to the carry height, move to the via, straight in to p1; blended with the largest
    tilt_blend overlaps whose path keeps hand_margin (hand) and carry_margin (held object). None when no via clears."""
    from ...common.variation import scaled
    c = ctx.ctrl
    prm = scaled(ctx.prm, ctx.var["speed"])
    if c.tilt_carry_accel != 1.0:
        from dataclasses import replace as _rep
        prm = _rep(prm, a_max=prm.a_max * c.tilt_carry_accel)
    out3 = np.r_[E.out[:2], 0.0]; lat3 = np.array([-out3[1], out3[0], 0.0])
    pl = np.r_[p0[:2], z_carry]
    tried = []
    for d, l in c.tilt_carry_vias:
        v = p1 + out3 * float(d) + lat3 * float(l); v[2] = z_carry
        pieces = []
        for a, Ra, b, Rb in ((p0, R0, pl, R0), (pl, R0, v, R1), (v, R1, p1, R1)):
            vh, ah = axis_limits(prm, b - a)
            pieces.append(linear(a, Ra, b, Rb, vh, ah, w=prm.w_max))
        for f in c.tilt_blend:
            o1 = int(round(f * min(pieces[0].T, pieces[1].T))); o2 = int(round(f * min(pieces[1].T, pieces[2].T)))
            P, starts = blend(pieces, [o1, o2])
            hc, hw = posed.path_clearance_exact_fast(P.p, P.R, R_parts, parts, obs_, every=2)
            oc = min(posed.clearance(P.p[kk] + held_loc @ P.R[kk].T, obs_)[0] for kk in range(0, len(P.p), 2))
            tried.append((float(d), float(l), f, round(1000 * hc, 1), round(1000 * oc, 1)))
            if hc >= c.hand_margin and oc >= c.carry_margin:
                from ...common.paths import Path
                return Path(P.p, P.R, dict(T_h=int(P.T), T_v=int(pieces[0].T), t_h=0, via=[float(d), float(l)], overlaps=[o1, o2],
                                           hand_clear_mm=1000 * hc, hand_binding=hw, held_clear_mm=1000 * oc, tried=tried[-4:]))
    ctx.info["carry_via_tried"] = tried[-6:]
    return None


def _blend_lower(carry, lower, E, held_loc, parts, R_parts, obs_, floor, c):
    """The set-down joined into the end of the carry (common.paths.blend): the largest overlap (fractions
    tilt_lower_blend of the set-down) over whose window the held object's lower part is already carry_margin inside
    the opening plane, the object keeps carry_margin to every box but the enclosure's floor and the hand keeps
    hand_margin. Falls back to the stop (concat)."""
    edge_w = E.to_world(np.where(np.arange(3) == E.axis, E.hi if E.sign > 0 else E.lo, 0.0))
    plane = float(edge_w @ np.r_[E.out[:2], 0.0])                      # opening plane along the outward direction
    C, Ex, H, K = obs_
    keep = [i for i in range(len(C)) if float(C[i][2] + np.abs(Ex[i][:, 2]) @ H[i]) > floor + 0.002]
    obs_nf = (C[keep], Ex[keep], H[keep], [K[i] for i in keep])
    out3 = np.r_[E.out[:2], 0.0]
    tried = []
    for f in c.tilt_lower_blend:
        o = int(round(f * min(lower.T, carry.T)))
        if o <= 0:
            break
        P, starts = blend([carry, lower], [o])
        win = range(starts[1], P.T + 1)
        W0 = carry.p[-1] + held_loc @ carry.R[-1].T                     # the object's pieces that come down near the floor level
        low = W0[:, 2] < floor + (carry.p[-1][2] - lower.p[-1][2]) + c.carry_margin
        out_max = max(float(np.max((P.p[j] + held_loc[low] @ P.R[j].T) @ out3)) for j in win) if low.any() else -np.inf
        inside = plane - out_max
        oc = min(posed.clearance(P.p[j] + held_loc @ P.R[j].T, obs_nf)[0] for j in win)
        hc, hw = posed.path_clearance_exact_fast(P.p[starts[1]:], P.R[starts[1]:], R_parts, parts, obs_, every=1)
        tried.append(dict(overlap=o, inside_mm=round(1000 * inside, 1), held_mm=round(1000 * oc, 1), hand_mm=round(1000 * hc, 1)))
        if inside >= c.carry_margin and oc >= c.carry_margin and hc >= c.hand_margin:
            return P, dict(overlap=o, tried=tried)
    return concat(carry, lower), dict(overlap=0, tried=tried)


def plan_tilted_retreat(ctx):
    """The retreat path from the release pose (retreat_path) against a fresh snapshot: the hand against everything, the open
    fingers (straddling the handle) against everything but the handle."""
    from ...common.variation import scaled
    c = ctx.ctrl; sim = ctx.env.sim
    snap = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    boxes = S.tables_as_support(S.split_large(snap, keep={ctx.tkey}, max_extent=0.0))
    B = boxes.bodies[ctx.tkey]
    hg = handle_geometry(B, float(B.hi[2]))
    idx = set(hg[2]) if hg is not None else set()
    other = posed.obstacles(boxes, skip={ctx.tkey}); wall = _subset_obstacles(B, [i for i in range(len(B.geoms)) if i not in idx])
    obs_f = tuple(np.concatenate([other[j], wall[j]]) for j in range(3)) + (list(other[3]) + list(wall[3]),)
    R_parts = ctx.tilt_models["R0"]
    op = tilted_parts(ctx, closed=False)
    parts = (op[:1], op[1:])
    q, Rq = ctx.carry.p[-1], ctx.carry.R[-1]
    if getattr(ctx, "sag_release", None) is not None:                 # sag carry: from the compensated release pose
        q, Rq = (np.asarray(x, float).copy() for x in ctx.sag_release)
    path = retreat_path(q, Rq, ctx.enc, c, scaled(ctx.prm, ctx.var["speed"]), parts, R_parts, posed.obstacles(boxes), obs_f)
    ctx.info["retreat"] = path.info
    return path


def retreat_path(q, Rq, E, c, prm, chk_parts, R_parts, obs_hand, obs_fingers):
    """Back out of the opening and level the hand on the way: one straight move from the release pose to `tilt_back`
    outside along the opening and `tilt_rise` up when its clearances allow; else first `tilt_back_axis` back along
    the approach axis, then the levelling move (flagged below_margin in the record when that does not clear either)."""
    a = Rq[:, 2]; tgt = np.array([0.0, 0.0, -1.0]); axr = np.cross(a, tgt); s = float(np.linalg.norm(axr))
    Rl = rodrigues(axr / s * np.arctan2(s, float(a @ tgt))) @ Rq if s > 1e-9 else Rq
    end = q + E.out * c.tilt_back + np.r_[0.0, 0.0, c.tilt_rise]
    hand, fingers = chk_parts
    tried = []
    for mode in ("one", "two"):
        if mode == "one":
            path = linear(q, Rq, end, Rl, prm.v_max, prm.a_max, w=c.tilt_level_w)
        else:
            mid = q - a * c.tilt_back_axis
            path = concat(linear(q, Rq, mid, Rq, c.tilt_v_out, prm.a_max), linear(mid, Rq, end, Rl, prm.v_max, prm.a_max, w=c.tilt_level_w))
        ch, wh = posed.path_clearance_exact_fast(path.p, path.R, R_parts, hand, obs_hand, every=1)
        cf, wf = posed.path_clearance_exact_fast(path.p, path.R, R_parts, fingers, obs_fingers, every=1)
        tried.append(dict(mode=mode, T=path.T, hand_mm=round(1000 * ch, 1), hand_binding=wh, fingers_mm=round(1000 * cf, 1), fingers_binding=wf))
        if ch >= c.tilt_retreat_margin and cf >= c.tilt_retreat_margin:
            path.info = dict(mode=mode, T=path.T, tried=tried); return path
    path.info = dict(mode="two", T=path.T, tried=tried, below_margin=True)
    return path


# ---- sag-compensated handle carry --------------------------------------------------------
# A handle pinch is a pivot about the pad line (the finger axis): a tall mug's centre of mass far from it makes it sag in
# the grip once lifted. With little free height in the microwave the body only fits while it is nearly upright.
# The sag carry tracks the tilted chain's plan with the hand turned about the finger axis by the measured sag (and shifted so that
# the mug's origin stays where the plan puts it), and opens only when the mug stands within sag_release_deg of upright.


def sag_select(ctx, hw) -> dict:
    """Whether the sag carry runs (ctrl.sag_comp: "auto" | "on" | "off"): auto = a handled mug (handle found, target named *mug*) whose
    free height in the enclosure (height-window pre-check, hw) is below sag_window. Returns dict(active, reason, ...)."""
    c = ctx.ctrl
    mode = str(getattr(c, "sag_comp", "off") or "off")
    if mode == "off" or c.handle_tilt <= 0:
        return dict(active=False, mode=mode, reason="off" if mode == "off" else "vertical chain (handle_tilt 0)")
    if mode == "on":
        return dict(active=True, mode=mode, reason="forced (sag_comp=on)")
    if hw is None:
        return dict(active=False, mode=mode, reason="no single side opening (no height window)")
    win = float(hw["window_mm"])
    if "mug" not in str(ctx.target).lower():
        return dict(active=False, mode=mode, reason="not a mug", window_mm=round(win, 1))
    if win >= 1000.0 * c.sag_window:
        return dict(active=False, mode=mode, reason=f"free height {win:.1f} mm >= sag_window", window_mm=round(win, 1))
    return dict(active=True, mode=mode, reason=f"free height {win:.1f} mm < sag_window {1000 * c.sag_window:.0f} mm", window_mm=round(win, 1))


def _body_pose(ctx):
    """(origin, rotation matrix, centre of mass) of the held object (read-only)."""
    _, d = S._raw(ctx.env.sim)
    b = ctx._tb
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(), d.xipos[b].copy()


def obj_tilt_deg(Ro: np.ndarray) -> float:
    """Angle (deg) of the body z-axis from world z (runtime/upright.tilt_deg from a matrix)."""
    return float(np.degrees(np.arccos(np.clip(Ro[2, 2], -1.0, 1.0))))


def sag_measure(ctx, sp: dict, p, R):
    """(s rad, x_h, tilt deg): the mug's rotation in the hand since the carry start about the finger axis (hand frame, signed), its
    origin in the hand frame now, and its tilt from upright (world). Measured from the simulator (read-only) and the site pose."""
    from ...common.rotation import log_rot
    o, Ro, _ = _body_pose(ctx)
    rel = R.T @ Ro
    D = rel @ sp["rel0"].T                                             # rotation of the mug in the hand frame since the start
    s = float(log_rot(D) @ sp["f_h"])
    return s, R.T @ (o - p), obj_tilt_deg(Ro)


def sag_range(base, tab: dict, c):
    """(largest admissible compensation deg, level) of one side: every delta up to it keeps min(hand_margin, the plan's own hand
    clearance - sag_base_tol) and min(tilt_arm_margin, the plan's own wrist clearance - sag_base_tol); fallback sag_soft_margin;
    (0, None) when none does.
    base: (hand m, arm m) of the plan; tab: {delta deg: (hand m, arm m)}."""
    for lvl, m in (("hand_margin", c.hand_margin), ("sag_soft_margin", c.sag_soft_margin)):
        thr_h = min(m, base[0] - c.sag_base_tol); thr_a = min(c.tilt_arm_margin, base[1] - c.sag_base_tol)
        best = 0.0
        for d in sorted(tab):
            hc, arm = tab[d]
            if hc < thr_h or arm < thr_a:
                break
            best = float(d)
        if best > 0.0:
            return best, lvl + ("" if thr_h >= m else " (plan baseline)")
    return 0.0, None


def plan_sag(ctx, p, R) -> dict:
    """Sag carry set-up at the carry start (after plan_tilted_carry): the mug's pose in the hand, the finger axis in
    the hand frame, the predicted sag direction and the compensation range: the largest of sag_check_deg (toward the
    predicted sag) and sag_neg_deg (the other way) whose compensated carry + set-down keeps hand_margin and whose
    release pose keeps tilt_arm_margin (soft fallback sag_soft_margin). Read-only."""
    from ...common.arm import arm_clearance
    c = ctx.ctrl
    o, Ro, com = _body_pose(ctx)
    rel0 = R.T @ Ro; x0 = R.T @ (o - p)
    g = ctx.plan.grasp; Rg = ctx.plan.R[-1]
    f_h = Rg.T @ np.asarray(g.finger_axis, float); f_h = f_h / max(float(np.linalg.norm(f_h)), 1e-12)
    dz = float(ctx.scene.pad_center_dz)
    pad_h = np.array([0.0, 0.0, -dz])                                  # pad centre in the site frame (pg = pad + a dz)
    pad_w = p + R @ pad_h
    tau = np.cross(com - pad_w, np.array([0.0, 0.0, -1.0]))            # gravity torque direction about the pad
    f_w = R @ f_h
    sgn = 1.0 if float(tau @ f_w) >= 0.0 else -1.0                     # predicted sag: s grows with this sign
    snap = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    boxes = S.tables_as_support(S.split_large(snap, keep={ctx.tkey}, max_extent=0.0))
    obs_ = posed.obstacles(boxes, skip={ctx.tkey})
    R_parts = ctx.tilt_models["R0"]; parts = tilted_parts(ctx, closed=True)
    Q = ctx.carry
    rows = []

    def check(delta_deg):
        Rc = rodrigues(f_h * (-sgn * np.radians(delta_deg)))
        Rs = np.einsum("tij,jk->tik", Q.R, Rc)
        Ps = Q.p + np.einsum("tij,j->ti", Q.R, pad_h) - np.einsum("tij,j->ti", Rs, pad_h)   # turned about the pad centre
        hc, hw = posed.path_clearance_exact_fast(Ps, Rs, R_parts, parts, obs_, every=2)
        arm, aw = arm_clearance(ctx.env.sim, Ps[-1], Rs[-1], skip={ctx.tkey}, contacts=True)
        row = dict(delta_deg=float(delta_deg), hand_mm=round(1000 * hc, 1), hand_binding=hw, arm_mm=round(1000 * arm, 1))
        rows.append(row)
        return hc, arm

    base = check(0.0)                                                  # the plan itself: the compensation must not make it worse
    res = {d: check(d) for d in tuple(c.sag_check_deg)}
    neg = {d: check(-d) for d in ((float(c.sag_neg_deg),) if c.sag_neg_deg > 0 else ())}

    hi, level = sag_range(base, res, c)
    lo, level_neg = sag_range(base, neg, c)
    s_lo, s_hi = (-np.radians(lo), np.radians(hi)) if sgn > 0 else (-np.radians(hi), np.radians(lo))
    return dict(rel0=rel0, x0=x0, f_h=f_h, sgn=sgn, pad_h=pad_h, s_lo=float(s_lo), s_hi=float(s_hi), shift_max=float(c.sag_shift_max),
                info=dict(sign=int(sgn), f_hand=np.round(f_h, 4).tolist(), com_from_pad_mm=np.round(1000 * (com - pad_w), 1).tolist(),
                          limit_deg=float(hi), neg_deg=float(lo), level=level, level_neg=level_neg, checked=rows, start_tilt_deg=round(obj_tilt_deg(Ro), 2)))


def handle_inside_mm(ctx) -> float | None:
    """The handle's outer point inside the opening plane (mm; negative = outside), from a fresh snapshot (read-only)."""
    E = ctx.enc
    if E is None:
        return None
    snap = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    B = snap.bodies[ctx.tkey]
    hg = handle_geometry(B, float(B.hi[2]))
    if hg is None:
        return None
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    edge = E.hi[E.axis] if E.sign > 0 else E.lo[E.axis]
    pts = np.vstack([B.corners[8 * i: 8 * i + 8] for i in idx])        # every handle geom corner: the outermost one counts
    out = max(float(E.sign * (E.to_local(q)[E.axis] - edge)) for q in pts)
    return round(-1000.0 * out, 1)
