"""Articulated targets of open_close: the joint behind a BDDL
Open / Close argument, its predicate semantics, and the handle / front geometry of a drawer.

Predicate semantics (LIBERO articulated_objects.py): WoodenCabinet, WhiteCabinet and Microwave open by
DECREASING q (open: q < max(open_ranges); closed: q > min(close_ranges)); ShortCabinet / ShortFridge
open by increasing q (open: q > min(open_ranges); closed: q < max(close_ranges)). The direction is read
from the ranges (open ranges below the close ranges = opening decreases q)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Joint:
    name: str
    kind: str                     # "slide" | "hinge"
    body: str                     # moving body
    axis: np.ndarray              # world unit axis
    anchor: np.ndarray            # world point on the axis
    q: float
    open_target: float            # the open threshold (strict) the predicate tests against
    close_target: float           # the close threshold
    open_sign: int                # +1: opening increases q, -1: opening decreases q
    geoms: list = field(default_factory=list)

    def is_open(self, q: float) -> bool:
        return q > self.open_target if self.open_sign > 0 else q < self.open_target

    def is_closed(self, q: float) -> bool:
        return q < self.close_target if self.open_sign > 0 else q > self.close_target

    def displacement(self, dq: float) -> np.ndarray:
        """World displacement of the moving body for a joint change dq (slides only)."""
        return self.axis * dq


def _env(env):
    e = getattr(env, "env", env)
    while not hasattr(e, "get_object") and hasattr(e, "env"):
        e = e.env
    return e


def find_joints(env, target: str) -> list[Joint]:
    """Joints addressed by an Open / Close argument: a site region of a fixture (its joints; a region
    without joints of its own, e.g. a microwave's heating region, takes the parent's) or a whole
    articulated object (all its joints)."""
    import mujoco
    from ...common import scene as S
    e = _env(env); m, d = S._raw(env.sim)
    sites = getattr(e, "object_sites_dict", {}) or {}
    if target in sites:
        so = sites[target]; parent = so.parent_name; names = list(so.joints) or list(e.get_object(parent).joints)
    else:
        parent = target; names = list(e.get_object(target).joints)
    art = e.get_object(parent).object_properties["articulation"]
    lo_open, lo_close = np.mean(art["default_open_ranges"]), np.mean(art["default_close_ranges"])
    sign = -1 if lo_open < lo_close else 1
    out = []
    for jn in names:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        b = int(m.jnt_bodyid[j]); R = d.xmat[b].reshape(3, 3)
        kind = "slide" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else "hinge"
        open_t = max(art["default_open_ranges"]) if sign < 0 else min(art["default_open_ranges"])
        close_t = min(art["default_close_ranges"]) if sign < 0 else max(art["default_close_ranges"])
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and S.is_collision(m, g)]
        out.append(Joint(jn, kind, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), R @ m.jnt_axis[j], d.xpos[b] + R @ m.jnt_pos[j],
                         float(d.qpos[m.jnt_qposadr[j]]), float(open_t), float(close_t), sign, geoms))
    return out


def joint_q(env, name: str) -> float:
    import mujoco
    from ...common import scene as S
    m, d = S._raw(env.sim)
    return float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]])


@dataclass
class DrawerFront:
    out: np.ndarray               # unit horizontal vector the drawer moves along when OPENING (out of the cabinet)
    bar_axis: np.ndarray          # unit horizontal vector along the handle bar
    bar_centre: np.ndarray        # world centre of the bar box
    bar_top: float
    bar_bottom: float
    bar_front: float              # outward coordinate (along `out`) of the bar's front face
    bar_back: float               # ... of its back face
    face: float                   # outward coordinate of the drawer's front face (panel)
    post_gap: float               # free length along the bar between the posts
    panel_lo: float               # panel bottom / top z
    panel_hi: float


def drawer_front(env, joint: Joint) -> DrawerFront:
    """Handle bar, posts and front panel of a drawer body, from its collision boxes."""
    from ...common import scene as S
    m, d = S._raw(env.sim)
    out = joint.axis * joint.open_sign; out = out.copy(); out[2] = 0.0; out /= np.linalg.norm(out)
    side = np.array([-out[1], out[0], 0.0])
    boxes = {g: S.geom_world_box(m, d, g) for g in joint.geoms}
    front = {g: float((c @ out).max()) for g, c in boxes.items()}
    bar = max(front, key=front.get)
    cb = boxes[bar]
    bar_back = float((cb @ out).min())
    wide = [g for g, c in boxes.items() if np.ptp(c @ side) > 0.1 and np.ptp(c[:, 2]) > 0.04]
    face = max(front[g] for g in wide) if wide else bar_back
    posts = [g for g, c in boxes.items() if g != bar and (c @ out).max() > face + 1e-4 and (c @ out).min() < bar_back + 1e-3]
    s_bar = cb @ side; c0 = 0.5 * (s_bar.max() + s_bar.min())
    inner = []
    for g in posts:
        sp = boxes[g] @ side
        inner.append(sp.min() - c0 if sp.min() > c0 else c0 - sp.max())
    post_gap = 2 * min(inner) if inner else float(np.ptp(s_bar))
    pan = [boxes[g] for g in wide]
    return DrawerFront(out=out, bar_axis=side, bar_centre=cb.mean(0), bar_top=float(cb[:, 2].max()), bar_bottom=float(cb[:, 2].min()),
                       bar_front=float((cb @ out).max()), bar_back=bar_back, face=float(face), post_gap=float(post_gap),
                       panel_lo=float(min(c[:, 2].min() for c in pan)) if pan else float(cb[:, 2].min()),
                       panel_hi=float(max(c[:, 2].max() for c in pan)) if pan else float(cb[:, 2].max()))


@dataclass
class DoorHandle:
    """A hinged door in its current pose, in the hinge's horizontal frame: radial (hinge -> free edge), tang_open (motion
    of the door's points when opening = the outer face's normal), the panel and the handle (every other door geom)."""
    anchor: np.ndarray
    axis: np.ndarray
    radial: np.ndarray
    tang_open: np.ndarray
    width: float                  # radial extent of the panel from the hinge axis
    panel_out: float              # tang_open coordinate of the panel's outer face (relative to the hinge)
    handle_edge: float            # radial coordinate of the handle's face toward the free edge
    handle_t: tuple               # (lo, hi) tang_open coordinates of the handle
    handle_z: tuple               # (lo, hi) world z of the handle
    panel_z: tuple
    panel_corners: np.ndarray = None   # (8, 3) world corners of the panel's box


def door_handle(env, joint: Joint) -> DoorHandle:
    """Panel (the door geom of largest radial extent) and handle (the others, on the outer face) of a hinged door."""
    from ...common import scene as S
    m, d = S._raw(env.sim)
    a = np.asarray(joint.anchor, float); ax = joint.axis / np.linalg.norm(joint.axis)
    boxes = {g: S.geom_world_box(m, d, g) for g in joint.geoms}
    from ...common.posed import obb
    allc = np.vstack(list(boxes.values()))
    rel = allc[:, :2] - a[:2]; far = rel[int(np.argmax(np.linalg.norm(rel, axis=1)))]
    panel = max(boxes, key=lambda g: float(np.ptp(boxes[g][:, :2] @ (far / np.linalg.norm(far)))))
    pc = boxes[panel]
    _, E, Hs = obb(pc)                                                     # the panel's long horizontal axis (not the farthest corner:
    e = E[int(np.argmax(Hs * (np.abs(E[:, 2]) < 0.5)))].copy(); e[2] = 0.0   # the door's thickness tilts that by ~5 deg)
    e /= np.linalg.norm(e)
    radial = e if e[:2] @ far > 0 else -e
    tang = np.cross(ax * joint.open_sign, radial); tang[2] = 0.0; tang /= np.linalg.norm(tang)
    rad = {g: (c - a) @ radial for g, c in boxes.items()}
    hand = [g for g in boxes if g != panel]
    hc = np.vstack([boxes[g] for g in hand]) if hand else pc
    return DoorHandle(anchor=a, axis=ax, radial=radial, tang_open=tang, width=float(rad[panel].max()),
                      panel_out=float(((pc - a) @ tang).max()), handle_edge=float(((hc - a) @ radial).max()),
                      handle_t=(float(((hc - a) @ tang).min()), float(((hc - a) @ tang).max())),
                      handle_z=(float(hc[:, 2].min()), float(hc[:, 2].max())), panel_z=(float(pc[:, 2].min()), float(pc[:, 2].max())),
                      panel_corners=pc)


def sweep_gap(env, scene, joint: Joint, front: DrawerFront, travel: float) -> tuple[float, str | None]:
    """Free room ahead of an opening drawer. Every collision box of the drawer is moved `travel` out; for every other
    body's box that overlaps it across and in height, the distance along `out` from the moved box's front.
    Returns (smallest distance, body key); negative = the opened drawer overlaps the body; (inf, None) when nothing
    stands in the drawer's way. The drawer's own fixture is skipped."""
    import mujoco
    from ...common import scene as S
    m, d = S._raw(env.sim)
    root = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, joint.body)]))
    out, side = front.out, front.bar_axis
    moving = [S.geom_world_box(m, d, g) for g in joint.geoms]
    best, who = np.inf, None
    for k, B in scene.bodies.items():
        if k == root:
            continue
        for i in range(len(B.corners) // 8):
            C = B.corners[8 * i: 8 * i + 8]
            co, cs, cz = C @ out, C @ side, C[:, 2]
            for M_ in moving:
                mo, ms, mz = M_ @ out, M_ @ side, M_[:, 2]
                if cs.max() <= ms.min() or cs.min() >= ms.max() or cz.max() <= mz.min() or cz.min() >= mz.max():
                    continue
                if co.max() <= mo.max():                                   # behind the drawer's front (the cabinet itself, a wall)
                    continue
                gap = float(co.min() - (mo.max() + travel))
                if gap < best:
                    best, who = gap, k
    return best, who


def _object_points(m, d, g: int) -> np.ndarray:
    """World points of collision geom g: a mesh's vertices, 16 points on each end circle of a cylinder / capsule, else the
    corners of its local bounding box."""
    import mujoco
    R = d.geom_xmat[g].reshape(3, 3); p = d.geom_xpos[g]
    t = int(m.geom_type[g])
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        a, n = int(m.mesh_vertadr[m.geom_dataid[g]]), int(m.mesh_vertnum[m.geom_dataid[g]])
        return p + np.asarray(m.mesh_vert[a:a + n], float) @ R.T
    if t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        r, h = float(m.geom_size[g][0]), float(m.geom_size[g][1]) + (float(m.geom_size[g][0]) if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)
        a_ = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = np.stack([r * np.cos(a_), r * np.sin(a_)], 1)
        loc = np.vstack([np.c_[ring, np.full(16, z)] for z in (-h, h)])
        return p + loc @ R.T
    from ...common import scene as S
    return S.geom_world_box(m, d, g)


def _box_signed_distance(P: np.ndarray, c: np.ndarray, R: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Signed distance of points P (n, 3) to the oriented box (centre c, world axes = columns of R, half sizes h): positive
    outside (Euclidean), negative inside (depth to the nearest face)."""
    q = np.abs((P - c) @ R) - h
    out = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    return np.where(q.max(axis=1) > 0, out, q.max(axis=1))


def sweep_room(env, joint: Joint, q_to: float, step: float | None = None) -> tuple[float, str | None]:
    """Free room between the moving part of an articulated fixture and every movable object while the joint travels
    from its current q to q_to: the moving part's collision boxes are moved rigidly in steps of `step` (default
    2 mm / 1 deg) and every object point (_object_points) is tested against them. Returns (smallest signed distance
    in m, object body name); negative = that travel pushes the object; (inf, None) when there is no movable object.
    Read-only."""
    import mujoco
    from ...common import scene as S
    m, d = S._raw(env.sim)
    dq = q_to - joint.q
    if step is None:
        step = 0.002 if joint.kind == "slide" else np.radians(1.0)
    ts = np.linspace(0.0, dq, max(2, int(np.ceil(abs(dq) / step)) + 1))
    ax = joint.axis / np.linalg.norm(joint.axis); a0 = np.asarray(joint.anchor, float)
    boxes = []
    for g in joint.geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
        boxes.append((c, R, np.asarray(m.geom_aabb[g, 3:], float)))
    pts = {}
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(m.jnt_bodyid[j]); name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or str(b)
        if S.robot_geom(name):
            continue
        sub = [bb for bb in range(m.nbody) if bb == b or _descends(m, bb, b)]
        P = [_object_points(m, d, g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and S.is_collision(m, g)]
        if P:
            pts[name] = np.vstack(P)
    best, who = np.inf, None
    for t in ts:
        if joint.kind == "slide":
            moved = [(c + ax * t, R, h) for c, R, h in boxes]
        else:
            q4, Rt = np.empty(4), np.empty(9)
            mujoco.mju_axisAngle2Quat(q4, ax, float(t)); mujoco.mju_quat2Mat(Rt, q4); Rt = Rt.reshape(3, 3)
            moved = [(a0 + Rt @ (c - a0), Rt @ R, h) for c, R, h in boxes]
        for name, P in pts.items():
            for c, R, h in moved:
                v = float(_box_signed_distance(P, c, R, h).min())
                if v < best:
                    best, who = v, name
    return best, who


def sweep_contacts(env, joint: Joint, q_to: float, step: float | None = None, carried: float = 0.0005) -> list[dict]:
    """Per movable object, the room left by the moving part of `joint` travelling from its current q to q_to (as
    sweep_room): every object whose room becomes negative on the way. Objects within `carried` of the moving part
    at the start move with it and are skipped. Each record: body, room_mm (smallest), start_mm, travel_at_contact
    (joint travel where the room first drops below 0), remaining (travel left at that point); sorted by room.
    Read-only."""
    import mujoco
    from ...common import scene as S
    m, d = S._raw(env.sim)
    dq = q_to - joint.q
    if step is None:
        step = 0.002 if joint.kind == "slide" else np.radians(1.0)
    ts = np.linspace(0.0, dq, max(2, int(np.ceil(abs(dq) / step)) + 1))
    ax = joint.axis / np.linalg.norm(joint.axis); a0 = np.asarray(joint.anchor, float)
    boxes = []
    for g in joint.geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
        boxes.append((c, R, np.asarray(m.geom_aabb[g, 3:], float)))
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(m.jnt_bodyid[j]); name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or str(b)
        if S.robot_geom(name):
            continue
        sub = [bb for bb in range(m.nbody) if bb == b or _descends(m, bb, b)]
        P = [_object_points(m, d, g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and S.is_collision(m, g)]
        if not P:
            continue
        P = np.vstack(P); prof = []
        for t in ts:
            if joint.kind == "slide":
                moved = [(c + ax * t, R, h) for c, R, h in boxes]
            else:
                q4, Rt = np.empty(4), np.empty(9)
                mujoco.mju_axisAngle2Quat(q4, ax, float(t)); mujoco.mju_quat2Mat(Rt, q4); Rt = Rt.reshape(3, 3)
                moved = [(a0 + Rt @ (c - a0), Rt @ R, h) for c, R, h in boxes]
            prof.append(min(float(_box_signed_distance(P, c, R, h).min()) for c, R, h in moved))
        prof = np.asarray(prof)
        if prof[0] <= carried or prof.min() >= 0.0:
            continue
        k = int(np.argmax(prof < 0.0))
        out.append(dict(body=name, room_mm=round(1000 * float(prof.min()), 2), start_mm=round(1000 * float(prof[0]), 2),
                        travel_at_contact=round(float(abs(ts[k])), 4), remaining=round(float(abs(dq - ts[k])), 4)))
    return sorted(out, key=lambda r: r["room_mm"])


def _descends(m, b: int, root: int) -> bool:
    while b > 0:
        b = int(m.body_parentid[b])
        if b == root:
            return True
    return False


def sweep_target(env, joint: Joint, open: bool) -> float:
    """Joint value an Open / Close of `joint` must travel to: an Open to its open threshold, a Close to the end of the joint's
    range on the closed side (a close is pushed home)."""
    from ...common import scene as S
    import mujoco
    m, _ = S._raw(env.sim)
    if open:
        return joint.open_target
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint.name)
    lo, hi = (float(x) for x in m.jnt_range[j])
    return lo if joint.open_sign > 0 else hi
