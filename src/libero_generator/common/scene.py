"""World geometry snapshot taken from the live simulation (privileged information).

Every collision geom is reduced to its world axis-aligned box (from MuJoCo's local `geom_aabb`
rotated into the world). Boxes are grouped by root body, so an object is the union of its
geoms. The gripper is reduced to a stack of parts, each a horizontal disc around the grip site
axis with a vertical extent relative to the site: enough for height-profile clearance checks
and independent of the gripper yaw.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PLANE = 0
FINGER_KEYS = ("finger", "pad")
Q_OPEN = 0.038            # finger joint position when fully open in the simulator


@dataclass
class Body:
    name: str
    lo: np.ndarray            # (3,) world box min over the body's collision geoms
    hi: np.ndarray            # (3,) world box max
    corners: np.ndarray       # (k, 3) all geom box corners (for footprint PCA)
    geoms: list = field(default_factory=list)
    exact: bool = False       # one geom: clearance tests use its oriented box (geometry.rect_hits_corners), not the axis-aligned one
    margin_dxy: float = 0.0   # added to the horizontal clearance margin for this body (opt-in, e.g. a smaller margin to fixtures)

    @property
    def top(self) -> float:
        return float(self.hi[2])


@dataclass
class GripperPart:
    name: str
    z_lo: float               # bottom of the part relative to the grip site (m, negative = below)
    z_hi: float
    radius: float             # horizontal reach from the site axis (m)
    finger: bool
    eu: float = 0.0           # half extent along the finger axis (incl. the opening still to come for fingers)
    ew: float = 0.0           # half extent across the finger axis
    du: float = 0.0           # centre offset from the site along the finger axis (a held object grasped off its centre)
    dw: float = 0.0           # ... and across it
    rot: float = 0.0          # the rectangle's axis turned this much (rad) from the finger axis (an object held askew; 0: aligned)
    off: bool = False         # place planning honours du / dw for this (non-held) part too (moka.offset_parts)


@dataclass
class Scene:
    bodies: dict              # root body name -> Body (robot, world and planes excluded)
    support_z: float          # highest plane under the scene (floor / table plane), m
    gripper: list             # GripperPart list
    site_pos: np.ndarray      # grip site world position at snapshot time
    site_quat: np.ndarray     # robot0_eef_quat (xyzw) at snapshot time
    finger_axis: np.ndarray   # unit horizontal vector from finger 1 pad to finger 2 pad
    pad_gap: float            # current inner gap between the finger pads (m)
    pad_center_dz: float      # pad centre height relative to the site (m)
    tip_dz: float             # lowest finger point relative to the site (m)
    finger_q: float = 0.0     # finger joint position at snapshot time


def _raw(sim):
    m = sim.model._model if hasattr(sim.model, "_model") else sim.model
    d = sim.data._data if hasattr(sim.data, "_data") else sim.data
    return m, d


def geom_world_box(m, d, g: int) -> np.ndarray:
    """(8, 3) world corners of geom g's local bounding box."""
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    local = c + signs * h
    R = d.geom_xmat[g].reshape(3, 3)
    return d.geom_xpos[g] + local @ R.T


def _name(m, kind, i) -> str:
    import mujoco
    return mujoco.mj_id2name(m, kind, i) or ""


def is_collision(m, g: int) -> bool:
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def robot_geom(name: str) -> bool:
    return name.startswith(("robot", "gripper", "mount"))


def pad_geoms(m) -> tuple[int, int]:
    import mujoco
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "gripper0_finger1_pad_collision")
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "gripper0_finger2_pad_collision")
    return int(a), int(b)


def pad_state(m, d) -> tuple[np.ndarray, float]:
    """(finger axis unit vector, inner gap between the two pad boxes along it)."""
    a, b = pad_geoms(m)
    pa, pb = d.geom_xpos[a].copy(), d.geom_xpos[b].copy()
    axis = pb - pa; axis[2] = 0.0; dist = float(np.linalg.norm(axis)); axis /= max(dist, 1e-9)
    # pad half thickness along the axis (box half-size projected onto the axis)
    def half(g):
        R = d.geom_xmat[g].reshape(3, 3)
        return float(np.sum(np.abs(R.T @ axis) * m.geom_size[g]))
    return axis, dist - half(a) - half(b)


def snapshot(sim, finger_q: float = Q_OPEN) -> Scene:
    """Geometry of the current state. The finger parts' reach is widened by the opening still to come
    (Q_OPEN - finger_q; the fingers are only half open at the start of an episode)."""
    open_extra = max(0.0, Q_OPEN - finger_q)
    import mujoco
    m, d = _raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    sp = d.site_xpos[site].copy()
    R = d.site_xmat[site].reshape(3, 3)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten()); quat = np.array([q[1], q[2], q[3], q[0]])
    bodies: dict = {}
    support = -np.inf
    parts = []
    fa, _ = pad_state(m, d); fw = np.array([-fa[1], fa[0], 0.0])
    for g in range(m.ngeom):
        if not is_collision(m, g):
            continue
        gname = _name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        b = int(m.geom_bodyid[g]); root = int(m.body_rootid[b])
        bname = _name(m, mujoco.mjtObj.mjOBJ_BODY, b); rname = _name(m, mujoco.mjtObj.mjOBJ_BODY, root)
        if m.geom_type[g] == PLANE:
            support = max(support, float(d.geom_xpos[g][2])); continue
        if robot_geom(bname) or robot_geom(gname):
            if bname.startswith("gripper") or gname.startswith("gripper"):
                cor = geom_world_box(m, d, g) - sp
                finger = any(k in gname for k in FINGER_KEYS) or any(k in bname for k in FINGER_KEYS)
                r = float(np.max(np.linalg.norm(cor[:, :2], axis=1))) + (open_extra if finger else 0.0)
                eu = float(np.max(np.abs(cor @ fa))) + (open_extra if finger else 0.0); ew = float(np.max(np.abs(cor @ fw)))
                parts.append(GripperPart(gname or bname, float(cor[:, 2].min()), float(cor[:, 2].max()), r, finger, eu, ew))
            continue
        key = rname if rname not in ("world", "") else bname
        cor = geom_world_box(m, d, g)
        if key in bodies:
            B = bodies[key]; B.lo = np.minimum(B.lo, cor.min(0)); B.hi = np.maximum(B.hi, cor.max(0))
            B.corners = np.vstack([B.corners, cor]); B.geoms.append(g)
        else:
            bodies[key] = Body(key, cor.min(0), cor.max(0), cor, [g])
    axis, gap = pad_state(m, d)
    a, b_ = pad_geoms(m)
    pad_c = 0.5 * (d.geom_xpos[a][2] + d.geom_xpos[b_][2]) - sp[2]
    tip = min(p.z_lo for p in parts if p.finger)
    return Scene(bodies=bodies, support_z=float(support if np.isfinite(support) else 0.0), gripper=parts, site_pos=sp,
                 site_quat=quat, finger_axis=axis, pad_gap=gap, pad_center_dz=float(pad_c), tip_dz=float(tip), finger_q=float(finger_q))


def find_body(scene: Scene, obj: str) -> str:
    """Root body key of a task object name such as 'alphabet_soup_1'."""
    for k in scene.bodies:
        if k == obj or k.startswith(obj + "_") or k.startswith(obj):
            return k
    raise KeyError(f"{obj}: no body in {sorted(scene.bodies)}")


def find_body_prefix(scene: Scene, obj: str) -> str:
    """find_body, falling back to shorter prefixes ('desk_caddy_1_back' -> 'desk_caddy_1'): a container compartment
    named by its contain region."""
    name = obj
    while True:
        try:
            return find_body(scene, name)
        except KeyError:
            if "_" not in name:
                raise
            name = name.rsplit("_", 1)[0]


def contacts_with(sim, body_keys: set) -> list[tuple[str, str, float]]:
    """Active contacts between gripper/robot geoms and the given root bodies: (robot geom, body, dist)."""
    import mujoco
    m, d = _raw(sim); out = []
    for i in range(d.ncon):
        c = d.contact[i]
        for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            na = _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[ga]))
            rb = _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[int(m.geom_bodyid[gb])]))
            if robot_geom(na) and rb in body_keys:
                out.append((_name(m, mujoco.mjtObj.mjOBJ_GEOM, ga) or na, rb, float(c.dist)))
    return out


def min_clearance(sim, robot_geoms: list[int], obstacle_geoms: list[int], dmax: float = 0.05) -> float:
    """Smallest signed distance between any listed robot geom and obstacle geom (m, capped at dmax).
    mj_geomDistance occasionally returns exactly 0.0 for mesh pairs that are centimetres apart; an exact zero
    without an active contact between the two geoms is discarded."""
    import mujoco
    m, d = _raw(sim); best = dmax; ft = np.zeros(6)
    touching = {(int(d.contact[i].geom1), int(d.contact[i].geom2)) for i in range(d.ncon)}
    for a in robot_geoms:
        for b in obstacle_geoms:
            v = float(mujoco.mj_geomDistance(m, d, a, b, dmax, ft))
            if v == 0.0 and (a, b) not in touching and (b, a) not in touching:
                continue
            best = min(best, v)
    return best


def gripper_collision_geoms(sim) -> list[int]:
    import mujoco
    m, _ = _raw(sim)
    return [g for g in range(m.ngeom) if is_collision(m, g) and _name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])).startswith("gripper")]


def split_large(scene: Scene, keep=(), max_extent: float = 0.15) -> Scene:
    """Planning copy of `scene` in which every body not in `keep` whose horizontal extent exceeds `max_extent`
    is replaced by one Body per collision geom, keyed '<body>#<i>' and tested with its oriented box
    (Body.exact). Small objects keep their union box."""
    from dataclasses import replace
    bodies = {}
    for k, B in scene.bodies.items():
        ext = B.hi[:2] - B.lo[:2]
        if k in keep or len(B.geoms) < 2 or max(ext) <= max_extent:
            bodies[k] = B; continue
        for i, g in enumerate(B.geoms):
            cor = B.corners[8 * i: 8 * i + 8]
            bodies[f"{k}#{i}"] = Body(f"{k}#{i}", cor.min(0), cor.max(0), cor, [g], exact=True)
    return replace(scene, bodies=bodies)


def slice_tilted(scene: Scene, tol: float = 0.005, max_pieces: int = 40) -> Scene:
    """Planning copy of `scene` in which every single-geom (exact) body whose box is tilted is cut into slices along
    its tilted axes, so that each slice's top (Body.top) stays within `tol` of the box's real height under it.
    Keys '<key>~<j>' (owner() unchanged)."""
    from dataclasses import replace
    from .posed import obb
    bodies = {}
    for k, B in scene.bodies.items():
        if not B.exact or len(B.corners) != 8:
            bodies[k] = B; continue
        c, E, H = obb(B.corners)
        n = [1, 1, 1]
        for i in range(3):
            if np.linalg.norm(E[i, :2]) > 0.1:                         # an axis with a horizontal extent
                n[i] = int(min(max_pieces, max(1, np.ceil(2 * H[i] * abs(E[i, 2]) / tol))))
        if n == [1, 1, 1]:
            bodies[k] = B; continue
        j = 0
        for a in range(n[0]):
            for b in range(n[1]):
                for d in range(n[2]):
                    lo = [-H[i] + 2 * H[i] * q / n[i] for i, q in enumerate((a, b, d))]
                    hs = [H[i] / n[i] for i in range(3)]
                    cc = c + sum((lo[i] + hs[i]) * E[i] for i in range(3))
                    cor = np.array([cc + sx * hs[0] * E[0] + sy * hs[1] * E[1] + sz * hs[2] * E[2]
                                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                    bodies[f"{k}~{j}"] = Body(f"{k}~{j}", cor.min(0), cor.max(0), cor, list(B.geoms), exact=True, margin_dxy=B.margin_dxy); j += 1
    return replace(scene, bodies=bodies)


def owner(key: str) -> str:
    """Root body of a (possibly split, '<body>#<i>') scene key."""
    return key.split("#", 1)[0]


def refine_hand(scene: Scene, sim, split_dz: float = 0.05) -> Scene:
    """Planning copy of `scene` with the hand's single box part replaced by two parts measured from its
    collision mesh in the finger frame: the lower `split_dz` of the hand and the rest (the
    mesh bottom is 6 mm above its box and only +-21..24 mm wide across the fingers up to +0.08 m, where
    the box says +-39 mm; the box blocks grasps next to a bowl that the reference demonstrations make)."""
    import mujoco
    from dataclasses import replace
    m, d = _raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    fa, _ = pad_state(m, d); fw = np.array([-fa[1], fa[0], 0.0])
    parts = []
    for q in scene.gripper:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, q.name)
        if q.finger or g < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            parts.append(q); continue
        mid = m.geom_dataid[g]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a + k] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - sp
        z0 = float(V[:, 2].min())
        for lo, hi, tag in ((z0, z0 + split_dz, "lower"), (z0 + split_dz, float(V[:, 2].max()) + 1e-6, "upper")):
            sel = (V[:, 2] >= lo) & (V[:, 2] < hi)
            if not sel.any():
                continue
            W = V[sel]
            parts.append(GripperPart(f"{q.name}:{tag}", float(W[:, 2].min()), float(W[:, 2].max()), float(np.max(np.linalg.norm(W[:, :2], axis=1))),
                                     False, float(np.max(np.abs(W @ fa))), float(np.max(np.abs(W @ fw)))))
    return replace(scene, gripper=parts)


def refine_hand_level(scene: Scene, sim, band: float = 0.02, asym: bool = False) -> Scene:
    """Planning copy of `scene` whose hand part(s) are replaced by horizontal bands `band` high measured from the
    collision mesh in the grip-site frame, i.e. for the hand pointing straight down rather than at the snapshot's
    tilt. Assumes the finger axis is the site's x axis (gripper0_grip_site). asym: each band keeps its own extent on
    either side of the site along the finger axis (GripperPart.du)."""
    import mujoco
    from dataclasses import replace
    m, d = _raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]; Rs = d.site_xmat[site].reshape(3, 3)
    parts, done = [], set()
    for q in scene.gripper:
        gname = q.name.split(":", 1)[0]
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if q.finger or g < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            parts.append(q); continue
        if gname in done:
            continue
        done.add(gname)
        mid = m.geom_dataid[g]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = (m.mesh_vert[a:a + k] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - sp) @ Rs     # site frame (x finger axis, z down)
        up = -V[:, 2]; z0, z1 = float(up.min()), float(up.max())
        for j, lo in enumerate(np.arange(z0, z1, band)):
            sel = (up >= lo) & (up <= lo + band + 1e-6)
            if not sel.any():
                continue
            W = V[sel]
            if asym:
                lo_u, hi_u = float(W[:, 0].min()), float(W[:, 0].max())
                parts.append(GripperPart(f"{gname}:level{j}", float(up[sel].min()), float(up[sel].max()), float(np.max(np.linalg.norm(W[:, :2], axis=1))),
                                         False, 0.5 * (hi_u - lo_u), float(np.max(np.abs(W[:, 1]))), du=0.5 * (hi_u + lo_u)))
                continue
            parts.append(GripperPart(f"{gname}:level{j}", float(up[sel].min()), float(up[sel].max()), float(np.max(np.linalg.norm(W[:, :2], axis=1))),
                                     False, float(np.max(np.abs(W[:, 0]))), float(np.max(np.abs(W[:, 1])))))
    return replace(scene, gripper=parts)


def refine_hand_cells(scene: Scene, sim, split_dz: float = 0.05, band_u: float = 0.02) -> Scene:
    """refine_hand, finer: the hand's collision mesh in the two height bands of refine_hand, each cut into bands of
    `band_u` along the finger axis (mirrored to both sides). Every cell is a part offset along the finger axis
    (GripperPart.du) with the mesh's own width across it and its own bottom.
    Only common.profile.required_z / required_z_parts honour the offsets."""
    import mujoco
    from dataclasses import replace
    m, d = _raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    fa, _ = pad_state(m, d); fw = np.array([-fa[1], fa[0], 0.0])
    parts = []
    for q in scene.gripper:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, q.name)
        if q.finger or g < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            parts.append(q); continue
        mid = m.geom_dataid[g]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a + k] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - sp
        z0 = float(V[:, 2].min()); U = np.abs(V @ fa); W = np.abs(V @ fw)
        u_max = float(U.max())
        for lo, hi, tag in ((z0, z0 + split_dz, "lower"), (z0 + split_dz, float(V[:, 2].max()) + 1e-6, "upper")):
            for j in range(int(np.ceil(u_max / band_u))):
                ua, ub = j * band_u, min(u_max, (j + 1) * band_u) + 1e-6
                sel = (V[:, 2] >= lo) & (V[:, 2] < hi) & (U >= ua) & (U < ub)
                if not sel.any():
                    continue
                eu = 0.5 * (float(U[sel].max()) - ua) if j else float(U[sel].max())    # the middle cell is centred on the site
                du = ua + eu if j else 0.0
                for sgn in ((1.0, -1.0) if j else (1.0,)):
                    parts.append(GripperPart(f"{q.name}:{tag}:{sgn * j:+.0f}", float(V[sel, 2].min()), float(V[sel, 2].max()),
                                             float(np.max(np.linalg.norm(V[sel, :2], axis=1))), False, eu, float(W[sel].max()), du=sgn * du))
    return replace(scene, gripper=parts)


def tables_as_support(scene: Scene, min_extent: float = 0.5) -> Scene:
    """Planning copy of `scene` in which table bodies (horizontal extent above `min_extent`) are removed from the
    obstacles and their top becomes the support height, so the fingertips keep floor_clear above them at a grasp
    instead of the obstacle margin."""
    from dataclasses import replace
    bodies, support = {}, scene.support_z
    for k, B in scene.bodies.items():
        if "table" in owner(k) and min(B.hi[:2] - B.lo[:2]) > min_extent:
            support = max(support, float(B.hi[2])); continue
        bodies[k] = B
    return replace(scene, bodies=bodies, support_z=support)


def finger_cloud(scene: Scene, sim, n_edge: int = 6) -> np.ndarray:
    """Points of both fingers' collision geoms (meshes: vertices and points on every vertex pair; pads: box corners and
    edges) relative to the grip site in (finger axis u, across w, z) coordinates, each finger moved out to fully open
    (Q_OPEN). The box parts reach 67 mm along u at every height; the meshes at the pads' and tips' heights only 38-52 mm."""
    import mujoco
    m, d = _raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    fa = np.r_[scene.finger_axis[:2], 0.0]; fa = fa / max(float(np.linalg.norm(fa)), 1e-12); fw = np.array([-fa[1], fa[0], 0.0])
    open_extra = max(0.0, Q_OPEN - scene.finger_q)
    out = []
    for q in scene.gripper:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, q.name.split(":")[0])
        if not q.finger or g < 0:
            continue
        R = d.geom_xmat[g].reshape(3, 3); p = d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V = m.mesh_vert[a:a + k] @ R.T + p - sp
        else:
            h = m.geom_size[g]
            V = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])]) @ R.T + p - sp
        t = np.linspace(0.0, 1.0, n_edge)[1:-1]
        i, j = np.triu_indices(len(V), 1)
        P = np.vstack([V] + [V[i] + f * (V[j] - V[i]) for f in t])
        su = P @ fa
        su = su + np.sign(float(np.mean(V @ fa))) * open_extra
        out.append(np.c_[su, P @ fw, P[:, 2]])
    return np.vstack(out) if out else np.zeros((0, 3))


def refine_fingers(scene: Scene, sim, tip_dz: float = 0.012) -> Scene:
    """Planning copy of `scene` with each finger's box part replaced by two parts measured from its collision
    mesh: the fingertip (lowest `tip_dz`) and the rest. The finger widens toward its base: its box is 28 mm
    thick along the finger axis while the tip is 14 mm (the box puts the lowest point of a tilted
    closed finger 29 mm to the side of the real tip). Pads (boxes) are kept."""
    import mujoco
    from dataclasses import replace
    m, d = _raw(sim)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site"); sp = d.site_xpos[site]
    fa, _ = pad_state(m, d); fw = np.array([-fa[1], fa[0], 0.0])
    open_extra = max(0.0, Q_OPEN - scene.finger_q)
    parts = []
    for q in scene.gripper:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, q.name)
        if not q.finger or g < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            parts.append(q); continue
        mid = m.geom_dataid[g]; a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a + k] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - sp
        z0 = float(V[:, 2].min())
        for lo, hi, tag in ((z0, z0 + tip_dz, "tip"), (z0 + tip_dz, float(V[:, 2].max()) + 1e-6, "base")):
            sel = (V[:, 2] >= lo) & (V[:, 2] < hi)
            if not sel.any():
                continue
            W = V[sel]
            parts.append(GripperPart(f"{q.name}:{tag}", float(W[:, 2].min()), float(W[:, 2].max()),
                                     float(np.max(np.linalg.norm(W[:, :2], axis=1))) + open_extra, True,
                                     float(np.max(np.abs(W @ fa))) + open_extra, float(np.max(np.abs(W @ fw)))))
    tip = min(q.z_lo for q in parts if q.finger)                       # the mesh tip (-10 mm) is 3 mm above the finger box (-13 mm)
    return replace(scene, gripper=parts, tip_dz=float(tip))
