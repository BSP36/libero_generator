"""Clearance of a gripper in an arbitrary orientation (tilted hands): the gripper parts as point grids in
the snapshot's site frame, posed along a path, against the scene boxes as oriented boxes.

common.profile models the gripper as vertical parts over the floor plan (enough for a hand pointing
down); a tilted hand (open_close's hook, 45 deg) needs the posed geometry. Distances are point-to-box
distances (the parts are sampled every `spacing`), i.e. exact up to the sampling."""
from __future__ import annotations

import os

import numpy as np

from .scene import Scene


def obb(corners: np.ndarray):
    """(centre, unit axes (3, 3) as rows, half sizes (3,)) of a box from its 8 corners (geom_world_box order)."""
    P = np.asarray(corners, float); c = P.mean(0)
    E, H = [], []
    for i in (4, 2, 1):
        e = P[i] - P[0]; n = float(np.linalg.norm(e))
        E.append(e / n if n > 1e-12 else np.eye(3)[len(E)]); H.append(0.5 * n)
    return c, np.array(E), np.array(H)


def obstacles(scene: Scene, skip=()):
    """Oriented boxes of every geom of the scene bodies not in `skip` (keys or root names)."""
    from .scene import owner
    C, E, H, K = [], [], [], []
    for k, B in scene.bodies.items():
        if k in skip or owner(k) in skip:
            continue
        for i in range(len(B.geoms)):
            c, e, h = obb(B.corners[8 * i: 8 * i + 8]); C.append(c); E.append(e); H.append(h); K.append(k)
    return np.array(C), np.array(E), np.array(H), K


def part_points(scene: Scene, closed: bool = False, spacing: float = 0.008):
    """Point grids of the gripper parts in the snapshot frame (world axes at the snapshot orientation,
    origin at the site). closed=True shrinks the fingers to their closed position (each finger keeps its
    thickness, inner face on the site plane)."""
    u = np.r_[scene.finger_axis[:2], 0.0]; w = np.array([-u[1], u[0], 0.0]); z = np.array([0.0, 0.0, 1.0])
    out = []
    from .scene import Q_OPEN
    open_extra = max(0.0, Q_OPEN - scene.finger_q)
    for q in scene.gripper:
        lo_u, hi_u = -q.eu, q.eu
        if not q.finger and getattr(q, "du", 0.0):                 # a hand band off-centre along the finger axis (refine_hand_level)
            lo_u, hi_u = q.du - q.eu, q.du + q.eu
        if q.finger and closed:
            th = max(0.004, q.eu - open_extra - 0.5 * scene.pad_gap)
            lo_u, hi_u = -th, th                                     # both fingers together around the site plane
        nu = max(2, int(np.ceil((hi_u - lo_u) / spacing)) + 1); nw = max(2, int(np.ceil(2 * q.ew / spacing)) + 1)
        nz = max(2, int(np.ceil((q.z_hi - q.z_lo) / spacing)) + 1)
        a, b, cz = np.meshgrid(np.linspace(lo_u, hi_u, nu), np.linspace(-q.ew, q.ew, nw), np.linspace(q.z_lo, q.z_hi, nz), indexing="ij")
        pts = a.reshape(-1, 1) * u + b.reshape(-1, 1) * w + cz.reshape(-1, 1) * z
        out.append((q.name, pts))
    return out


_PRUNE = os.environ.get("LG_POSED_PRUNE", "off").lower() in ("on", "1", "true", "yes")   # opt-in pruned clearance queries


def _clearance_pruned(points_world, C, E, H):
    """clearance() with the boxes that cannot hold the minimum left out (same result, bit for bit: the kept boxes
    keep their order and each point-box distance is computed by the same expression)."""
    n = len(points_world); k = 64; nc = -(-n // k)
    Pp = np.concatenate([points_world, np.repeat(points_world[-1:], nc * k - n, 0)]).reshape(nc, k, 3)   # index chunks of the
    m = 0.5 * (Pp.min(1) + Pp.max(1)); rp = np.sqrt(((Pp - m[:, None]) ** 2).sum(2).max(1))           # (grid) part points
    lb = (np.linalg.norm(C[None] - m[:, None], axis=2) - rp[:, None]).min(0) - np.linalg.norm(H, axis=1)
    j0 = int(np.argmin(lb))
    d0 = np.einsum("pk,jk->pj", points_world - C[j0], E[j0])
    ub = float(np.linalg.norm(np.maximum(np.abs(d0) - H[j0], 0.0), axis=1).min())
    keep = np.flatnonzero(lb <= ub + 1e-9)
    d = np.einsum("pok,ojk->poj", points_world[:, None, :] - C[keep][None], E[keep])
    ex = np.maximum(np.abs(d) - H[keep][None], 0.0)
    dist = np.linalg.norm(ex, axis=2)
    i = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return float(dist[i]), int(keep[i[1]])


def clearance(points_world: np.ndarray, obs) -> tuple[float, int]:
    """(smallest distance from any point to any box, index of that box)."""
    C, E, H, _ = obs
    if len(C) == 0:
        return np.inf, -1
    if _PRUNE and len(C) > 8:
        return _clearance_pruned(points_world, C, E, H)
    d = np.einsum("pok,ojk->poj", points_world[:, None, :] - C[None], E)      # (points, boxes, 3) local coordinates
    ex = np.maximum(np.abs(d) - H[None], 0.0)
    dist = np.linalg.norm(ex, axis=2)
    i = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return float(dist[i]), int(i[1])


def path_clearance(P, Rs, R0, parts, obs, every: int = 1):
    """Smallest clearance along a posed path (site positions P, orientations Rs; parts from part_points
    taken at orientation R0) and (step, part, box key) where it occurs."""
    best = (np.inf, None)
    allp = np.vstack([p for _, p in parts]); owner_idx = np.concatenate([[i] * len(p) for i, (_, p) in enumerate(parts)])
    for k in range(0, len(P), every):
        W = P[k] + allp @ (Rs[k] @ R0.T).T
        dist, j = clearance(W, obs)
        if dist < best[0]:
            C, E, H, K = obs
            dd = np.linalg.norm(np.maximum(np.abs(np.einsum("pk,jk->pj", W - C[j], E[j])) - H[j], 0.0), axis=1)
            best = (dist, (k, parts[int(owner_idx[int(np.argmin(dd))])][0], K[j]))
    return best


class PointClusters:
    """Gripper parts prepared for many posed clearance queries (tilted.release sweeps): the stacked part points and
    a partition of them into grid cells of `cell` (part frame), each with its centre and radius. Used by path_clearance_pruned,
    which returns exactly path_clearance's result."""

    def __init__(self, parts, cell: float = 0.02):
        self.parts = parts
        self.allp = np.vstack([p for _, p in parts])
        self.owner_idx = np.concatenate([[i] * len(p) for i, (_, p) in enumerate(parts)])
        key = np.floor(self.allp / cell).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        self.label = inv                                                # cluster of each point
        n = int(inv.max()) + 1 if len(inv) else 0
        self.centre = np.zeros((n, 3)); self.radius = np.zeros(n); self.rep = np.zeros(n, dtype=np.int64)
        for c in range(n):
            idx = np.flatnonzero(inv == c)
            q = self.allp[idx]; m = q.mean(0); d = np.linalg.norm(q - m, axis=1)
            self.centre[c] = m; self.radius[c] = float(d.max()); self.rep[c] = int(idx[int(np.argmin(d))])


def fingerprint(*xs) -> bytes:
    """Digest of the exact values (array bytes, shapes, dtypes; numbers by repr; strings) of the arguments."""
    import hashlib
    h = hashlib.blake2b(digest_size=20)

    def add(x):
        if isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            h.update(f"a{a.dtype.str}{a.shape}".encode()); h.update(a.tobytes())
        elif isinstance(x, (list, tuple)):
            h.update(f"l{len(x)}(".encode())
            for y in x:
                add(y)
            h.update(b")")
        elif isinstance(x, (str, bytes)):
            h.update(b"s" + (x.encode() if isinstance(x, str) else x) + b"\0")
        elif isinstance(x, (bool, int, float, np.integer, np.floating)) or x is None:
            h.update(f"n{type(x).__name__}{x!r}".encode())
        else:
            raise TypeError(f"fingerprint: {type(x).__name__}")
    for x in xs:
        add(x)
    return h.digest()


_CLUSTERS: dict = {}


def clusters_of(parts) -> PointClusters:
    """PointClusters of the parts, memoised by their exact values."""
    key = fingerprint([(n, q) for n, q in parts])
    pc = _CLUSTERS.get(key)
    if pc is None:
        if len(_CLUSTERS) >= 64:
            _CLUSTERS.clear()
        pc = _CLUSTERS[key] = PointClusters(parts)
    return pc


def _box_dist(points, C, E, H):
    """(points, boxes) point-to-box distances (the formula of clearance; used only for bounds)."""
    d = np.einsum("pok,ojk->poj", points[:, None, :] - C[None], E)
    return np.linalg.norm(np.maximum(np.abs(d) - H[None], 0.0), axis=2)


_SLACK = 1e-7                       # m; bounds are compared with this slack, far above the rounding of the distances


def clearance_pruned(W: np.ndarray, obs, pc: PointClusters, Wc: np.ndarray) -> tuple[float, int]:
    """clearance(W, obs) without the (point, box) pairs that cannot hold the minimum. W: the posed points (pc.allp
    posed), Wc: the posed cluster centres. The minimum and the first (point, box) pair that holds it are those of
    clearance."""
    C, E, H, _ = obs
    if len(C) == 0:
        return np.inf, -1
    U = float(_box_dist(W[pc.rep], C, E, H).min())
    lb = _box_dist(Wc, C, E, H) - pc.radius[:, None]
    keep = lb <= U + _SLACK                                             # (clusters, boxes)
    kc = keep.any(1); kb = np.flatnonzero(keep.any(0))
    kp = np.flatnonzero(kc[pc.label])
    d = np.einsum("pok,ojk->poj", W[kp][:, None, :] - C[kb][None], E[kb])
    ex = np.maximum(np.abs(d) - H[kb][None], 0.0)
    dist = np.linalg.norm(ex, axis=2)
    i = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return float(dist[i]), int(kb[i[1]])


def path_clearance_pruned(P, Rs, R0, pc: PointClusters, obs, every: int = 1):
    """path_clearance(P, Rs, R0, pc.parts, obs, every) computed with clearance_pruned: the same value and binding."""
    best = (np.inf, None)
    allp, owner_idx, parts = pc.allp, pc.owner_idx, pc.parts
    for k in range(0, len(P), every):
        M = (Rs[k] @ R0.T).T
        W = P[k] + allp @ M
        dist, j = clearance_pruned(W, obs, pc, P[k] + pc.centre @ M)
        if dist < best[0]:
            C, E, H, K = obs
            dd = np.linalg.norm(np.maximum(np.abs(np.einsum("pk,jk->pj", W - C[j], E[j])) - H[j], 0.0), axis=1)
            best = (dist, (k, parts[int(owner_idx[int(np.argmin(dd))])][0], K[j]))
    return best


def path_clearance_exact_fast(P, Rs, R0, parts, obs, every: int = 1):
    """path_clearance (same value and binding) through path_clearance_pruned with the parts' memoised clusters: for the
    tilted chain's hand mesh (~35k points), whose plain clearance dominates the planning time."""
    return path_clearance_pruned(P, Rs, R0, clusters_of(parts), obs, every)
