"""Enclosure clearance: does the gripper fit inside a container's interior (an open drawer, a caddy compartment, a shelf bay)?

    enc = interior_box(boxes, point)                      # free box around `point` bounded by the scene's geom boxes
    m = inside_margin(points_world, enc)                  # >= 0: every point below the rim is inside (m = smallest inward distance)
    m, part = gripper_inside(hand, p, R, R0, enc, gap)    # fingers (and optionally the hand) at a pose, open to `gap`

The interior is an oriented box in the frame of the floor geom under the point: the floor, the nearest wall on each side
(an absent wall leaves the side open), the rim (the lowest wall top) and a ceiling when a geom overhangs the point. Points
above the rim are not tested. Read-only, numpy only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import posed


@dataclass
class Enclosure:
    origin: np.ndarray                 # (3,) world point the interior was cast from (local frame origin)
    axes: np.ndarray                   # (3, 3) rows e1, e2, up (world)
    lo: np.ndarray                     # (3,) interior min in the local frame: (-e1 wall, -e2 wall, floor top)
    hi: np.ndarray                     # (3,) interior max: (+e1 wall, +e2 wall, rim = lowest wall top)
    ceiling: float = np.inf            # local height of an overhang above the origin (inf: none)
    walls: dict = field(default_factory=dict)   # side ('+e1', '-e1', '+e2', '-e2', 'floor', 'ceiling') -> geom key

    def local(self, pts):
        return (np.asarray(pts, float).reshape(-1, 3) - self.origin) @ self.axes.T

    def world(self, q):
        return self.origin + np.asarray(q, float).reshape(-1, 3) @ self.axes

    @property
    def size(self):
        return self.hi - self.lo

    def summary(self) -> dict:
        return dict(size_mm=np.round(1000 * np.where(np.isfinite(self.size), self.size, -1), 1).tolist(),
                    lo=np.round(self.lo, 4).tolist(), hi=np.round(self.hi, 4).tolist(),
                    ceiling=None if not np.isfinite(self.ceiling) else round(float(self.ceiling), 4), walls=dict(self.walls))


def _local_boxes(obs, origin, axes):
    """(n, 2, 3) axis-aligned boxes of the oriented obstacle boxes in the frame (origin, axes)."""
    C, E, H, _ = obs
    if len(C) == 0:
        return np.zeros((0, 2, 3))
    c = (C - origin) @ axes.T                                           # centres in the local frame
    half = np.einsum("nij,kj->nik", E, axes)                            # (n, 3 own axes, 3 local) direction cosines
    ext = np.einsum("ni,nik->nk", H, np.abs(half))                      # local half extents of the oriented box
    return np.stack([c - ext, c + ext], axis=1)


def floor_axes(obs, point, below: float = 0.05):
    """Horizontal axes (e1, e2, up) of the largest-footprint geom box right under `point` (within `below`), or world axes."""
    C, E, H, _ = obs
    up = np.array([0.0, 0.0, 1.0])
    best, ax = -1.0, None
    for i in range(len(C)):
        loc = np.einsum("j,kj->k", point - C[i], E[i])                  # point in the box's own frame
        k = int(np.argmax(np.abs(E[i] @ up)))                           # the box axis nearest to vertical
        hz = [j for j in range(3) if j != k]
        if any(abs(loc[j]) > H[i][j] for j in hz):
            continue
        top = float(C[i] @ up + H[i] @ np.abs(E[i] @ up))
        if not (point[2] - below <= top <= point[2] + 1e-6):
            continue
        area = float(H[i][hz[0]] * H[i][hz[1]])
        if area > best:
            e1 = E[i][hz[0]] - (E[i][hz[0]] @ up) * up; e1 = e1 / max(np.linalg.norm(e1), 1e-12)
            best, ax = area, np.array([e1, np.cross(up, e1), up])
    return ax if ax is not None else np.eye(3)


def interior_box(boxes, point, skip=(), keys=None, axes=None, ray_halfwidth: float = 0.002, band_lo: float = 0.004,
                 below: float = 0.05) -> Enclosure | None:
    """The free interior box around `point` (world, e.g. the target's centre) bounded by the geom boxes of `boxes` (a
    common.scene.Scene; split or not) minus `skip` (keys / root names, e.g. the target); `keys`: only these owners (root names
    or keys) bound the interior (None: every body). None when no floor lies under the point."""
    from .scene import owner
    point = np.asarray(point, float)
    obs = posed.obstacles(boxes, skip=skip)
    if keys is not None:
        sel = [i for i, k in enumerate(obs[3]) if k in keys or owner(k) in keys or owner(k).split("~")[0] in keys]
        obs = (obs[0][sel], obs[1][sel], obs[2][sel], [obs[3][i] for i in sel])
    if len(obs[0]) == 0:
        return None
    ax = floor_axes(obs, point, below) if axes is None else np.asarray(axes, float)
    L = _local_boxes(obs, point, ax); lo, hi = L[:, 0], L[:, 1]; K = obs[3]
    under = (lo[:, 0] < 0) & (hi[:, 0] > 0) & (lo[:, 1] < 0) & (hi[:, 1] > 0)
    fl = np.flatnonzero(under & (hi[:, 2] <= 1e-6) & (hi[:, 2] >= -below))
    if len(fl) == 0:
        return None
    f = int(fl[np.argmax(hi[fl, 2])]); floor = float(hi[f, 2])
    ce = np.flatnonzero(under & (lo[:, 2] > 0))
    ceiling = float(lo[ce, 2].min()) if len(ce) else np.inf
    walls = {"floor": K[f]}
    if len(ce):
        walls["ceiling"] = K[int(ce[np.argmin(lo[ce, 2])])]
    band = (hi[:, 2] > floor + band_lo) & (lo[:, 2] < 0.0)              # spans the band between the floor and the point
    out_lo = np.array([-np.inf, -np.inf, floor]); out_hi = np.array([np.inf, np.inf, np.inf])
    rim = np.inf
    for a in (0, 1):
        b = 1 - a
        across = (lo[:, b] < ray_halfwidth) & (hi[:, b] > -ray_halfwidth)
        for sgn, name in ((1, "+e%d" % (a + 1)), (-1, "-e%d" % (a + 1))):
            side = (lo[:, a] > 0) if sgn > 0 else (hi[:, a] < 0)
            cand = np.flatnonzero(band & across & side)
            if len(cand) == 0:
                continue
            face = lo[cand, a] if sgn > 0 else -hi[cand, a]
            j = int(cand[np.argmin(face)])
            if sgn > 0:
                out_hi[a] = float(lo[j, a])
            else:
                out_lo[a] = float(hi[j, a])
            rim = min(rim, float(hi[j, 2])); walls[name] = K[j]
    out_hi[2] = rim
    return Enclosure(origin=point.copy(), axes=ax, lo=out_lo, hi=out_hi, ceiling=ceiling, walls=walls)


def inside_margin(points_world, enc: Enclosure, above_rim: float = 0.0) -> float:
    """Smallest inward distance of the points that lie below the rim (+ above_rim) to the interior's lateral faces and floor
    (negative: that far outside); +inf when no point is below the rim."""
    q = enc.local(points_world)
    sel = q[:, 2] < enc.hi[2] + above_rim
    if not sel.any():
        return np.inf
    q = q[sel]
    d = np.minimum.reduce([q[:, 0] - enc.lo[0], enc.hi[0] - q[:, 0], q[:, 1] - enc.lo[1], enc.hi[1] - q[:, 1], q[:, 2] - enc.lo[2]])
    return float(d.min())


def _parts(hand, gap, fingers_only: bool, spacing: float):
    """[(name, points)] of the gripper in the snapshot frame: the fingers at the inner gap `gap` (rim_pitch._finger_points
    model: each finger keeps its thickness, inner faces at +-gap/2), and the hand parts unless fingers_only."""
    u = np.r_[hand.finger_axis[:2], 0.0]; u = u / max(np.linalg.norm(u), 1e-12); w = np.array([-u[1], u[0], 0.0])
    from .scene import Q_OPEN
    open_extra = max(0.0, Q_OPEN - hand.finger_q)
    out = []
    for q in hand.gripper:
        if q.finger:
            th = max(0.004, q.eu - open_extra - 0.5 * hand.pad_gap)
            for s in (1.0, -1.0):
                lo_u, hi_u = s * 0.5 * gap, s * (0.5 * gap + th)
                out.append((f"{q.name}{'+' if s > 0 else '-'}", _grid(min(lo_u, hi_u), max(lo_u, hi_u), q, u, w, spacing)))
        elif not fingers_only:
            out.append((q.name, _grid(q.du - q.eu, q.du + q.eu, q, u, w, spacing)))
    return out


def _grid(lo_u, hi_u, q, u, w, spacing):
    nu = max(2, int(np.ceil((hi_u - lo_u) / spacing)) + 1); nw = max(2, int(np.ceil(2 * q.ew / spacing)) + 1)
    nz = max(2, int(np.ceil((q.z_hi - q.z_lo) / spacing)) + 1)
    a, b, c = np.meshgrid(np.linspace(lo_u, hi_u, nu), np.linspace(-q.ew, q.ew, nw), np.linspace(q.z_lo, q.z_hi, nz), indexing="ij")
    return a.reshape(-1, 1) * u + b.reshape(-1, 1) * w + c.reshape(-1, 1) * np.array([0.0, 0.0, 1.0])


def gripper_inside(hand, p, R, R0, enc: Enclosure, gap: float, fingers_only: bool = False, spacing: float = 0.006):
    """(smallest inward margin, part name) of the gripper of `hand` (a refined snapshot: common.scene.refine_hand /
    refine_fingers) posed at site position p, orientation R (R0 = the snapshot's orientation), the fingers open to the inner
    gap `gap`: every point of the fingers (and of the hand unless fingers_only) below the rim must be inside the interior."""
    M = (np.asarray(R) @ np.asarray(R0).T).T
    best = (np.inf, "")
    for name, P in _parts(hand, gap, fingers_only, spacing):
        m = inside_margin(np.asarray(p, float) + P @ M, enc)
        if m < best[0]:
            best = (m, name)
    return best

