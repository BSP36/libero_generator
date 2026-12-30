"""Planar geometry: footprints of box sets, rectangle-vs-box tests, bowed horizontal paths."""
from __future__ import annotations

import numpy as np

def footprint(corners: np.ndarray):
    """Centre, unit principal axes (2, 2) and widths of the horizontal footprint of a box set."""
    xy = corners[:, :2]; c0 = 0.5 * (xy.min(0) + xy.max(0))
    w, V = np.linalg.eigh(np.cov((xy - xy.mean(0)).T)); axes = V.T[::-1]          # major axis first
    proj = (xy - c0) @ axes.T; lo, hi = proj.min(0), proj.max(0)
    return c0 + axes.T @ (0.5 * (lo + hi)), axes, hi - lo


def rect_hits_box(c, u, eu, ew, lo, hi) -> bool:
    """Separating-axis test: rectangle (centre c, unit axis u, half extents eu along u / ew across) vs
    axis-aligned box [lo, hi] in the plane."""
    w = np.array([-u[1], u[0]]); bc = 0.5 * (lo[:2] + hi[:2]); bh = 0.5 * (hi[:2] - lo[:2]); d = c - bc
    if abs(d[0]) > abs(u[0]) * eu + abs(w[0]) * ew + bh[0]:
        return False
    if abs(d[1]) > abs(u[1]) * eu + abs(w[1]) * ew + bh[1]:
        return False
    if abs(d @ u) > eu + abs(u[0]) * bh[0] + abs(u[1]) * bh[1]:
        return False
    if abs(d @ w) > ew + abs(w[0]) * bh[0] + abs(w[1]) * bh[1]:
        return False
    return True



def body_boxes(bodies) -> tuple[np.ndarray, np.ndarray]:
    """(centres (n, 2), half sizes (n, 2)) of the bodies' xy boxes, as rect_hits_box computes them from lo / hi."""
    lo = np.array([B.lo[:2] for B in bodies], float).reshape(-1, 2); hi = np.array([B.hi[:2] for B in bodies], float).reshape(-1, 2)
    return 0.5 * (lo + hi), 0.5 * (hi - lo)


def rect_hits_box_mask(c, u, eu, ew, bc, bh) -> np.ndarray:
    """rect_hits_box for many boxes (bc, bh from body_boxes; eu / ew scalars or one per box; c (2,) or (n, 2)) with the same
    floating-point expressions in the same order, so every entry equals rect_hits_box's verdict."""
    w0, w1 = -u[1], u[0]
    c = np.asarray(c, float)
    d0 = c[..., 0] - bc[:, 0]; d1 = c[..., 1] - bc[:, 1]
    m = ~(np.abs(d0) > abs(u[0]) * eu + abs(w0) * ew + bh[:, 0])
    m &= ~(np.abs(d1) > abs(u[1]) * eu + abs(w1) * ew + bh[:, 1])
    m &= ~(np.abs(d0 * u[0] + d1 * u[1]) > eu + abs(u[0]) * bh[:, 0] + abs(u[1]) * bh[:, 1])
    m &= ~(np.abs(d0 * w0 + d1 * w1) > ew + abs(w0) * bh[:, 0] + abs(w1) * bh[:, 1])
    return m


def _rect_inside(c, u, eu, ew, lo, hi) -> bool:
    """Rectangle (centre c, axis u, half extents) entirely inside the axis-aligned box [lo, hi] (xy)."""
    w = np.array([-u[1], u[0]]); ex = abs(u[0]) * eu + abs(w[0]) * ew; ey = abs(u[1]) * eu + abs(w[1]) * ew
    return lo[0] <= c[0] - ex and c[0] + ex <= hi[0] and lo[1] <= c[1] - ey and c[1] + ey <= hi[1]


def hpath(a, b, u, bulge: float = 0.0) -> np.ndarray:
    """Horizontal path a -> b at progress u in [0, 1], bowed sideways by bulge * 4u(1-u)."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d)
    n = np.array([-d[1], d[0]]) / L if L > 1e-9 else np.zeros(2)
    u = np.asarray(u, float)
    return a + np.multiply.outer(u, d) + np.multiply.outer(bulge * 4 * u * (1 - u), n)


def rect_hits_corners(c, u, eu, ew, cor) -> bool:
    """Separating-axis test: rectangle (centre c, unit axis u, half extents eu / ew) vs the xy projection
    of a box given by its 8 corners (common.scene.geom_world_box order). Exact for any box orientation:
    the projection's edges are projections of the box edges, so their normals plus u and w separate."""
    c = np.asarray(c, float); u = np.asarray(u, float); w = np.array([-u[1], u[0]])
    P = np.asarray(cor, float)[:, :2]
    axes = [u, w]
    for i in (4, 2, 1):                                   # box edges along local x, y, z
        e = P[i] - P[0]; n = np.linalg.norm(e)
        if n > 1e-9:
            axes.append(np.array([-e[1], e[0]]) / n)
    for a in axes:
        pr = P @ a; rc = c @ a; rr = eu * abs(u @ a) + ew * abs(w @ a)
        if pr.min() > rc + rr or pr.max() < rc - rr:
            return False
    return True
