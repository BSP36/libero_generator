"""Goal regions as the BDDL predicates evaluate them."""
from __future__ import annotations

import numpy as np


def contain_region(env, dest: str):
    """(lb, ub) of `dest`'s contain region as In(obj, region) evaluates it (SiteObject.in_box: centre =
    site position, half extent = |R size|, floor lowered by 1 cm; only the object's body origin must be
    inside, no contact needed), or None when the destination has no contain region."""
    env = getattr(env, "env", env)
    sites = getattr(env, "object_sites_dict", {}) or {}
    base = dest.rsplit("_main", 1)[0]
    names = [n for n in sites if n.startswith(base) and "contain" in n]
    if not names:
        return None
    n = names[0]; so = sites[n]
    pos = np.array(env.sim.data.get_site_xpos(n)); mat = np.array(env.sim.data.get_site_xmat(n))
    ts = np.abs(mat @ np.asarray(so.size, float)); lb = pos - ts; lb[2] -= 0.01
    return lb, pos + ts


def free_point(lo_xy, hi_xy, occupants, radius: float, margin: float = 0.01, grid: int = 9, shrink: float | None = None):
    """A point of the box [lo_xy, hi_xy] (shrunk by `radius`) for an object of footprint radius `radius`:
    the centre if no occupant's box comes within radius + margin of it, otherwise the grid point with the
    largest clearance to the occupants (ties: nearest to the centre). None when there are no occupants
    (callers then keep their default goal). Occupants: scene Bodies already in the region (an object in the
    basket, a pot on the burner)."""
    import numpy as np
    lo, hi = np.asarray(lo_xy, float), np.asarray(hi_xy, float)
    if not occupants:
        return None
    c = 0.5 * (lo + hi)
    sh = radius if shrink is None else shrink                     # how far candidate points stay inside the box
    a, b = lo + sh, hi - sh
    a, b = np.minimum(a, c), np.maximum(b, c)

    def clearance(p):
        d = []
        for B in occupants:
            dx = np.maximum(0.0, np.maximum(B.lo[:2] - p, p - B.hi[:2]))
            d.append(float(np.linalg.norm(dx)))
        return min(d) - radius
    if clearance(c) >= margin:
        return c
    best = None
    for x in np.linspace(a[0], b[0], grid):
        for y in np.linspace(a[1], b[1], grid):
            p = np.array([x, y]); cl = clearance(p)
            key = (round(cl, 4), -float(np.linalg.norm(p - c)))
            if best is None or key > best[0]:
                best = (key, p)
    return best[1]
