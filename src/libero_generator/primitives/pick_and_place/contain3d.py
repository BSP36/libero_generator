"""3-D clearance of the drop into a fixture region (pick_and_place In(obj, drawer), option `contain_drop3d`).

The fixture's geoms are oriented boxes, the hand its measured mesh parts and the held object its geom boxes, lowered by
the rim-grasp sag allowance. fn(xy) is the lowest site height at which they keep `margin` from the fixture at each route
point, searched from above."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S


def fixture_roots(boxes, key: str) -> set:
    """Root names of the planning scene's bodies that belong to the fixture body `key` (split keys '<body>#<i>')."""
    return {S.owner(k).split("~")[0] for k in boxes.bodies if S.owner(k).split("~")[0] == key} or {key}


def contain_requirement(ctx, snap, boxes, held: str, key: str, start_zone: float, sag_deg: float, margin: float,
                        every: int = 4, hmax: float = 0.30, hmin: float = 0.25, grid: int = 3):
    """(roots, fn) for place.plan_place's req3: fn(xy (n, 2)) -> (lowest site height clear of the fixture `key` in 3-D at
    each point, label). Points within start_zone of xy[0] are free (the lift out of the grasp, as the column model)."""
    roots = fixture_roots(boxes, key)
    fix = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k).split("~")[0] in roots})
    obs = posed.obstacles(fix)
    if len(obs[0]) == 0:
        return roots, lambda xy: (np.full(len(xy), -np.inf), "")
    site = np.asarray(snap.site_pos, float)
    hand = S.refine_hand(snap, ctx.env.sim)
    pts_h = np.vstack([q for _, q in posed.part_points(hand, closed=True, spacing=0.012)])
    Bh = snap.bodies[held]; g = np.linspace(-1.0, 1.0, int(grid))
    pts_o = []
    for i in range(len(Bh.geoms)):                                      # each geom box of the held object: a point grid
        cc, E, H = posed.obb(Bh.corners[8 * i: 8 * i + 8])
        pts_o += [cc + (a * H[0]) * E[0] + (bb * H[1]) * E[1] + (q * H[2]) * E[2] for a in g for bb in g for q in g]
    pts_o = np.array(pts_o) - site
    reach = float(np.max(np.linalg.norm(pts_o[:, :2], axis=1)))
    sag = reach * np.sin(np.radians(sag_deg))
    pts = np.vstack([pts_h] + [pts_o - np.r_[0.0, 0.0, f * sag] for f in (0.0, 0.5, 1.0)])
    z0 = float(site[2]); step = 2.0 * margin                            # a blocked band is >= 2 margins thick: none is skipped
    cache = {}

    def clear(q, z):
        return posed.clearance(np.r_[q, z] + pts, obs)[0] >= margin

    def lowest(q):
        key_ = (round(float(q[0]), 3), round(float(q[1]), 3))           # routes share points (1 mm cells)
        if key_ in cache:
            return cache[key_]
        hi = z0 + hmax
        if not clear(q, hi):
            cache[key_] = hi; return hi
        lo = None
        for zz in np.arange(hi - step, z0 - hmin - 1e-9, -step):
            if not clear(q, zz):
                lo = zz; break
            hi = zz
        if lo is None:
            cache[key_] = -np.inf; return -np.inf
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if clear(q, mid) else (mid, hi)
        cache[key_] = hi
        return hi

    def fn(xy):
        xy = np.asarray(xy, float); n = len(xy); out = np.full(n, -np.inf)
        idx = sorted(set(range(0, n, max(int(every), 1))) | {n - 1})
        val = {i: (-np.inf if (n > 1 and np.linalg.norm(xy[i] - xy[0]) < start_zone) else lowest(xy[i])) for i in idx}
        for a, b in zip(idx[:-1], idx[1:]):
            out[a: b + 1] = np.maximum(out[a: b + 1], max(val[a], val[b]))
        if n == 1:
            out[0] = val[0]
        return out, "fixture3d"
    fn.lowest = lowest
    return roots, fn
