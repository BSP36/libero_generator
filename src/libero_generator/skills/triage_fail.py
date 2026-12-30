"""Set-down goal fixes for custom BDDL tasks: goals next to tall bodies and in occupied table regions.

hang_touch_goal: landing spot of a rim-hung flat object on a table region where the planner can set it down. The region
grid's candidates are checked with the place planner's own requirement (place._requirements) in preference order; the
first that admits a touch wins (at most max_checks calls). None when none does. Read-only."""
from __future__ import annotations

import numpy as np


def hang_touch_goal(ctx, snap, boxes, centre, size, obj0, p_end, hang, surface, press, prm, c, n: int = 13, max_checks: int = 60, dest_key=None):
    from ..primitives.pick_and_place.place import _requirements, held_box
    from .place_on import _rect_box_dist
    hb = held_box(snap, ctx.tkey, snap.site_pos, hang=hang)
    parts = list(snap.gripper) + [hb]
    z_touch = float(surface - press - hb.z_lo)
    u = snap.finger_axis[:2] / max(float(np.linalg.norm(snap.finger_axis[:2])), 1e-12); w = np.array([-u[1], u[0]])
    others = [B for k, B in snap.bodies.items() if k not in (ctx.tkey, dest_key) and float(np.max(B.hi[:2] - B.lo[:2])) < 0.5]
    a_, b_ = centre - size + c.rim_hang_inset, centre + size - c.rim_hang_inset
    cand = []
    for x in np.linspace(a_[0], b_[0], n):
        for y in np.linspace(a_[1], b_[1], n):
            q = np.array([x, y]); g = p_end[:2] + (q - obj0)
            m = g + hb.du * u + hb.dw * w
            C = np.array([m + su * hb.eu * u + sw * hb.ew * w for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            clr = min((_rect_box_dist(C, B.lo[:2], B.hi[:2]) for B in others), default=1.0)
            cand.append((q, g, clr, float(np.linalg.norm(q - centre))))
    # order: the spots with rim_hang_clear of room nearest the centre first, then the rest by room; the first touch spot wins
    room = max(float(getattr(c, "hang_touch_room", 0.0)), c.rim_hang_clear)   # the box model overstates the measured clearance
    order = sorted([r for r in cand if r[2] >= room], key=lambda r: r[3]) + \
        sorted([r for r in cand if c.rim_hang_clear <= r[2] < room], key=lambda r: -r[2]) + \
        sorted([r for r in cand if r[2] < c.rim_hang_clear], key=lambda r: -r[2])
    info = dict(grid=n * n, checked=0)
    for q, g, clr, _ in order[:max_checks]:
        info["checked"] += 1
        req, _ = _requirements(boxes, parts, ctx.tkey, dest_key or "", g[None], snap.finger_axis[:2], p_end[:2], g, z_touch, surface, prm,
                               (0.0, c.goal_zone, c.dest_margin), None)
        if float(req[0]) <= z_touch + 1e-6:
            info.update(clear_mm=round(1000 * clr, 1), goal=np.round(q, 4).tolist())
            return q, info
    return None, info


def table_top_under(snap, held, xy):
    """Top of the highest large (>= 0.5 m) body under xy other than the held one (the table), or None (region_table_top's rule)."""
    tops = [float(B.top) for k, B in snap.bodies.items() if k != held and float(np.max(B.hi[:2] - B.lo[:2])) >= 0.5
            and np.all(B.lo[:2] <= xy) and np.all(xy <= B.hi[:2])]
    return max(tops) if tops else None


def off_occupants(cands, snap, held, occ, obj0, obj_now, margin):
    """Candidate origin spots of a table region whose held footprint (the held body's box at the planned grasp, moved to the
    spot) keeps `margin` from every occupant's box (the flat stove standing in the region): LIBERO's On(obj, table region) needs
    contact with the table, and the box-model set-down admits a spot ON the occupant (e.g. a ramekin set down at the
    region centre on the stove: On stays false). Order kept; the original list when none passes."""
    B = snap.bodies[held]; off = 0.5 * (B.lo[:2] + B.hi[:2]) - np.asarray(obj_now, float)[:2]; r = 0.5 * (B.hi[:2] - B.lo[:2])
    out = []
    for q in cands:
        lo, hi = q + off - r, q + off + r
        if all(float(np.max(np.r_[O.lo[:2] - hi, lo - O.hi[:2]])) >= margin for O in occ):
            out.append(q)
    if not out:
        return cands
    class _L(list):
        off = True                                   # the filter found spots (place_on keeps them for the drop fallback)
    return _L(out)
