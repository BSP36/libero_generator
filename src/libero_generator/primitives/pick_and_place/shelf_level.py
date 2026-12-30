"""Level side pinch through a shelf opening (pick_and_place grasp kind 'box_side'; ctrl.shelf_level, off by default).

The hand reaches straight in through the open side, level, the fingers to either side of the object, closes and pulls
the object straight back out. Candidates are added to shelf.prepare's list: a horizontal approach axis along a direction
in which the object can leave the enclosure (`_open_dirs`), the pads on the object's centre line at the first of
`shelf_level_fracs` of its height that keeps the fingers off the floor. The pose, entry, exit, IK and wrist checks are
shelf.py's.
"""
from __future__ import annotations

import numpy as np

from ...common import posed


def _open_dirs(Bw, obs, z, c):
    """Horizontal unit directions (every shelf_level_step deg) along which a ray from the object's centre at height z keeps
    shelf_level_ray_clear from every enclosing body for shelf_level_ray m, as [(deg, unit)]. Enclosing: a box that spans the
    ray's height (rising shelf_level_wall_up over it) and belongs to a body within shelf_level_encl of the object (the shelf
    it stands in, not the things standing on the table in front of the opening)."""
    from ...common.scene import owner
    C, E, Hh, K = obs
    if not len(C):
        return []
    if len(C):
        hz = np.einsum("bj,bj->b", np.abs(E[:, :, 2]), Hh)              # half height of each oriented box
        near = _ceiling_owners(Bw, C, E, Hh, K, hz, c)
        if not near and not getattr(c, "shelf_level_open", False):
            return []
        keep = ((C[:, 2] - hz <= z) & (C[:, 2] + hz >= z + c.shelf_level_wall_up)
                & np.array([owner(k) in near or not near for k in K], bool))   # the enclosure: bodies the object stands in (an
                                                                              # open table, shelf_level_open: every body)
        obs = (C[keep], E[keep], Hh[keep], [k for k, f_ in zip(K, keep) if f_])
    ctr = 0.5 * (Bw.lo[:2] + Bw.hi[:2]); r0 = 0.5 * float(np.linalg.norm(Bw.hi[:2] - Bw.lo[:2]))
    out = []
    for deg in np.arange(0.0, 360.0, float(c.shelf_level_step)):
        u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        s = np.arange(r0, r0 + float(c.shelf_level_ray) + 1e-9, 0.01)
        P = np.c_[ctr + s[:, None] * u, np.full(len(s), z)]
        if posed.clearance(P, obs)[0] >= c.shelf_level_ray_clear:
            out.append((float(deg), np.r_[u, 0.0]))
    return out


def _ceiling_owners(Bw, C, E, Hh, K, hz, c):
    """Bodies with a box over the object (its bottom above the object's top, within shelf_level_encl, over its centre): the
    shelf it stands in. No such body: the object is not in an enclosure (the level pinch is not for it)."""
    from ...common.scene import owner
    ctr = np.r_[0.5 * (Bw.lo[:2] + Bw.hi[:2]), float(Bw.hi[2])]
    out = set()
    for i in range(len(C)):
        lo_z = float(C[i, 2] - hz[i])
        if not (float(Bw.hi[2]) - 0.015 <= lo_z <= float(Bw.hi[2]) + c.shelf_level_encl):
            continue
        d = E[i] @ (np.r_[ctr[:2], C[i, 2]] - C[i])                     # the centre's column in the box frame
        if np.all(np.abs(d) <= Hh[i] + 1e-6):                            # (at the box's mid height: inside iff the column hits it)
            out.add(owner(K[i]))
    return out


def level_candidates(Bw, obs, sup_z, gap_open, c, W_=lambda x: x, V_=lambda x: x):
    """[(cost, 'box_side', pad, finger axis, approach axis, record)] of the level pinch for the target's world box Bw."""
    lo, hi = Bw.lo, Bw.hi; H = float(hi[2] - lo[2]); top = float(hi[2])
    floor = float(lo[2])
    zs = []
    for fr in c.shelf_level_fracs:
        z = min(floor + fr * H, floor + c.shelf_level_zmax)
        z = max(z, floor + c.shelf_level_floor)
        if z <= top - c.shelf_level_top_in + 1e-9 and round(z, 4) not in [round(q, 4) for q in zs]:
            zs.append(z)
    if not zs:
        return []
    d_top = {d for d, _ in _open_dirs(Bw, obs, top - 0.005, c)}          # rays at mid height and just under the top (the KITCHEN_SCENE9
    dirs = [(d, u) for d, u in _open_dirs(Bw, obs, floor + 0.5 * H, c) if d in d_top]   # walls stand on 2 cm feet)
    if not dirs:
        return []
    ang = np.array([d for d, _ in dirs])                                 # the free fan's centre (circular mean)
    mid = float(np.degrees(np.arctan2(np.sin(np.radians(ang)).mean(), np.cos(np.radians(ang)).mean())))
    xy = Bw.corners[:, :2]; ctr = 0.5 * (xy.min(0) + xy.max(0))
    def width(u):
        f_ = np.array([u[1], -u[0]]); q = (xy - ctr) @ f_; return float(q.max() - q.min())
    w_min = min(width(u) for _, u in dirs)                               # the narrowest pinch over the open fan: a pinch much
    out = []                                                             # wider than it is a diagonal one (it turns a box)
    for deg, u in dirs:
        a_h = -u                                                         # the hand comes from outside along -u (into the shelf)
        f = np.array([-a_h[1], a_h[0], 0.0])
        pf = (xy - ctr) @ f[:2]; pa = (xy - ctr) @ a_h[:2]
        wf = float(pf.max() - pf.min())
        if wf > gap_open - c.shelf_level_clear or wf > w_min + c.shelf_level_width_slack:
            continue
        mid_f = 0.5 * float(pf.max() + pf.min()); mid_a = 0.5 * float(pa.max() + pa.min())
        off = abs((deg - mid + 180.0) % 360.0 - 180.0)
        for pitch in c.shelf_level_pitch:
            a = np.cos(np.radians(pitch)) * a_h + np.sin(np.radians(pitch)) * np.array([0.0, 0.0, -1.0])
            depth = float(pa.max() - pa.min())
            alongs = [(mid_a, 0.0)] + ([(float(pa.min()) + c.shelf_level_inset, c.shelf_level_w_near)]   # a deep object (book
                                       if depth > 2 * c.shelf_level_inset + 0.01 else [])          # spine first): near its front
            for k, z in enumerate(zs):
                for s_a, w_a in alongs:
                    pad = np.r_[ctr + mid_f * f[:2] + s_a * a_h[:2], z]
                    cost = (c.shelf_level_w_off * off + c.shelf_level_w_pitch * pitch + c.shelf_level_w_frac * k + w_a + c.shelf_level_cost0
                            + c.shelf_level_w_width * 1000.0 * (wf - w_min))
                    out.append((cost, "box_side", W_(pad), V_(f), V_(a),
                                dict(level=True, roll=90.0 - pitch, open_deg=round(deg), off_deg=round(off), frac_k=k,
                                     z_mm=round(1000 * (z - floor)), width_mm=round(1000 * wf), near=bool(w_a))))
    return out
