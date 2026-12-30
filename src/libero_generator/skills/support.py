"""Stability-aware set-down goal for On(object, object destination) (a mug on a plate, a bowl on a plate).

LIBERO's On test compares body origins within 3 cm; the goal here is chosen for the held object's footprint instead:

  footprint   lowest collision-mesh vertices of the held body: centre + radius
  support     the destination's flat area, from downward ray casts along radial lines from its origin
  goal        footprint centre on the support centre, or a seeded offset inside the support (support_spread), with the
              origin within LIBERO's 3 cm minus support_on_margin

Nothing here writes to the model or the data."""
from __future__ import annotations

import zlib

import numpy as np

ON_TOL = 0.03                                                  # ObjectState.check_ontop: origins within 3 cm (xy)


def _quat_mat(q):
    import mujoco
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def _coll_geoms(m, b):
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]


def footprint(m, d, b, tol: float = 0.002, h: float = 0.002):
    """(footprint centre xy in the body frame, footprint radius) of body b: upward ray casts along the body's z axis on a
    body-frame grid; the points whose hit lies within tol of the lowest one (the cup's bottom disc, not the handle above it)."""
    geoms = _coll_geoms(m, b); R = np.asarray(d.xmat[b], float).reshape(3, 3); o = np.asarray(d.xpos[b], float)
    G = np.array([R.T @ (np.asarray(d.geom_xpos[g]) - o) for g in geoms]); rb = np.array([m.geom_rbound[g] for g in geoms])
    lo = (G - rb[:, None]).min(0); hi = (G + rb[:, None]).max(0)
    v = R[:, 2].copy(); pts = []
    for x in np.arange(lo[0], hi[0], h):
        for y in np.arange(lo[1], hi[1], h):
            p = o + R @ np.array([x, y, lo[2] - 0.02]); t = _ray(m, d, geoms, p, v)
            if np.isfinite(t):
                pts.append((x, y, lo[2] - 0.02 + t))
    P = np.array(pts); F = P[P[:, 2] <= P[:, 2].min() + tol][:, :2]
    c = 0.5 * (F.min(0) + F.max(0))
    return c, float(np.max(np.linalg.norm(F - c, axis=1)))


def _ray(m, d, geoms, p, v):
    import mujoco
    best = np.inf
    for g in geoms:
        x = (mujoco.mj_rayMesh(m, d, g, p, v) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
             else mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], p, v, m.geom_type[g]))
        if x >= 0:
            best = min(best, x)
    return best


def support_area(m, d, b, rim_tol: float = 0.001, n_dir: int = 24, r_max: float = 0.08, dr: float = 0.001):
    """(centre xy, angles, support radius per angle) of destination body b: downward rays from its origin outward; the
    support ends where the surface rises more than rim_tol above its height at the origin (a groove below it is support)."""
    geoms = _coll_geoms(m, b); o = np.array(d.xpos[b], float); top = o[2] + 0.3; v = np.array([0.0, 0.0, -1.0])
    zc = top - _ray(m, d, geoms, np.array([o[0], o[1], top]), v)
    ang = np.linspace(-np.pi, np.pi, n_dir, endpoint=False); R = np.full(n_dir, r_max)
    for i, a in enumerate(ang):
        u = np.array([np.cos(a), np.sin(a)]); last = 0.0               # a miss (a seam between hull pieces) is skipped;
        for r in np.arange(dr, r_max, dr):                              # 5 mm of misses end the support at the last hit
            q = o[:2] + r * u; t = _ray(m, d, geoms, np.array([q[0], q[1], top]), v)
            if not np.isfinite(t):
                if r - last > 0.005:
                    R[i] = last; break
                continue
            last = r
            if top - t > zc + rim_tol:
                R[i] = r; break
    return o[:2].copy(), ang, R


def hull_xy(m, d, b):
    """Horizontal points of body b's collision geometry relative to its origin, world-oriented (mesh vertices / box corners)."""
    import mujoco
    Rb = np.asarray(d.xmat[b], float).reshape(3, 3); P = []
    for g in _coll_geoms(m, b):
        R = _quat_mat(m.geom_quat[g]); t = m.geom_pos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mi = m.geom_dataid[g]; V = m.mesh_vert[m.mesh_vertadr[mi]: m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * m.geom_size[g]
        else:
            V = np.zeros((1, 3))
        P.append((np.asarray(V, float) @ R.T + t) @ Rb.T)
    return np.vstack(P)[:, :2]


def outline(m, d, b, n_dir: int = 24, r_max: float = 0.12, dr: float = 0.001):
    """(angles, outline radius per angle) of destination body b seen from above (last downward-ray hit from its origin)."""
    geoms = _coll_geoms(m, b); o = np.array(d.xpos[b], float); top = o[2] + 0.3; v = np.array([0.0, 0.0, -1.0])
    ang = np.linspace(-np.pi, np.pi, n_dir, endpoint=False); R = np.zeros(n_dir)
    for i, a in enumerate(ang):
        u = np.array([np.cos(a), np.sin(a)])
        for r in np.arange(dr, r_max, dr):
            q = o[:2] + r * u
            if np.isfinite(_ray(m, d, geoms, np.array([q[0], q[1], top]), v)):
                R[i] = r
    return ang, R


def margin_at(f, cs, ang, R, rf) -> float:
    """Footprint-to-rim margin of a footprint of radius rf centred at f (support radius taken in f's direction)."""
    e = np.asarray(f, float) - cs; n = float(np.linalg.norm(e))
    Rd = float(np.interp(np.arctan2(e[1], e[0]), ang, R, period=2 * np.pi)) if n > 1e-9 else float(R.min())
    return Rd - n - rf


def support_goal(m, d, hb, db, var_seed, c):
    """(origin goal xy, info) for held body hb on destination body db, or (None, info) when nothing admissible."""
    if getattr(c, "support_geomless_skip", False) and not (_coll_geoms(m, hb) and _coll_geoms(m, db)):   # geomless bodies:
        return None, dict(reason="no collision geom on the body itself (child bodies)")   # instead of a ValueError
    off_b, rf = footprint(m, d, hb)
    if float(np.linalg.norm(off_b)) < getattr(c, "support_min_off", 0.0):   # footprint under the origin (bowls, boxes): plain goal
        return None, dict(reason="footprint centred", foot_off_body_mm=np.round(1000 * off_b, 1).tolist())
    Rh = np.asarray(d.xmat[hb], float).reshape(3, 3)
    off_w = (Rh @ np.r_[off_b, 0.0])[:2]                           # the carry keeps the hand's orientation (plan_place R0)
    cs, ang, R = support_area(m, d, db, rim_tol=c.support_rim_tol)
    o_d = np.array(d.xpos[db][:2], float); lim = ON_TOL - c.support_on_margin
    ok_origin = lambda f: float(np.linalg.norm(f - off_w - o_d)) <= lim
    mg = lambda f: margin_at(f, cs, ang, R, rf)
    f = cs.copy(); spread = None
    if var_seed is not None and c.support_spread > 0:               # seeded spread: a spot whose footprint keeps support_margin
        key = f"{int(hb)}:{int(round(1e4 * o_d[0]))}:{int(round(1e4 * o_d[1]))}"      # per object and scene (the destination's
        rng = np.random.default_rng([int(var_seed), zlib.crc32(key.encode())])         # pose at 0.1 mm), fixed for a seed
        th = float(rng.uniform(-np.pi, np.pi)); u = float(rng.uniform())
        e = np.array([np.cos(th), np.sin(th)])
        Rd = float(np.interp(th, ang, R, period=2 * np.pi))
        rho = min(c.support_spread, max(0.0, Rd - rf - c.support_margin)) * np.sqrt(u)
        f = cs + rho * e; spread = dict(theta_deg=round(np.degrees(th), 1), rho_mm=round(1000 * rho, 1))
    chosen = "spread" if spread else "centre"
    score = lambda q: mg(q) - c.support_margin                      # >= 0: the footprint keeps support_margin inside the flat area
    om = None
    if getattr(c, "support_outline", False):                        # ... and the whole object (a mug's handle) stays within the
        H = hull_xy(m, d, hb); a_o, R_o = outline(m, d, db)          # destination's outline but support_overhang: balanced with it
        def om(q):
            P = q - off_w + H - o_d; r = np.linalg.norm(P, axis=1)
            return float(np.min(np.interp(np.arctan2(P[:, 1], P[:, 0]), a_o, R_o, period=2 * np.pi) - r))
        score = lambda q: min(mg(q) - c.support_margin, om(q) + c.support_overhang)
    if not (ok_origin(f) and score(f) >= -1e-9):                    # stability / On check: the admissible spot with the best score
        g = np.arange(-0.03, 0.0301, 0.001); best = None
        for x in g:
            for y in g:
                q = cs + np.array([x, y])
                if ok_origin(q):
                    s = score(q)
                    if best is None or s > best[0] + 1e-9:
                        best = (s, q)
        if best is None:
            return None, dict(reason="no spot keeps the origin within the On tolerance")
        f = best[1]; chosen = "best_margin"
    goal = f - off_w
    info = dict(chosen=chosen, foot_off_body_mm=np.round(1000 * off_b, 1).tolist(), foot_r_mm=round(1000 * rf, 1),
                support_r_min_mm=round(1000 * float(R.min()), 1), foot_centre_off_mm=round(1000 * float(np.linalg.norm(f - cs)), 1),
                margin_mm=round(1000 * mg(f), 1), origin_off_mm=round(1000 * float(np.linalg.norm(goal - o_d)), 1),
                **({"spread": spread} if spread else {}), **({"outline_margin_mm": round(1000 * om(f), 1)} if om else {}))
    return goal, info
