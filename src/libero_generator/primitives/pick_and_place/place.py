"""Place plan of pick_and_place: carry the held object from its grasp pose and set it down so that its body origin lands
on the destination point.

Three overlapped components: lift (min-jerk to the cruise height), move (horizontal S-curve to the site goal) and
set-down (min-jerk to the end height). Along the line the gripper parts and the held object clear every box by
tr_margin_z, except near the start (`start_zone`) and over the destination (`goal_zone`). End height: 'touch' (the
object's bottom `press` below the landing surface) or, when a gripper part binds first, the lowest admissible height
('drop'). The start steps of the components are searched for the shortest admissible plan; a lateral route bow
(route_bows) is taken when it is more than `route_gain` steps shorter."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...common.geometry import hpath, rect_hits_corners
from ...common.scene import GripperPart
from ...common.params import PlanParams
from ...common.scene import Scene, owner
from ...common.timing import Law, axis_limits, peak_speed, ramp_steps, vertical_law
from ...common.variation import Variation, scaled


def arc_path(a, b, bulge: float, n: int):
    """(n, 2) points of the bowed line a -> b (common.geometry.hpath) resampled uniformly in arc length,
    and the arc length, so that a time law on the arc length keeps its speed limit on a bowed route."""
    u = np.linspace(0.0, 1.0, 4 * n); P = hpath(a, b, u, bulge)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    f = np.linspace(0.0, s[-1], n)
    return np.c_[np.interp(f, s, P[:, 0]), np.interp(f, s, P[:, 1])], float(s[-1])


def at_progress(xy, frac):
    """Positions on an arc-length grid xy (n, 2) at progress fractions frac in [0, 1]."""
    f = np.clip(np.asarray(frac, float), 0.0, 1.0) * (len(xy) - 1)
    i = np.minimum(np.floor(f).astype(int), len(xy) - 2); r = (f - i)[..., None]
    return xy[i] * (1 - r) + xy[i + 1] * r


TABLE_EXTENT = 0.5                # a box this wide (m) is a table (as common.scene.tables_as_support)


@dataclass
class HeldBox(GripperPart):
    """The held object as a part whose rectangle is offset from the site (a rim-held bowl hangs to one side)."""
    du: float = 0.0               # rectangle centre offset along the finger axis
    dw: float = 0.0               # ... and across it


def hang_corners(cor, slip: float, pts=None):
    """Corners (relative to the grip site) of a rim-held flat object hanging from the pinch (G-06's plate): rotated about the
    horizontal axis through the site, perpendicular to the site -> object centre direction, until the centre is straight below
    the site, then lowered by `slip` (the rim slides through the pads to its lip). pts: further points (n, 3) moved alike, returned too."""
    c = 0.5 * (cor.min(0) + cor.max(0)); v = c[:2] / max(float(np.linalg.norm(c[:2])), 1e-9)
    dl = -0.5 * np.pi - np.arctan2(c[2], float(c[:2] @ v))

    def move(P):
        P = np.atleast_2d(np.asarray(P, float)); rv = P[:, :2] @ v; rz = P[:, 2]
        rv2 = rv * np.cos(dl) - rz * np.sin(dl); rz2 = rv * np.sin(dl) + rz * np.cos(dl)
        out = P.copy(); out[:, :2] = P[:, :2] + np.outer(rv2 - rv, v); out[:, 2] = rz2 - slip
        return out
    return move(cor) if pts is None else (move(cor), move(pts))


def held_box(scene: Scene, held: str, p_site, sag_deg: float = 0.0, hang: float | None = None) -> HeldBox:
    """The held object's box relative to the site; its bottom lowered by reach x sin(sag_deg). hang (a slip, m): the object
    hangs from the pinch (hang_corners) instead (no sag)."""
    B = scene.bodies[held]; fa = scene.finger_axis[:2]; fw = np.array([-fa[1], fa[0]])
    cor = B.corners - np.asarray(p_site, float)
    if hang is not None:
        cor = hang_corners(cor, hang); sag_deg = 0.0
    pu, pw = cor[:, :2] @ fa, cor[:, :2] @ fw
    reach = float(np.max(np.linalg.norm(cor[:, :2], axis=1)))
    return HeldBox("held:" + held, float(cor[:, 2].min()) - reach * np.sin(np.radians(sag_deg)), float(cor[:, 2].max()), reach, False,
                   float(0.5 * np.ptp(pu)), float(0.5 * np.ptp(pw)), du=float(0.5 * (pu.max() + pu.min())), dw=float(0.5 * (pw.max() + pw.min())))


@dataclass
class Place:
    p: np.ndarray                 # (T+1, 3) grip site reference from the grasp pose to the set-down pose
    R: np.ndarray                 # (T+1, 3, 3) orientation reference (constant)
    T: int
    t_h: int                      # move start
    T_h: int
    T_v: int                      # lift duration
    t_d: int                      # set-down start
    T_d: int
    z_cruise: float
    z_end: float
    goal_xy: np.ndarray           # site goal
    obj_goal_xy: np.ndarray       # where the object's body origin should land
    surface_z: float              # landing surface height under the object
    mode: str                     # "touch" | "drop"
    profile: dict
    checks: dict


def _requirements(boxes: Scene, parts, held: str, dest: str, xy, u, p0_xy, goal_xy, z_touch, surface_z, prm, zones, dest_geoms=None,
                  margins=(None, None), supports=frozenset()):
    """(lowest admissible site height, binding key) at each point of xy (n, 2). The destination is the bodies of
    `dest` or, with dest_geoms, only those geoms. margins = (over the start support, over the destination outside
    the goal zone): vertical clearances used there instead of tr_margin_z (None = tr_margin_z)."""
    start_zone, goal_zone, dest_margin = zones
    held_part = parts[-1]; w = np.array([-u[1], u[0]])
    xy = np.asarray(xy, float); n = len(xy)
    req = np.full(n, -np.inf); who = [""] * n
    if n == 0:
        return req, who
    at_start = np.array([np.linalg.norm(pt - p0_xy) < start_zone for pt in xy], bool)
    at_goal = np.array([np.linalg.norm(pt - goal_xy) < goal_zone for pt in xy], bool)
    live = np.nonzero(~at_start)[0]
    au0, au1, aw0, aw1 = abs(u[0]), abs(u[1]), abs(w[0]), abs(w[1])
    offs = [(q.du * u + q.dw * w) if (q is held_part or q.off) else None for q in parts]
    hitlist = {}                                          # i -> [(body index, part index)], bodies first, then parts
    kbs = [kb for kb, k in enumerate(boxes.bodies) if owner(k) != held]
    if len(live) and kbs:
        Bs = list(boxes.bodies.values())
        lo = np.array([Bs[kb].lo[:2] for kb in kbs], float); hi = np.array([Bs[kb].hi[:2] for kb in kbs], float)
        bc = 0.5 * (lo + hi); bh = 0.5 * (hi - lo)                                     # (nb, 2), as rect_hits_box
        mb = np.array([max(0.0, prm.margin_xy + Bs[kb].margin_dxy) for kb in kbs], float)
        M = np.zeros((len(live), len(kbs), len(parts)), bool)
        for qi, q in enumerate(parts):
            eu = q.eu + mb; ew = q.ew + mb                                             # (nb,)
            C = xy[live] + offs[qi] if offs[qi] is not None else xy[live]
            d0 = C[:, 0, None] - bc[None, :, 0]; d1 = C[:, 1, None] - bc[None, :, 1]   # (np, nb)
            m = ~(np.abs(d0) > au0 * eu + aw0 * ew + bh[:, 0])
            m &= ~(np.abs(d1) > au1 * eu + aw1 * ew + bh[:, 1])
            m &= ~(np.abs(d0 * u[0] + d1 * u[1]) > eu + abs(u[0]) * bh[:, 0] + abs(u[1]) * bh[:, 1])
            m &= ~(np.abs(d0 * w[0] + d1 * w[1]) > ew + abs(w[0]) * bh[:, 0] + abs(w[1]) * bh[:, 1])
            M[:, :, qi] = m
        for j, jb, qi in zip(*np.nonzero(M)):            # row-major: point, then body, then part
            hitlist.setdefault(int(live[j]), []).append((kbs[jb], int(qi)))
    items = list(boxes.bodies.items())
    for i in sorted(hitlist):
        pt = xy[i]
        for kb, qi in hitlist[i]:                         # in (body, part) order
            k, B = items[kb]; ok = owner(k); q = parts[qi]; is_held = q is held_part
            is_dest = bool(set(B.geoms) & dest_geoms) if dest_geoms else ok == dest
            low = B.top <= surface_z + 0.002
            is_table = float(np.max(B.hi[:2] - B.lo[:2])) >= TABLE_EXTENT or k in supports
            m_z = margins[0] if (is_table and margins[0] is not None) else (margins[1] if (is_dest and margins[1] is not None) else prm.tr_margin_z)
            c = pt + (offs[qi] if offs[qi] is not None else 0.0)
            mb = max(0.0, prm.margin_xy + B.margin_dxy)
            if getattr(B, "exact", False) and not rect_hits_corners(c, u, q.eu + mb, q.ew + mb, B.corners):
                continue
            if at_goal[i] and (is_dest or low):
                if is_held:
                    z = z_touch
                else:
                    z = B.top + (dest_margin if is_dest else prm.floor_clear) - q.z_lo
            else:
                z = B.top + m_z - q.z_lo
            if z > req[i]:
                req[i], who[i] = z, ok + (":held" if is_held else "")
    return req, who



def _with_req3(boxes: Scene, roots, fn):
    """_requirements without the bodies of `roots`, combined (max) with fn's 3-D requirement for them."""
    from dataclasses import replace
    kept = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if owner(k).split("~")[0] not in roots})

    def reqf(_boxes, parts, held, dest, xy, *a, **k):
        req, who = _requirements(kept, parts, held, dest, xy, *a, **k)
        r3, lab = fn(xy)
        up = r3 > req
        return np.where(up, r3, req), [lab if f else w for f, w in zip(up, who)]
    return reqf


def _fillet(R: float, n: int = 60):
    """Quarter circle of radius R from (0, 0) heading up to (R, R) heading along +s (the fillet of an L corner whose
    vertical leg ends at (0, R) and horizontal leg starts there)."""
    th = np.linspace(0.0, 0.5 * np.pi, n)
    return np.c_[R - R * np.cos(th), R * np.sin(th)]


def corner_timing(L: float, arcs, v_arc: float, v_max: float, a: float, T: int, smooth: int = 5, flat_extra: int = 2, ds: float = 0.0005):
    """Arc-length positions per step along a path of length L: constant acceleration a, speed at most v_max and at
    most v_arc inside the `arcs` intervals; the speed row is box-smoothed over `smooth` steps. The plan lasts at
    least T steps. One constant speed v_arc over the whole path is preferred while it costs at most `flat_extra`
    steps."""
    g = np.linspace(0.0, L, max(int(np.ceil(L / ds)), 2) + 1); h = g[1] - g[0]
    T_raw = max(T - (smooth - 1), 2)

    def plan(cap):
        def run(f):
            v = cap * f; v[0] = 0.0; v[-1] = 0.0
            for i in range(1, len(g)):
                v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a * f * f * h))
            for i in range(len(g) - 2, -1, -1):
                v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a * f * f * h))
            return np.r_[0.0, np.cumsum(2 * h / np.maximum(v[1:] + v[:-1], 1e-9))]
        t = run(1.0)
        if t[-1] < T_raw:                                               # faster than needed: keep the lmove's duration
            lo, hi = 0.05, 1.0
            for _ in range(40):
                f = 0.5 * (lo + hi)
                if run(f)[-1] > T_raw: lo = f
                else: hi = f
            t = run(hi)
        n = max(int(np.ceil(t[-1] - 1e-6)), T_raw)
        return np.interp(np.linspace(0.0, t[-1], n + 1), t, g)

    cap = np.full(len(g), v_max)
    for l0, l1 in arcs:
        cap[(g >= l0 - 1e-9) & (g <= l1 + 1e-9)] = min(v_max, v_arc)
    l = plan(cap)
    flat = plan(np.full(len(g), min(v_max, v_arc)))                     # one constant speed (no hump between the fillets)
    if len(flat) <= len(l) + flat_extra:
        l = flat
    d = np.convolve(np.diff(l), np.ones(smooth) / smooth)               # box-smoothed speed per step, same total length
    return np.r_[0.0, np.cumsum(d)]


def corner_plan(xy, L_arc: float, req, z0: float, z_cruise: float, z_end: float, prm, a: float, radius: float, T: int,
                a_n: float = 0.0012, smooth: int = 5, flat_extra: int = 2):
    """Place path 'corner': the lmove's L (vertical lift, horizontal cruise, vertical set-down) with both corners
    replaced by circular fillets of radius `radius`. The cruise height stays the lmove's; the radius shrinks until
    the fillet stays above the requirement profile `req`. Timed along the 3-D path by corner_timing, never shorter
    than the lmove plan's T.
    Returns ((t_h=0, T, P, margin, peak speed, step where the set-down starts), record) or (None, record)."""
    s = np.linspace(0.0, L_arc, len(xy)); finite = np.isfinite(req)
    for R in np.arange(radius, 0.0025, -0.001):                        # the largest radius that leaves the cruise height as it is
        R = min(R, 0.45 * L_arc)
        f = _fillet(R)
        rise = np.interp(s, f[:, 0], f[:, 1], right=R)                 # fillet height over its own start, vs travel
        need = np.where(finite & (s > 1e-9), req - z0 - rise, -np.inf)
        h_v = max(0.0, float(np.max(need)), z_cruise - z0 - R)        # vertical leg below the fillet
        zc = z0 + h_v + R
        if zc > z_cruise + 1e-4:
            continue
        if zc - z_end < R - 1e-9:
            continue
        dn = np.c_[R * np.sin(np.linspace(0, 0.5 * np.pi, 60)), -(R - R * np.cos(np.linspace(0, 0.5 * np.pi, 60)))]   # (0,0) along +s -> (R,-R) down
        zup = z0 + h_v + rise
        s2 = None
        for c in np.linspace(L_arc - R, 0.5 * L_arc, 80):              # set-down fillet as late as possible
            drop = np.interp(s - c, dn[:, 0], -dn[:, 1], left=0.0, right=R)
            z = np.minimum(zc - drop, zup)
            if (not finite.any()) or float(np.min(z[finite] - req[finite])) >= -1e-6:
                s2 = c; break
        if s2 is None:
            continue
        at = lambda d: np.array([np.interp(d, s, xy[:, 0]), np.interp(d, s, xy[:, 1])])
        pts = [np.r_[xy[0], z0]] + [np.r_[at(px), z0 + h_v + pz] for px, pz in f]
        pts += [np.r_[at(px), zc] for px in np.linspace(R, s2, 40)[1:-1]]
        pts += [np.r_[at(s2 + px), zc + pz] for px, pz in dn] + [np.r_[xy[-1], z_end]]
        P3 = np.array(pts); nz = np.r_[True, np.linalg.norm(np.diff(P3, axis=0), axis=1) > 1e-7]; P3 = P3[nz]
        l3 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P3, axis=0), axis=1))]; L3 = float(l3[-1])
        arcs = ((h_v, h_v + 0.5 * np.pi * R), (L3 - (zc - z_end - R) - 0.5 * np.pi * R, L3 - (zc - z_end - R)))
        q = corner_timing(L3, arcs, np.sqrt(a_n * R), prm.v_max, a, T, smooth, flat_extra)
        Tn = len(q) - 1; hi = float(np.max(np.diff(q)))
        P = np.c_[[np.interp(q, l3, P3[:, i]) for i in range(3)]].T
        z = np.minimum(zc - np.interp(s - s2, dn[:, 0], -dn[:, 1], left=0.0, right=R), zup)
        m = float(np.min(z[finite] - req[finite])) if finite.any() else 1.0
        rec = dict(radius_mm=round(1000 * R, 1), h_v_mm=round(1000 * h_v, 1), cruise_mm=round(1000 * (zc - z0), 1),
                   s2_mm=round(1000 * s2, 1), T=int(Tn), v_mm=round(1000 * hi, 1))
        t_d = int(np.argmax(np.linalg.norm(P[:, :2] - xy[0], axis=1) >= s2 - 1e-6))
        return (0, int(Tn), P, m, float(peak_speed(P, prm)), t_d), rec
    return None, {}


def plan_score(P, ref=None):
    """Geometric mean of the planned path's steps, path length, mean jerk and |SPARC| relative to `ref` (the same four
    numbers of another plan): the smoothness components of metrics/trajectory.py, estimated on the reference path."""
    from ...metrics.trajectory import compute_jerk, compute_sparc
    x = np.asarray(P, dtype=np.float64)
    if len(x) < 4:
        raise ValueError(f"jerk needs at least 4 samples (got {len(x)})")
    path = float(np.sum(np.linalg.norm(np.diff(x, axis=0), axis=1))) if x.ndim == 2 else 0.0
    m = np.array([len(P) - 1, path, compute_jerk(x)[0], abs(compute_sparc(x))], float)
    return m if ref is None else float(np.exp(np.mean(np.log(np.maximum(m, 1e-12) / np.maximum(ref, 1e-12)))))


def profile_plan(xy, L_arc: float, req, z0: float, z_cruise: float, z_end: float, prm, n: float = 3.0, powers=(2.0, 3.0),
                 h_step: float = 0.005, L_step: float = 0.005, keep: int = 4, a_n: float = 0.0012, smooth: int = 5,
                 raises=(0.0, 0.02, 0.04, 0.06), flat_extra: int = 10, apex: float = 0.0, resample: float = 0.0):
    """Place path 'profile' (as common.carry's 'profile' for the drop carry): a straight lift h0, one rise curve to
    the cruise height, the cruise, one fall curve ending vertical over the goal and a straight set-down h1. Each end
    takes the longest curve that stays above the requirement profile `req` (up to `keep` candidates per end); every
    pair is timed along the 3-D path (common.carry.path_timing). The cruise may also go up by `raises`; the
    candidate with the best plan_score is kept. apex (m): blend width where the rise and fall curves meet below the
    cruise; resample (m): path_timing's arc-length resampling; both 0 = off.
    Returns ((t_h, T, P, margin, peak speed, t_d), record) or (None, record)."""
    from ...common.carry import path_timing, rise_curve
    s = np.linspace(0.0, L_arc, len(xy)); D = float(L_arc)
    need = np.where(s > 1e-9, np.where(np.isfinite(req), req, -np.inf), -np.inf)      # s = 0: the lift out of the grasp is free
    if D < 0.02 or z_cruise < z0 or z_cruise < z_end:
        return None, dict(reason="short")
    def side(Htot, fams, mirror, zb):
        out = []
        for fam, m in fams:
            h_lo = float(getattr(prm, "setdown_h1_min", 0.0) or 0.0) if mirror else 0.0   # tall set-down option (0: off)
            hs = np.arange(0.0, max(Htot - 0.005, 0.0) + 1e-9, h_step)
            if h_lo > 0.0:                                              # no such end at this cruise: none (a raised cruise may have one)
                hs = hs[hs >= h_lo - 1e-9]
            for h in (hs if fam == "superellipse" else [0.0]):
                for L in np.arange(D, L_step - 1e-9, -L_step):
                    zz = rise_curve(D - s if mirror else s, zb, h, Htot - h, L, m, fam)
                    if np.all(zz >= need - 1e-6):
                        out.append((fam, m, float(h), float(L))); break
                if out and out[-1][3] >= D - 1e-9:
                    break
        out.sort(key=lambda c: (c[2], -c[3]))
        return out[:keep]
    sd = np.linspace(0.0, D, max(int(np.ceil(D / 0.001)), 2) + 1)
    xs = np.stack([np.interp(sd, s, xy[:, 0]), np.interp(sd, s, xy[:, 1])], 1)
    timed = []
    for rz in raises:
        zc = z_cruise + rz; H0, H1 = zc - z0, zc - z_end
        starts = side(H0, [("superellipse", n)] + [("power", m) for m in powers], False, z0)
        ends = side(H1, [("superellipse", n)], True, z_end)
        for f0, m0, h0, L0 in starts:
            for f1, m1, h1, L1 in ends:
                za, zb_ = rise_curve(sd, z0, h0, H0 - h0, L0, m0, f0), rise_curve(D - sd, z_end, h1, H1 - h1, L1, m1, f1)
                zs = np.minimum(za, zb_)
                if np.any(np.interp(s, sd, zs) < need - 1e-6):
                    continue
                if apex > 0 and float(np.max(zs)) < zc - 1e-4:            # smooth minimum where the curves cross below the cruise
                    hb = np.maximum(apex - np.abs(za - zb_), 0.0) / apex
                    zsm = zs - hb * hb * apex / 4.0
                    if np.all(np.interp(s, sd, zsm) >= need - 1e-6):
                        zs = zsm
                k0 = max(int(np.ceil(h0 / 0.001)), 1) + 1; k1 = max(int(np.ceil(h1 / 0.001)), 1) + 1
                Pd = np.vstack([np.c_[np.tile(xy[0], (k0, 1)), np.linspace(z0, z0 + h0, k0)], np.c_[xs, zs][1:-1],
                                np.c_[np.tile(xy[-1], (k1, 1)), np.linspace(z_end + h1, z_end, k1)]])
                P = path_timing(Pd, prm.v_max, prm.a_max, a_n, smooth, flat_extra, resample=resample)
                timed.append((P, (f0, m0, h0, L0), (f1, m1, h1, L1), float(np.min(np.interp(s, sd, zs) - need)), rz))
    if not timed:
        return None, dict(reason="no pair")
    ref = plan_score(timed[0][0])
    sc = [plan_score(x[0], ref) for x in timed]
    P, a, b, margin, rz = timed[int(np.argmin(sc))]
    moved = np.linalg.norm(P[:, :2] - xy[0], axis=1) > 1e-6
    t_h = int(np.argmax(moved)); T = len(P) - 1
    low = np.where(P[:, 2] < z_cruise + rz - 0.002)[0]; t_d = int(low[low > t_h][0]) if np.any(low > t_h) else T
    vpk = float(np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    return (t_h, T, P, margin, vpk, t_d), dict(start=dict(family=a[0], n=a[1], h0=round(a[2], 3), L=round(a[3], 3)),
                                               end=dict(family=b[0], n=b[1], h1=round(b[2], 3), L=round(b[3], 3)), raise_m=rz,
                                               score=round(float(min(sc)), 4), pairs=len(timed))


def _lmove_search(xy, req, law, T_h: int, z0: float, z_cruise: float, z_end: float, prm, n_u: int):
    """The lmove: lift (vertical_law to z_cruise), horizontal move (law, T_h steps) and set-down to z_end, the move and the set-down
    starting as early as the requirement `req` along xy allows; the shortest plan. Returns ((t_h, T, P, margin, peak speed, t_d)
    or None, T_v, T_d)."""
    sub = prm.substeps
    T_blend = prm.v_blend * ramp_steps(law)                                  # short lift / set-down spans the ramp it overlaps
    law_v = vertical_law(z_cruise - z0, prm, T_blend); T_v = max(law_v.T, 1)
    T_blend_d = max(prm.v_blend, getattr(prm, "setdown_blend", 0.0)) * ramp_steps(law)
    law_d = vertical_law(z_cruise - z_end, prm, T_blend_d); T_d = max(law_d.T, 1)
    found = None
    for t_h in range(0, T_v + 1):
        for t_d in range(t_h, t_h + T_h + 1):
            T = max(t_h + T_h, t_d + T_d)
            if found is not None and T >= found[1]:
                continue
            t = np.arange(0, T * sub + 1) / sub
            uh = law(t - t_h); zt = z0 + (z_cruise - z0) * law_v(t) - (z_cruise - z_end) * law_d(t - t_d)
            idx = np.clip(np.round(uh * (n_u - 1)).astype(int), 0, n_u - 1)
            lo = np.minimum(idx, np.r_[idx[:1], idx[:-1]]); hi = np.maximum(idx, np.r_[idx[1:], idx[-1:]])
            need = np.array([req[a:b + 1].max() for a, b in zip(lo, hi)])
            margin = float(np.min(zt - need))
            if margin < -1e-6:
                continue
            tk = np.arange(T + 1, dtype=float)
            P = np.c_[at_progress(xy, law(tk - t_h)), z0 + (z_cruise - z0) * law_v(tk) - (z_cruise - z_end) * law_d(tk - t_d)]
            vpk = peak_speed(P, prm)
            if vpk <= 1.05 * prm.v_max:
                found = (t_h, T, P, margin, vpk, t_d)
    return found, T_v, T_d


def plan_place(scene: Scene, boxes: Scene, held: str, dest: str, obj_goal_xy, obj_xy0, surface_z: float, p0, R0,
               prm: PlanParams = PlanParams(), var: dict | None = None, press: float = 0.004, start_zone: float = 0.006,
               goal_zone: float = 0.012, dest_margin: float = 0.004, sag_deg: float = 0.0, n_u: int = 401,
               route_bows: tuple = (0.04, 0.08), route_gain: int = 3, route_gain_scaled: bool = False, dest_geoms=None, margins=(None, None), support_tol: float = 0.005,
               path: str = "lmove", corner_radius: float = 0.03, corner_sag: float | None = None,
               corner_lift: float = 0.055, corner_dist: float = 0.15, corner_an: float = 0.0012,
               corner_flat_extra: int = 10, req3=None, hang: float | None = None, lift_raises: tuple = (),
               raise_cost: float = 2.0, raise_after: int = 5, profile_an: float = 0.0012,
               profile_flat_extra: int = 10, lmove_raises: tuple = (), profile_apex: float = 0.0,
               profile_resample: float = 0.0, route_prefer: str | None = None) -> Place:
    """profile_an / profile_flat_extra: the 'profile' path's lateral acceleration limit and flat-cruise allowance.
    profile_apex / profile_resample: profile_plan's apex blend and time-law grid (0 = off).
    lift_raises: extra cruise heights tried for a lift-move-set-down route whose move starts >= raise_after steps
    into the lift; the shortest plan wins with raise_cost steps per cm of raise.
    lmove_raises (m): the kept lmove is also searched with its cruise raised by each of these; a raised one is taken
    when it is shorter and its plan_score is lower. The route is chosen by the un-raised step counts.
    req3: (root bodies, fn) - those bodies leave the column model and fn(xy) -> (site height, label) per route
    point gives their requirement from a 3-D check instead.
    route_prefer (runtime/strategy.py): the task's route family. "straight": a route bow only when no straight
    route is feasible; "bow": the straight line must save more than route_gain steps."""
    var = var or Variation().draw()
    reqf = _requirements
    if req3 is not None:
        reqf = _with_req3(boxes, *req3)
    prm = scaled(prm, var["speed"])
    part = held_box(scene, held, scene.site_pos, sag_deg, hang=hang)
    rigid = held_box(scene, held, scene.site_pos, hang=hang)
    parts = list(scene.gripper) + [part]
    p0 = np.asarray(p0, float); z0 = float(p0[2]); u0 = scene.finger_axis[:2]
    goal_xy = p0[:2] + (np.asarray(obj_goal_xy, float) - np.asarray(obj_xy0, float))
    z_touch = float(surface_z - press - rigid.z_lo)                                # held bottom `press` below the surface
    Bh = scene.bodies[held]; bottom = float(Bh.lo[2])                               # boxes the object rests on at the start
    supports = frozenset(k for k, B in boxes.bodies.items() if owner(k) != held and abs(B.top - bottom) <= support_tol
                         and np.all(B.lo[:2] < Bh.hi[:2]) and np.all(Bh.lo[:2] < B.hi[:2]))
    D_h = float(np.linalg.norm(goal_xy - p0[:2]))
    vh, ah = axis_limits(prm, goal_xy - p0[:2])
    law = Law(D_h, vh, ah, prm.timing); T_h = max(law.T, 1)
    best = None
    b0 = var["bulge_t"]
    cands = [b0, b0 / 2, b0 / 4, 0.0] + [s * b for b in route_bows for s in (1, -1)]
    seen = set(); routes = {}; routes_arc = {}; corner_found = []; raised = {}; lm_raised = {}
    for bulge in cands:
        if round(bulge, 4) in seen:
            continue
        seen.add(round(bulge, 4))
        ug = np.linspace(0.0, 1.0, n_u); xy, L_arc = arc_path(p0[:2], goal_xy, bulge, n_u)
        tg = np.diff(xy, axis=0); tg = tg[np.linalg.norm(tg, axis=1) > 1e-9]
        k_dir = tg[int(np.argmax(np.max(np.abs(tg), 1) / np.linalg.norm(tg, axis=1)))]   # the most axis-aligned tangent binds
        vr, ar = axis_limits(prm, k_dir)
        law = Law(L_arc, vr, ar, prm.timing); T_h = max(law.T, 1)
        req, who = reqf(boxes, parts, held, dest, xy, u0, p0[:2], goal_xy, z_touch, surface_z, prm, (start_zone, goal_zone, dest_margin), dest_geoms, margins, supports)
        z_end = float(max(z_touch, req[-1]))
        mode = "touch" if z_end <= z_touch + 1e-6 else "drop"
        z_cruise = float(max(np.max(req), z0 + prm.min_lift, z_end) + var["lift_extra"])
        lmove = lambda zc: _lmove_search(xy, req, law, T_h, z0, zc, z_end, prm, n_u)
        found, T_v, T_d = lmove(z_cruise)
        if (lift_raises and found is not None and found[0] >= raise_after
                and not ((z_cruise - z0 <= corner_lift + 1e-9) and (D_h <= corner_dist))):
            # (LIBERO-90) a cruise a little higher than required lets the move start earlier in the lift: the lift's end and the
            # move's start overlap instead of the speed dipping between them. The raise
            # whose plan is shortest, each cm of raise counted as raise_cost steps, the required height on ties. Only when the move
            # waits for the lift (starts >= raise_after steps into it): with the move starting at once there is no dip to remove.
            rows = [(found[1], 0.0, found, T_v, T_d)]
            for r in lift_raises:
                f_r, Tv_r, Td_r = lmove(z_cruise + r)
                if f_r is not None:
                    rows.append((f_r[1] + raise_cost * 100.0 * r, r, f_r, Tv_r, Td_r))
            _, r_used, found, T_v, T_d = min(rows, key=lambda x: (x[0], x[1]))
            z_cruise += r_used
            raised[round(bulge, 4)] = dict(raise_mm=round(1000 * r_used), T=[int(x[2][1]) for x in rows])
        lmove_found = found
        small = (z_cruise - z0 <= corner_lift + 1e-9) and (D_h <= corner_dist)
        if path in ("corner", "profile") and found is not None and small:               # small lift to a near place: the L with filleted corners
            req_c = req
            if corner_sag is not None:                                     # corner feasibility with its own tilt allowance; cruise unchanged
                parts_c = list(scene.gripper) + [held_box(scene, held, scene.site_pos, corner_sag, hang=hang)]
                req_c = reqf(boxes, parts_c, held, dest, xy, u0, p0[:2], goal_xy, z_touch, surface_z, prm, (start_zone, goal_zone, dest_margin), dest_geoms, margins, supports)[0]
            fc, arc_rec = corner_plan(xy, L_arc, req_c, z0, z_cruise, z_end, prm, ar, corner_radius, found[1], a_n=corner_an, flat_extra=corner_flat_extra)
            routes_arc[f"{bulge:+.3f}"] = arc_rec
            if fc is not None:
                found = fc; corner_found.append(fc)
        if path == "profile" and found is not None and not (small and corner_found and found is corner_found[-1]):
            fp, prof_rec = profile_plan(xy, L_arc, req, z0, z_cruise, z_end, prm, a_n=profile_an, flat_extra=profile_flat_extra,
                                         **({"apex": profile_apex} if profile_apex else {}),
                                         **({"resample": profile_resample} if profile_resample else {}))    # (the small-lift fillet keeps its route)
            routes_arc[f"profile{bulge:+.3f}"] = prof_rec
            if fp is not None:
                found = fp
        if lmove_raises and found is not None and found is lmove_found:          # the lmove kept: a raised cruise leaves the slack to
            ref = plan_score(found[2]); alt = []                                   # overlap the lift, move and set-down (LIBERO-90 option)
            for rz in lmove_raises:
                f2, T_v2, T_d2 = _lmove_search(xy, req, law, T_h, z0, z_cruise + rz, z_end, prm, n_u)
                if f2 is not None and f2[1] < found[1]:
                    alt.append((plan_score(f2[2], ref), rz, f2, T_v2, T_d2))
            if alt:
                sc, rz, f2, T_v2, T_d2 = min(alt, key=lambda x: (x[0], x[1]))
                if sc < 1.0 - 1e-9:                                                # applied only if this route is chosen (below): the
                    routes_arc[f"raise{bulge:+.3f}"] = dict(raise_mm=round(1000 * rz, 1), T0=int(found[1]), T=int(f2[1]), score=round(float(sc), 4))
                    lm_raised[round(bulge, 4)] = (f2, z_cruise + rz, T_v2, T_d2)    # route is chosen by its un-raised step count
        routes[f"{bulge:+.3f}"] = (int(found[1]) if found is not None else None, round(z_cruise, 3))
        if found is None:
            continue
        # the varied bow (or straight line) is kept unless a route bow saves more than `route_gain` steps
        is_bow = abs(bulge) > abs(b0) + 1e-9
        if route_prefer == "straight":
            score = found[1] + (1e9 if is_bow else 0)
        elif route_prefer == "bow":
            score = found[1] + (0 if is_bow else route_gain)
        elif route_gain_scaled and is_bow:                                 # each larger bow must save route_gain more steps
            score = found[1] + route_gain * (1 + sum(abs(bulge) > b + 1e-9 for b in route_bows))   # than the next smaller one (S-01)
        else:
            score = found[1] + (route_gain if is_bow else 0)
        if best is None or score < best[0]:
            best = (score, (bulge, found, req, who, xy, ug, z_cruise, z_end, mode, T_v, T_d, T_h))
    best = best[1] if best is not None else None
    if best is not None and round(best[0], 4) in lm_raised:                  # the lmove raise of the chosen route only (lm_raised:
        f2, zc2, T_v2, T_d2 = lm_raised[round(best[0], 4)]                    # `raised` records place_lift_raises)
        best = (best[0], f2, best[2], best[3], best[4], best[5], zc2, best[7], best[8], T_v2, T_d2, best[11])
        routes_arc[f"raise{best[0]:+.3f}"]["used"] = True
    fallback = None
    if best is None:                                                           # sharp: lift, move, set down
        fallback = "sharp"; bulge = 0.0; ug = np.linspace(0, 1, n_u); xy = hpath(p0[:2], goal_xy, ug)
        law = Law(D_h, vh, ah, prm.timing); T_h = max(law.T, 1)
        req, who = reqf(boxes, parts, held, dest, xy, u0, p0[:2], goal_xy, z_touch, surface_z, prm, (start_zone, goal_zone, dest_margin), dest_geoms, margins, supports)
        z_end = float(max(z_touch, req[-1])); mode = "touch" if z_end <= z_touch + 1e-6 else "drop"
        z_cruise = float(max(np.max(req), z0 + prm.min_lift, z_end) + var["lift_extra"])
        law_v = Law(z_cruise - z0, prm.v_max, prm.a_max, prm.timing_v); T_v = max(law_v.T, 1)
        law_d = Law(z_cruise - z_end, prm.v_max, prm.a_max, prm.timing_v); T_d = max(law_d.T, 1)
        t_h = T_v; t_d = T_v + T_h; T = t_d + T_d; tk = np.arange(T + 1, dtype=float)
        P = np.c_[hpath(p0[:2], goal_xy, law(tk - t_h)), z0 + (z_cruise - z0) * law_v(tk) - (z_cruise - z_end) * law_d(tk - t_d)]
        best = (0.0, (t_h, T, P, 0.0, peak_speed(P, prm), t_d), req, who, xy, ug, z_cruise, z_end, mode, T_v, T_d, T_h)
    corner_used = any(best[1] is f for f in corner_found)                     # the chosen route is the filleted corner (low_carry_place)
    bulge, (t_h, T, P, margin, vpk, t_d), req, who, xy, ug, z_cruise, z_end, mode, T_v, T_d, T_h = best
    R0 = np.eye(3) if R0 is None else R0
    Rs = np.repeat(R0[None], T + 1, 0)
    checks = dict(min_margin=float(margin), v_peak=float(vpk), bulge=float(bulge), D_h=D_h, held_bottom_dz=rigid.z_lo, held_sag_dz=part.z_lo - rigid.z_lo, held_box=dict(eu=part.eu, ew=part.ew, du=part.du, dw=part.dw),
                  dest=dest, fallback=fallback, arc=(routes_arc or None), binding=max(zip(req, who))[1], routes=(routes if fallback is None else None), end_binding=who[-1], z_touch=z_touch, timing=law.kind,
                  corner_used=corner_used, **({"lift_raise": raised.get(round(bulge, 4))} if raised.get(round(bulge, 4)) else {}))
    return Place(p=P, R=Rs, T=int(T), t_h=int(t_h), T_h=int(T_h), T_v=int(T_v), t_d=int(t_d), T_d=int(T_d), z_cruise=z_cruise, z_end=z_end,
                 goal_xy=goal_xy, obj_goal_xy=np.asarray(obj_goal_xy, float), surface_z=float(surface_z), mode=mode,
                 profile=dict(u=ug, xy=xy, req=req, binding=who), checks=checks)


def setdown_height(scene: Scene, boxes: Scene, held: str, dest: str, obj_goal_xy, obj_xy0, surface_z: float, p0, prm: PlanParams,
                   press: float = 0.004, goal_zone: float = 0.012, dest_margin: float = 0.004, sag_deg: float = 0.0, dest_geoms=None):
    """(lowest admissible site height at the goal, touch height): the set-down is a 'touch' when the first is not above
    the second. Used to choose a free goal inside an occupied region with the planner's own requirement."""
    part = held_box(scene, held, scene.site_pos, sag_deg); rigid = held_box(scene, held, scene.site_pos)
    parts = list(scene.gripper) + [part]
    p0 = np.asarray(p0, float); goal = p0[:2] + (np.asarray(obj_goal_xy, float) - np.asarray(obj_xy0, float))
    z_touch = float(surface_z - press - rigid.z_lo)
    req, _ = _requirements(boxes, parts, held, dest, goal[None], scene.finger_axis[:2], p0[:2], goal, z_touch, surface_z, prm,
                           (0.0, goal_zone, dest_margin), dest_geoms)
    return float(req[0]), z_touch


def place_summary(pl: Place) -> dict:
    return dict(T=pl.T, t_h=pl.t_h, T_h=pl.T_h, T_v=pl.T_v, t_d=pl.t_d, T_d=pl.T_d, z_cruise=pl.z_cruise, z_end=pl.z_end, goal_xy=pl.goal_xy.tolist(),
                obj_goal_xy=pl.obj_goal_xy.tolist(), surface_z=pl.surface_z, mode=pl.mode, checks=pl.checks)
