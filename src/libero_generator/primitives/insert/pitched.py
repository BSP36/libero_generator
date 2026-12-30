"""Pitched insert: an object without a handle (a standing book) into an open shelf compartment through its front opening,
the hand staying outside.

The object is grasped from above across its thickness. The hand turns about the vertical so that the finger axis lies
along the opening direction, then pitches toward the opening by the smallest angle of `pitch_angles` that admits a release
pose, so that the object's bottom leads into the compartment. Path: lift, turn / pitch / move to a pre-insert pose and
straight in, blended as far as the clearances allow; then release and retreat."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.paths import blend, linear
from ...common.rotation import log_rot, rodrigues, wrap
from ...common.variation import scaled
from .enclosure import find_enclosure
from .tilted import hand_mesh_points


def _box_points(cor: np.ndarray, spacing: float = 0.006) -> np.ndarray:
    """Points on the surface of a geom box (its 8 corners) about `spacing` apart: thin fixture boards (2-14 mm) must not slip
    between the samples (a 3 x 3 x 3 grid of an 11 cm book straddles the shelf's 14 mm side wall)."""
    c, E, H = posed.obb(cor)
    n = [max(2, int(np.ceil(2 * h / spacing)) + 1) for h in H]
    g = [np.linspace(-1.0, 1.0, k) for k in n]
    pts = []
    for ax in range(3):
        o1, o2 = [a for a in range(3) if a != ax]
        A, B = np.meshgrid(g[o1], g[o2], indexing="ij")
        for sgn in (-1.0, 1.0):
            loc = np.zeros((A.size, 3)); loc[:, ax] = sgn; loc[:, o1] = A.ravel(); loc[:, o2] = B.ravel()
            pts.append(c + (loc * H) @ E)
    return np.vstack(pts)


def pitch_orientation(R: np.ndarray, finger_axis: np.ndarray, out: np.ndarray, phi: float) -> tuple[np.ndarray, float]:
    """(orientation, yaw turn): R turned about the vertical so the finger axis lies along +-out (the smaller turn), then
    pitched by phi (rad) so that the approach axis (site z, down at the grasp) turns toward -out (into the opening)."""
    f = np.asarray(finger_axis, float)
    psi = float(wrap(np.arctan2(out[1], out[0]) - np.arctan2(f[1], f[0])))
    psi = (psi + np.pi / 2) % np.pi - np.pi / 2
    Ry = rodrigues([0.0, 0.0, psi]) @ R
    inn = -np.r_[out[:2], 0.0]
    k = np.cross(Ry[:, 2], inn); n = float(np.linalg.norm(k))
    k = k / n if n > 1e-9 else np.cross(np.array([0.0, 0.0, -1.0]), inn)
    return rodrigues(k * phi) @ Ry, psi


def _subset(obs_, keep):
    C, E, H, K = obs_
    idx = [i for i, k in enumerate(K) if keep(k)]
    return C[idx] if idx else np.zeros((0, 3)), E[idx] if idx else np.zeros((0, 3, 3)), H[idx] if idx else np.zeros((0, 3)), [K[i] for i in idx]


class _Model:
    """Posed clearances of the held object and the closed gripper (hand mesh + fingers) against the enclosure's fixture and,
    separately, against every other body (a larger margin: the large turn / pitch lags its reference)."""

    def __init__(self, parts, held_loc, R0, obs_, support, fixture):
        self.parts, self.held_loc, self.R0, self.support = parts, held_loc, R0, support
        self.fix = _subset(obs_, lambda k: S.owner(k) == fixture)
        self.obj = _subset(obs_, lambda k: S.owner(k) != fixture)
        self.allp = np.vstack([q for _, q in parts])

    def held(self, q, Rq):
        return q + self.held_loc @ Rq.T

    def hand(self, q, Rq):
        return q + self.allp @ (Rq @ self.R0.T).T

    def check(self, P, Rs, lifted_from: int = 0, every: int = 1) -> dict:
        """Clearances along a path (m): hand / held object to the fixture and to the other bodies (with their bindings), the
        lowest held / hand point over the table; the held object's table check and every check against the other bodies start
        at `lifted_from` (at the grasp the object stands on the table and the hand may be close to a neighbour)."""
        out = {}
        for name, obs_ in (("fix", self.fix), ("obj", self.obj)):
            j0 = 0 if name == "fix" else min(lifted_from, len(P) - 1)
            hc = posed.path_clearance(P[j0:], Rs[j0:], self.R0, self.parts, obs_, every) if len(obs_[0]) else (np.inf, None)
            out[f"hand_{name}"] = (hc[0], (hc[1][0] + j0,) + tuple(hc[1][1:])) if hc[1] is not None else hc
            oc, ow = np.inf, None
            if len(obs_[0]):
                for j in range(j0, len(P), every):
                    dist, i = posed.clearance(self.held(P[j], Rs[j]), obs_)
                    if dist < oc:
                        oc, ow = dist, (j, obs_[3][i])
            out[f"held_{name}"] = (oc, ow)
        low_o = min((float(self.held(P[j], Rs[j])[:, 2].min()) - self.support for j in range(lifted_from, len(P), every)), default=np.inf)
        low_h = min(float(self.hand(P[j], Rs[j])[:, 2].min()) - self.support for j in range(0, len(P), every))
        out["held_table"] = (low_o, None); out["hand_table"] = (low_h, None)
        return out

    def passes(self, P, Rs, c, lifted_from: int = 0, every: int = 1):
        """ok(check(...), c) without the full scan: the same poses (check's index sets), from the path's end backward (the
        shelf is there), stopping at the first violation. Only for the search; a path that passes is checked in full for
        its record."""
        n = len(P); j0 = min(lifted_from, n - 1)
        fix_idx = set(range(0, n, every)); obj_idx = set(range(j0, n, every)); held_tab = set(range(lifted_from, n, every))
        for j in sorted(fix_idx | obj_idx | held_tab, reverse=True):
            Wh = self.hand(P[j], Rs[j]); Wo = self.held(P[j], Rs[j])
            if j in fix_idx:
                if float(Wh[:, 2].min()) - self.support < c.hand_margin:
                    return False, (j, "hand_table")
                if len(self.fix[0]):
                    if posed.clearance(Wh, self.fix)[0] < c.hand_margin:
                        return False, (j, "hand_fix")
                    if posed.clearance(Wo, self.fix)[0] < c.pitch_held_margin:
                        return False, (j, "held_fix")
            if j in held_tab and float(Wo[:, 2].min()) - self.support < c.carry_margin:
                return False, (j, "held_table", round(1000 * (float(Wo[:, 2].min()) - self.support), 1), np.round(P[j], 3).tolist(), n)
            if j in obj_idx and len(self.obj[0]):
                if posed.clearance(Wo, self.obj)[0] < c.pitch_obj_margin:
                    return False, (j, "held_obj")
                if posed.clearance(Wh, self.obj)[0] < c.pitch_obj_margin:
                    return False, (j, "hand_obj")
        return True, None

    @staticmethod
    def ok(chk: dict, c) -> bool:
        need = dict(hand_fix=c.hand_margin, hand_obj=c.pitch_obj_margin, held_fix=c.pitch_held_margin, held_obj=c.pitch_obj_margin,
                    held_table=c.carry_margin, hand_table=c.hand_margin)
        return all(chk[k][0] >= v for k, v in need.items())

    @staticmethod
    def record(chk: dict) -> dict:
        return {k: (round(1000 * v[0], 1), v[1]) if v[1] is not None else round(1000 * v[0], 1) for k, v in chk.items()}


def lateral_candidates(E, origin0, c) -> list:
    """Lateral positions (region frame) of the release: the start's own (clamped into the region) first, then the others of a
    grid over the region by their distance from it (an object standing in front of the opening blocks some of them)."""
    ax = E.axis; lat = 1 - ax if ax < 2 else 0
    lo_l, hi_l = E.region_lo[lat] + c.pitch_lat_margin, E.region_hi[lat] - c.pitch_lat_margin
    lo_l, hi_l = min(lo_l, hi_l), max(lo_l, hi_l)
    v0 = float(np.clip(E.to_local(origin0)[lat], lo_l, hi_l))
    grid = np.linspace(lo_l, hi_l, c.pitch_lat_n)
    return [v0] + sorted((float(v) for v in grid if abs(v - v0) > 0.01), key=lambda v: abs(v - v0))


def release_pose(E, Rt, model: _Model, o_loc, lat_v: float, c):
    """(site position, record) of the release for the pitched orientation Rt at lateral position lat_v, or
    (None, record): per depth, the lowest height whose clearances hold (pitch_floor_gap to the compartment's floor
    and ceiling, carry_margin for the held object, hand_margin for the hand)."""
    ax = E.axis; lat = 1 - ax if ax < 2 else 0
    edge = E.region_hi[ax] if E.sign > 0 else E.region_lo[ax]                    # the region's open side (local)
    floor = float(E.pos[2] + E.lo[2]); ceil = float(E.pos[2] + E.hi[2])
    out = np.r_[E.out[:2], 0.0]
    edge_w = E.to_world(np.where(np.arange(3) == E.axis, E.hi if E.sign > 0 else E.lo, 0.0))
    plane = float(edge_w @ out)
    held_rel = model.held_loc @ Rt.T; hand_rel = model.allp @ (Rt @ model.R0.T).T; o_rel = Rt @ o_loc
    tried = []
    for depth in np.arange(c.pitch_depth, c.pitch_min_depth - 1e-9, -0.005):
        ol = np.zeros(3); ol[ax] = edge - E.sign * depth; ol[lat] = lat_v
        ow = E.to_world(ol)
        qxy = ow[:2] - o_rel[:2]
        inside = (np.r_[qxy, 0.0] + held_rel) @ out < plane                     # past the opening plane
        z_lo = max(model.support + c.carry_margin + 0.0005 - float(held_rel[:, 2].min()),    # (+0.5 mm: at the bound exactly, the path's
                   model.support + c.hand_margin - float(hand_rel[:, 2].min()))             # blended poses read 7.99999 mm)
        z_hi = np.inf
        if inside.any():
            z_lo = max(z_lo, floor + c.pitch_floor_gap - float(held_rel[inside, 2].min()))
            z_hi = ceil - c.pitch_floor_gap - float(held_rel[inside, 2].max())
        z_lo = max(z_lo, float(E.pos[2] + E.region_lo[2]) + 0.003 - o_rel[2])     # the origin inside the region's height
        z_hi = min(z_hi, float(E.pos[2] + E.region_hi[2]) - 0.003 - o_rel[2])
        if z_lo > z_hi:
            tried.append((round(depth, 3), "window", round(1000 * (z_hi - z_lo), 1))); continue
        for z in np.arange(z_lo, min(z_hi, z_lo + c.pitch_z_search) + 1e-9, 0.005):
            q = np.r_[qxy, z]
            o_w = q + o_rel; o_loc_r = E.to_local(o_w)
            if not (np.all(o_loc_r >= E.region_lo + 0.003) and np.all(o_loc_r <= E.region_hi - 0.003)):
                tried.append((round(depth, 3), round(float(z), 3), "region")); break
            chk = model.check(q[None], Rt[None])
            tried.append((round(depth, 3), round(float(z), 3), _Model.record(chk)))
            if _Model.ok(chk, c):
                Wq = q + held_rel
                return q, dict(depth=round(float(depth), 3), dz=round(float(z - z_lo), 3), lateral=round(lat_v, 3), z=float(q[2]), origin=o_w.tolist(),
                               held_lo=np.round(Wq.min(0), 3).tolist(), held_hi=np.round(Wq.max(0), 3).tolist(), clear=_Model.record(chk))
    return None, dict(lateral=round(lat_v, 3), tried=tried[-3:])


def _arm_along(sim, P, Rs, key, c, every: int = 6):
    """Smallest wrist-link clearance (links 5-7, common.arm contacts) at every `every`-th pose of a path and at its end."""
    from ...common.arm import arm_clearance
    best = (np.inf, None)
    for j in list(range(0, len(P), every)) + [len(P) - 1]:
        a, w = arm_clearance(sim, P[j], Rs[j], skip={key}, links=("robot0_link5", "robot0_link6", "robot0_link7"), contacts=True)
        if a < best[0]:
            best = (a, (j, w))
    return best


def plan_pitched_carry(ctx, k, p, R):
    """Sets ctx.carry (lift, turn / pitch / move, straight in), ctx.k_lowered (its end: the release), ctx.carry_from, ctx.enc,
    ctx.tilt_models (the gripper model tilted_retreat poses) and ctx.info."""
    c = ctx.ctrl; sim = ctx.env.sim; m, d = S._raw(sim)
    p, R = (np.asarray(x, float).copy() for x in ctx.hand_ref)       # from the held reference pose (tilted.plan_tilted_carry)
    snap = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    E = ctx.enc = find_enclosure(ctx.env, snap, ctx.dest)
    Bh = snap.bodies[ctx.tkey]
    origin = d.xpos[ctx._tb].copy()
    boxes = S.tables_as_support(S.split_large(snap, keep={ctx.tkey}, max_extent=0.0))
    obs_ = posed.obstacles(boxes, skip={ctx.tkey})
    hand = S.refine_fingers(S.refine_hand(snap, sim), sim)
    mesh = hand_mesh_points(sim)
    fingers = [(n, q) for n, q in posed.part_points(hand, closed=True, spacing=0.008) if "finger" in n or "pad" in n]
    parts = [("gripper0_hand_collision:mesh", mesh)] + fingers
    ctx.tilt_models = dict(hand=hand, mesh=mesh, R0=R.copy())
    held = np.vstack([_box_points(Bh.corners[8 * i: 8 * i + 8]) for i in range(len(Bh.geoms))])
    model = _Model(parts, (held - p) @ R, R, obs_, float(boxes.support_z), E.fixture)
    o_loc = R.T @ (origin - p)
    fa, _ = S.pad_state(m, d)
    out = np.r_[E.out[:2], 0.0]
    prm = scaled(ctx.prm, ctx.var["speed"])
    tried = []
    import time
    clock = dict(release=0.0, path=0.0, arm=0.0); t0 = time.perf_counter(); fails = dict(release=0, arm_end=0, path=0, arm=0); path_why = {}
    lats = lateral_candidates(E, origin, c)
    for phi_deg in c.pitch_angles:
        Rt, psi = pitch_orientation(R, fa, out, np.radians(phi_deg))
        for lat_v in lats:
            t = time.perf_counter(); q, rec = release_pose(E, Rt, model, o_loc, lat_v, c); clock["release"] += time.perf_counter() - t
            if q is None:
                tried.append(dict(phi=phi_deg, **rec)); fails["release"] += 1; continue
            t = time.perf_counter(); arm_q, _ = _arm_along(sim, q[None], Rt[None], ctx.tkey, c); clock["arm"] += time.perf_counter() - t
            if arm_q < c.pitch_arm_margin:                               # the path check below ends at this pose: pruned (same result)
                tried.append(dict(phi=phi_deg, **rec, arm_end_mm=round(1000 * arm_q, 1))); fails["arm_end"] += 1; continue
            t = time.perf_counter(); path, pinfo = _path(p, R, q, Rt, model, E, prm, c); clock["path"] += time.perf_counter() - t
            if path is None:
                tried.append(dict(phi=phi_deg, **rec, path=pinfo)); fails["path"] += 1
                for t_ in pinfo.get("all", []):
                    fl = t_.get("fail", ("", "ok"))
                    key = f"{fl[1]}@rise{t_['rise']}f{t_['overlap']}" + (f"{fl[2:]}" if len(fl) > 2 and t_['overlap'] == 0.0 else "")
                    path_why[key] = path_why.get(key, 0) + 1
                continue
            t = time.perf_counter(); arm, aw = _arm_along(sim, path.p, path.R, ctx.tkey, c); clock["arm"] += time.perf_counter() - t
            rec.update(arm_mm=round(1000 * arm, 1), arm_binding=aw)
            if arm < c.pitch_arm_margin:
                tried.append(dict(phi=phi_deg, **rec)); fails["arm"] += 1; continue
            ctx.carry = path; ctx.k_lowered = k + path.T; ctx.carry_from = k
            ctx.pitched = True
            ctx.info.update(pitched=dict(phi_deg=float(phi_deg), yaw_deg=round(float(np.degrees(psi)), 1), release=rec, path=pinfo,
                                         n_tried=len(tried), fails=fails, tried=tried[-2:], plan_s={k: round(v, 1) for k, v in dict(clock, total=time.perf_counter() - t0).items()}),
                            enclosure=dict(lo=E.lo.tolist(), hi=E.hi.tolist(), out=E.out.tolist(), fixture=E.fixture))
            return
    raise NotImplementedError(f"insert (pitched): no release pose inside {ctx.dest} for {ctx.target} (planning s {clock}, fails {fails}, "
                              f"path failures {path_why}, "
                              f"tried {tried[:4]} ... {tried[-2:]})")


def _path(p, R, q, Rt, model: _Model, E, prm, c):
    """Lift, turn / pitch / move to the pre-insert pose (over a via point `rise` above it when something stands in the way:
    the first of pitch_rises that clears), straight in; blended with the largest overlaps that keep the margins.
    (path, record) or (None, record)."""
    out = np.r_[E.out[:2], 0.0]
    edge_w = E.to_world(np.where(np.arange(3) == E.axis, E.hi if E.sign > 0 else E.lo, 0.0))
    plane = float(edge_w @ out)                                          # the opening plane along the outward direction
    W = model.held(q, Rt)
    past = plane - float((W @ out).min())                                # how far the held object reaches inside at the release
    pre = q + out * (past + c.carry_margin)
    tried = []
    for rise in c.pitch_rises:
        via = pre + np.r_[0.0, 0.0, rise]
        up = p + np.r_[0.0, 0.0, max(c.pitch_lift, via[2] - p[2])]
        tk = c.pitch_timing
        segs = [linear(p, R, up, R, prm.v_max, prm.a_max, tk), linear(up, R, via, Rt, prm.v_max, prm.a_max, tk, w=c.pitch_w)]
        if rise > 0:
            segs.append(linear(via, Rt, pre, Rt, prm.v_max, prm.a_max, tk))
        segs.append(linear(pre, Rt, q, Rt, c.pitch_v_in, prm.a_max, tk))
        for f in c.pitch_blend:
            ov = [int(round(f * min(a.T, b.T))) for a, b in zip(segs[:-1], segs[1:])]
            P, starts = blend(segs, ov)
            lifted = next((j for j in range(len(P.p)) if P.p[j][2] - p[2] >= c.pitch_lift_clear), P.T)
            moved = next((j for j in range(len(P.p)) if np.linalg.norm(P.p[j][:2] - p[:2]) > 0.002
                          or np.linalg.norm(log_rot(P.R[j] @ R.T)) > np.radians(2.0)), P.T)   # no drag / turn on the table
            ok_, why = (False, "drag") if moved < lifted else model.passes(P.p, P.R, c, lifted_from=lifted, every=2)
            if not ok_:
                tried.append(dict(rise=rise, overlap=f, T=P.T, lifted=lifted, moved=moved, fail=why)); continue
            chk = model.check(P.p, P.R, lifted_from=lifted, every=2)
            rec = dict(rise=rise, overlap=f, T=P.T, lifted=lifted, moved=moved, clear=_Model.record(chk))
            tried.append(rec)
            if _Model.ok(chk, c) and moved >= lifted:
                return P, dict(rec, pre=pre.tolist(), past_mm=round(1000 * past, 1), n_tried=len(tried))
    return None, dict(tried=tried[-2:], all=[dict(rise=t["rise"], overlap=t["overlap"], fail=t.get("fail", (None, "clear"))) for t in tried])

