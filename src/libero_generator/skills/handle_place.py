"""Handle place: set an object held by its handle (mw_take_handle side grasp, after its slide-out) down on a table region,
turning it on the way (pick_and_place CtrlParams `mw_handle_place`, off by default).

Plan (plan_handle_place): landing spots on a grid inside the region x turns of the hand about the vertical. A candidate
must keep mw_hp_margin (hand mesh and held object) at the set-down pose, along the vertical way in and along the way out,
and pass the inverse kinematics and wrist-link checks. Skill HandlePlace: transfer -> way in -> release -> way out."""
from __future__ import annotations

import time

import numpy as np

from .base import Skill


def _rz(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _direct(c, p_a, R_a, p_b, R_b, loc, H, R0, obs, sup):
    """([p_b], z) or None: one straight move from (p_a, R_a) to (p_b, R_b), the hand turning along it (slerp), checked as
    shelf._transfer checks its legs (hand mesh + held object keep shelf_exit_margin from every other body and the support, ~1 cm)."""
    from ..common import posed
    from ..common.paths import slerp
    from ..primitives.pick_and_place.shelf import _thin
    Hc = _thin(H, 400); Lc = _thin(loc, 200)
    p_a = np.asarray(p_a, float); p_b = np.asarray(p_b, float)

    def leg_ok(q0, q1, Ra, Rb):
        L = float(np.linalg.norm(q1 - q0))
        for f in np.linspace(0.0, 1.0, max(3, int(L / 0.01) + 1)):
            q = q0 + f * (q1 - q0); R = slerp(Ra, Rb, np.array([f]))[0]
            Hp = q + Hc @ (R @ R0.T).T; Op = q + Lc @ R.T
            if (posed.clearance(Op, obs)[0] < c.shelf_exit_margin or float(Op[:, 2].min()) - sup < c.shelf_exit_margin
                    or posed.clearance(Hp, obs)[0] < c.shelf_exit_margin):
                return False
        return True
    for h in c.mw_hp_direct_lifts:                                       # straight, or first straight up h then straight on
        if h <= 0.0:
            if leg_ok(p_a, p_b, R_a, R_b):
                return [p_b], float(max(p_a[2], p_b[2]))
            continue
        up = p_a + np.r_[0.0, 0.0, h]
        if leg_ok(p_a, up, R_a, R_a) and leg_ok(up, p_b, R_a, R_b):
            return [up, p_b], float(max(up[2], p_b[2]))
    return None


def plan_handle_place(ctx, dest: str, p_now):
    """(plan dict, info) or (None, info)."""
    import mujoco
    from ..common import posed
    from ..common import scene as S
    from ..common.arm import arm_clearance, solve
    from ..primitives.pick_and_place.shelf import _thin, _transfer, hand_mesh_points
    from .place_on import resolve_destination
    from .scenes import inner_env
    t0 = time.perf_counter()
    c = ctx.ctrl; sim = ctx.env.sim; m, d = S._raw(sim)
    snap = S.snapshot(sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
    key = ctx.tkey
    dkey, goal_xy, surface, kind = resolve_destination(ctx.env, snap, dest)
    if kind != "region" or dkey is not None:
        return None, dict(reason=f"not a table region ({kind}, {dkey})")
    e = inner_env(ctx.env, "object_sites_dict")
    size = np.asarray(e.object_sites_dict[dest].size, float)[:2]
    boxes = S.tables_as_support(S.split_large(snap, keep={key}, max_extent=0.0))
    sup = float(boxes.support_z); surf = max(float(surface), sup)
    obs = posed.obstacles(boxes, skip={key})
    hand = S.refine_fingers(S.refine_hand(snap, sim), sim)
    H = hand_mesh_points(sim, hand); Hc = _thin(H, 500)
    p_ref, R_ref = ctx.hand_ref
    p_s = np.asarray(p_ref, float); R_s = np.asarray(R_ref, float)       # the pose the slide-out ends at (the plan's start)
    from ..common.rotation import quat_xyzw_to_mat
    sp = np.asarray(snap.site_pos, float); R_now = quat_xyzw_to_mat(snap.site_quat)
    B = boxes.bodies[key]
    held = np.vstack([B.corners, 0.5 * (B.corners[:-1] + B.corners[1:])])
    loc = (held - sp) @ R_now                                            # held object in the hand frame (rows)
    o_now = d.xpos[ctx._tb].copy(); o_loc = (o_now - sp) @ R_now        # object origin in the hand frame

    def pose_pts(q, R):
        M = R @ R_now.T
        return q + Hc @ M.T, q + loc @ R.T

    def ok(q, R, held_too=True, floor=True):
        Hp, Op = pose_pts(q, R)
        ch = posed.clearance(Hp, obs)[0]
        if ch < c.mw_hp_margin or float(Hp[:, 2].min()) - sup < c.mw_hp_margin:
            return None
        if held_too:
            co = posed.clearance(Op, obs)[0]
            if co < c.mw_hp_margin or (floor and float(Op[:, 2].min()) - surf < c.mw_hp_floor - 1e-4):
                return None
            return min(ch, co)
        return ch
    lo = goal_xy - size + c.mw_hp_inset; hi = goal_xy + size - c.mw_hp_inset
    n = max(1, int(c.mw_hp_grid))
    xs = np.linspace(lo[0], hi[0], n) if n > 1 else [goal_xy[0]]; ys = np.linspace(lo[1], hi[1], n) if n > 1 else [goal_xy[1]]
    rows = []; rej = {}
    for psi in c.mw_hp_turns:
        Rz = _rz(psi); Rg = Rz @ R_s
        a = Rg[:, 2]; ah = np.r_[a[:2], 0.0]; na = float(np.linalg.norm(ah))
        back = -ah / na if na > 1e-6 else np.zeros(3)
        for x in xs:
            for y in ys:
                o_g = np.array([x, y, 0.0])
                # site so that the object origin is at (x, y) and its bottom mw_hp_floor over the surface
                qg = o_g - Rg @ o_loc
                Op = qg + loc @ Rg.T
                qg[2] += surf + c.mw_hp_floor - float(Op[:, 2].min())
                room = ok(qg, Rg, floor=False)
                if room is None:
                    rej["goal"] = rej.get("goal", 0) + 1; continue
                good = True
                for s_ in np.linspace(0.0, c.mw_hp_in, 4)[1:]:
                    if ok(qg + np.r_[0.0, 0.0, s_], Rg) is None:
                        good = False; break
                if not good:
                    rej["way_in"] = rej.get("way_in", 0) + 1; continue
                outs = [qg + back * s_ for s_ in np.linspace(0.0, c.mw_hp_back, 5)[1:]]
                outs += [outs[-1] + np.r_[0.0, 0.0, s_] for s_ in np.linspace(0.0, c.mw_hp_up, 3)[1:]]
                if any(ok(q_, Rg, held_too=False) is None for q_ in outs):
                    rej["way_out"] = rej.get("way_out", 0) + 1; continue
                off = float(np.linalg.norm(np.array([x, y]) - goal_xy))
                cost = c.mw_hp_w_turn * abs(psi) + c.mw_hp_w_off * off - c.mw_hp_w_room * min(room, c.mw_hp_room_cap)
                rows.append((cost, psi, qg, Rg, back, room, (float(x), float(y))))
    rows.sort(key=lambda r: r[0])
    by = {}
    for r in rows:                                                       # round-robin over the turns (cheapest of each first): the
        by.setdefault(r[1], []).append(r)                                # arm's reach, not the cost, decides which turns are possible
    order = []
    while any(by.values()) and len(order) < int(c.mw_hp_ik_tries):
        for psi in sorted(by, key=lambda t: by[t][0][0] if by[t] else np.inf):
            if by[psi] and len(order) < int(c.mw_hp_ik_tries):
                order.append(by[psi].pop(0))
    info = dict(cands=len(rows), rejected=rej)
    Hp0, Op0 = pose_pts(p_s, R_s)                                       # (record) room at the start of the carry
    (ch0, jh0), (co0, jo0) = posed.clearance(Hp0, obs), posed.clearance(Op0, obs)
    info["start_room"] = dict(hand_mm=round(1000 * ch0, 1), hand_at=obs[3][jh0] if jh0 >= 0 else None,
                              obj_mm=round(1000 * co0, 1), obj_at=obs[3][jo0] if jo0 >= 0 else None,
                              obj_floor_mm=round(1000 * (float(Op0[:, 2].min()) - sup), 1),
                              ref_vs_now_mm=np.round(1000 * (p_s - sp), 1).tolist(), surf=round(surf, 4), sup=round(sup, 4))
    found = []; far = {}
    order = order + [r for r in rows if not any(r is o for o in order)]     # (the rest, once the hopeless turns are dropped)
    tries = 0
    for cost, psi, qg, Rg, back, room, xy in order:
        if far.get(psi, 0) >= 2:                                         # a turn whose poses miss by > 5 cm twice is out of reach
            continue
        tries += 1
        if tries > int(c.mw_hp_ik_tries):
            break
        top = qg + np.r_[0.0, 0.0, c.mw_hp_in]
        d2 = mujoco.MjData(m); d2.qpos[:] = d.qpos
        ik = max(solve(m, d2, q_, Rg, iters=c.mw_hp_ik_iters) for q_ in (top, qg))   # (the way in's top first: its joints seed qg)
        if ik > c.shelf_ik_tol:
            rej["ik"] = rej.get("ik", 0) + 1; info.setdefault("ik_seen", []).append([psi, round(1000 * ik)])
            if ik > 0.05:
                far[psi] = far.get(psi, 0) + 1
            continue
        arm = min(arm_clearance(sim, q_, Rg, skip={key}, contacts=True)[0] for q_ in (top, qg))
        if arm < c.shelf_arm_margin:
            rej["arm"] = rej.get("arm", 0) + 1; continue
        tr = (_direct(c, p_s, R_s, top, Rg, loc, H, R_now, obs, sup)
              if c.mw_hp_direct and abs(psi) <= float(getattr(c, "mw_hp_direct_max_turn", 60.0)) else None)
        if tr is None:
            tr = _transfer(c, p_s, R_s, top, Rg, loc, H, R_now, obs, sup)
        if tr is None:
            rej["transfer"] = rej.get("transfer", 0) + 1; continue
        n_arm = int(getattr(c, "mw_hp_arm_samples", 6))                 # the forearm along the carry (link6 can sweep a neighbour
        if n_arm > 0:                                                     # off the table on a low straight carry)
            from ..common.paths import slerp
            Wp = [np.asarray(p_s, float)] + [np.asarray(w, float) for w in tr[0]]
            Ls = np.cumsum([0.0] + [float(np.linalg.norm(Wp[i + 1] - Wp[i])) for i in range(len(Wp) - 1)])
            arm_p = np.inf
            for f in np.linspace(0.0, 1.0, n_arm + 2)[1:-1]:
                s_ = f * Ls[-1]; i_ = min(int(np.searchsorted(Ls, s_, side="right")) - 1, len(Wp) - 2)
                q_ = Wp[i_] + (Wp[i_ + 1] - Wp[i_]) * ((s_ - Ls[i_]) / max(Ls[i_ + 1] - Ls[i_], 1e-9))
                R_ = slerp(R_s, Rg, np.array([f]))[0]
                arm_p = min(arm_p, arm_clearance(sim, q_, R_, skip={key}, contacts=True)[0])
            if arm_p < float(getattr(c, "mw_hp_arm_margin", 0.004)):
                rej["arm_path"] = rej.get("arm_path", 0) + 1; continue
        out_end = qg + back * c.mw_hp_back
        plan = dict(q=qg, R=Rg, top=top, transfer=tr[0], way_out=[out_end, out_end + np.r_[0.0, 0.0, c.mw_hp_up]])
        T_in = _paths(ctx, plan, p_s, R_s)[0].T
        rec = dict(turn_deg=psi, spot=[round(xy[0], 3), round(xy[1], 3)], room_mm=round(1000 * room, 1), ik_mm=round(1000 * ik, 2),
                   arm_mm=round(1000 * arm, 1), cost=round(float(cost), 2), cruise_z=round(float(tr[1]), 3), T_in=int(T_in))
        found.append((T_in + c.mw_hp_w_cost_steps * cost, plan, rec))
        if len(found) >= int(c.mw_hp_keep):                              # the quickest of the first few feasible ones
            break
    if found:
        _, plan, rec = min(found, key=lambda r: r[0])
        info.update(rec, feasible=[[r[2]["turn_deg"], r[2]["T_in"]] for r in found], t_plan_s=round(time.perf_counter() - t0, 2))
        return plan, info
    info.update(reason="no handle place pose", t_plan_s=round(time.perf_counter() - t0, 2))
    return None, info


def _paths(ctx, pl, p_s, R_s):
    """(carry path: transfer -> way in, retreat path: way out) of a handle place plan, from the hand pose (p_s, R_s)."""
    from ..common.paths import blend, linear
    c = ctx.ctrl; a = ctx.prm.a_max * float(c.mw_hp_a_scale)
    W = [np.asarray(p_s, float)] + [np.asarray(w, float) for w in pl["transfer"]]   # (up, over, down | straight) to the way in's top
    segs = []
    for i in range(len(W) - 1):
        Ra = R_s if i <= 1 else pl["R"]
        Rb = R_s if (i == 0 and len(W) > 2) else pl["R"]               # (a direct move: one leg, turning along it)
        v_ = float(c.mw_hp_v) if c.mw_hp_v > 0.0 else ctx.prm.v_max
        segs.append(linear(W[i], Ra, W[i + 1], Rb, v_, a, w=ctx.prm.w_max))
    segs.append(linear(pl["top"], pl["R"], pl["q"], pl["R"], c.mw_hp_v_in, a))
    J, _ = blend(segs, [int(round(0.5 * min(x.T, y.T))) for x, y in zip(segs[:-1], segs[1:])])
    out = [pl["q"]] + list(pl["way_out"])
    rs = [linear(out[i], pl["R"], out[i + 1], pl["R"], c.mw_hp_v_in if i == 0 else ctx.prm.v_max, a) for i in range(len(out) - 1)]
    Rt, _ = blend(rs, [int(round(0.5 * min(x.T, y.T))) for x, y in zip(rs[:-1], rs[1:])])
    return J, Rt


class HandlePlace(Skill):
    name = "handle_place"
    META = dict(
        does="carry an object held by its handle to a table region turning the hand about the vertical to a reachable, clear "
             "landing pose, lower it straight down, release, back the hand off the handle and rise",
        starts="object held by a handle side grasp after its slide-out", ends="hand backed off and raised, object on the table",
        applies="On(handle-held mug, table region) after mw_take_handle (the mug taken out of the microwave)",
        variation="speed scale", used_by=("pick_and_place",),
    )

    def __init__(self, ctx, plan):
        super().__init__(ctx)
        self.plan = plan; self.phase = "carry"

    def start(self, k, p, R, gap):
        ctx = self.ctx; c = ctx.ctrl
        p_s, R_s = ctx.hand_ref
        J, Rt = _paths(ctx, self.plan, p_s, R_s)
        self.path, self.T_in, self.retreat = J, J.T, Rt
        self.k_release = None; ctx.carry_from = k
        ctx.handle_place_info = dict(getattr(ctx, "handle_place_info", None) or {}, v_cruise=round(float(c.mw_hp_v if c.mw_hp_v > 0.0 else ctx.prm.v_max), 4),
                                     T_in=int(J.T), T_out=int(Rt.T))
        ctx.hand_ref = (Rt.p[-1], Rt.R[-1])

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx; j = k - self.k0
        if self.phase == "carry" and j >= self.T_in:
            self.phase = "release"; ctx.released_at = k; self.k_release = k
        if self.phase == "release" and k >= self.k_release + int(ctx.ctrl.release_wait):
            self.phase = "retreat"; self.k_ret = k
        return self.phase == "retreat" and k >= self.k_ret + self.retreat.T

    def reference(self, k):
        if self.phase == "retreat" and k >= getattr(self, "k_ret", 10 ** 9):
            Q = self.retreat; j = min(k - self.k_ret, Q.T)
        else:
            Q = self.path; j = min(k - self.k0, Q.T)
        j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]
