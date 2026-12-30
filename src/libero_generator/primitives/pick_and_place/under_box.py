"""Box grasp under an overhang (pick_and_place): as under.py, for a box-like object (no rim).

The box grasp the profile planner chose is checked in 3-D against every other body's oriented boxes (`under_margin`).
Approach: the ordinary plan to a pre-pose `slide` away from the grasp with the fingertips `under_box_clear` above the
object's top, a level slide over the object and a short descent. After the grasp, slide_out takes the object back out."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import Grasp, Plan, plan_grasp
from ...common.paths import Path, linear
from ...common.profile import required_z
from ...common.rotation import rodrigues


def plan_under_box(boxes: S.Scene, hand: S.Scene, key: str, prm, c, var, R0, g: Grasp, low: bool = False, sim=None):
    """(Plan, info) or (None, info). boxes: planning scene (split, tables as support); hand: refined gripper scene at
    the snapshot; g: the (infeasible) box grasp of the height-profile planner. low: when the short descent onto the
    object is blocked, try the low entry (_low_entry); sim is needed for its reach check."""
    B = boxes.bodies.get(key)
    if B is None:
        return None, dict(reason="target not a single body")
    top = float(B.hi[2]); xy = np.asarray(g.xy, float)[:2]; z = float(g.z); d = float(g.yaw_delta)
    Rz = rodrigues([0.0, 0.0, d]); Rg = Rz @ R0
    obs_ = posed.obstacles(boxes, skip={key})
    pts = np.vstack([q for _, q in posed.part_points(hand, closed=False, spacing=0.006)]) @ Rz.T
    grasp = np.r_[xy, z]
    clr, jb = posed.clearance(grasp + pts, obs_)
    if clr < c.under_margin:
        return None, dict(reason="grasp pose", grasp_clear_mm=round(1000 * clr, 1), binding=obs_[3][jb] if jb >= 0 else None)
    h = max(0.0, top + c.under_box_clear - (z + float(pts[:, 2].min())))       # fingertips this far above the object's top
    above = grasp + np.r_[0.0, 0.0, h]
    u = np.asarray(g.finger_axis, float)[:2]

    def reach(pre):
        """The pre-pose is reachable from above (height profile, as under.py's 'profile')."""
        probe = Grasp(target=key, xy=pre[:2], z=float(pre[2]), z_pre=float(pre[2]), finger_axis=np.r_[u, 0.0], width=0.0,
                      height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d)
        return required_z(boxes, probe, pre[:2], u, replace(prm, palm_clear=c.rim_palm_clear))[0] <= pre[2] + 1e-6

    def path_clear(P):
        return min(posed.clearance(q + pts, obs_)[0] for q in P)
    down = linear(above, Rg, grasp, Rg, c.under_v, prm.a_max)
    c_down = path_clear(down.p) if h > 1e-4 else clr
    if c_down < c.under_margin:
        info = dict(reason="descent", descent_clear_mm=round(1000 * c_down, 1), rise_mm=round(1000 * h, 1))
        if not low:
            return None, info
        return _low_entry(boxes, hand, key, prm, c, var, R0, g, Rg, grasp, pts, obs_, h, reach, path_clear, info, sim)
    rows = []; best = (-1.0, None)
    for deg in range(0, 360, 15):
        v = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])         # from the pre-pose toward the grasp
        for slide in c.under_box_slides:
            pre = np.r_[xy - slide * v, above[2]]
            s = linear(pre, Rg, above, Rg, c.under_v, prm.a_max)
            pc = path_clear(s.p[::2])
            if pc > best[0]:
                best = (pc, (deg, slide))
            if pc < c.under_margin or not reach(pre):
                continue
            cost = 1000 * slide * 0.5 + 1000 * float(np.linalg.norm(pre[:2] - boxes.site_pos[:2])) * 0.05
            rows.append((cost, deg, slide, v, pre, pc))
            break                                                            # the shortest slide of this direction
    if not rows:
        return None, dict(reason="no admissible slide", best_slide_mm=round(1000 * best[0], 1), best_slide=best[1],
                          rise_mm=round(1000 * h, 1), grasp_clear_mm=round(1000 * clr, 1))
    rows.sort(key=lambda r: r[0])
    cost, deg, slide, v, pre, pc = rows[0]
    g_pre = Grasp(target=key, xy=pre[:2], z=float(pre[2]), z_pre=float(pre[2]), finger_axis=np.r_[u, 0.0], width=0.0,
                  height=float(B.hi[2] - B.lo[2]), top=top, yaw_delta=d)
    p1 = plan_grasp(boxes, key, replace(prm, palm_clear=c.rim_palm_clear), var, grasp=g_pre)
    Ra = p1.R[-1]
    s = linear(p1.p[-1], Ra, above, Ra, c.under_v, prm.a_max); dn = linear(above, Ra, grasp, Ra, c.under_v, prm.a_max)
    P = np.vstack([p1.p, s.p[1:], dn.p[1:]]); R = np.concatenate([p1.R, s.R[1:], dn.R[1:]])
    starts = [0, p1.T, p1.T + s.T]; bl = None
    if c.under_blend:                                                    # join approach, slide and descent (under.py's blend)
        from .under import _blend
        P, R, starts, bl = _blend(Path(p1.p, p1.R, {}), s, dn, P, R, hand, R0, obs_, c)
    gb = Grasp(target=key, xy=xy, z=z, z_pre=float(pre[2]), finger_axis=np.r_[u, 0.0], width=g.width, contact_width=g.contact_width,
               height=g.height, top=top, yaw_delta=d,
               bounds=dict(g.bounds, kind="box_under", feasible=True, grasp_clear_mm=round(1000 * clr, 1), slide_clear_mm=round(1000 * pc, 1),
                           slide=slide, slide_dir=v.tolist(), pre=pre.tolist(), rise_mm=round(1000 * h, 1)))
    plan = Plan(p=P, R=R, T_h=p1.T_h, T=len(P) - 1, stages=p1.stages, grasp=gb, profile=p1.profile,
                checks=dict(p1.checks, under=True, T_down=dn.T, T_slide=s.T, starts=starts))
    return plan, dict(kind="box_under", slide_deg=deg, slide=slide, rise_mm=round(1000 * h, 1), grasp_clear_mm=round(1000 * clr, 1),
                      slide_clear_mm=round(1000 * pc, 1), descent_clear_mm=round(1000 * c_down, 1), candidates=len(rows), blend=bl)


def _low_entry(boxes, hand, key, prm, c, var, R0, g: Grasp, Rg, grasp, pts, obs_, h, reach, path_clear, info, sim=None):
    """Low entry (CtrlParams.under_box_low): the hand goes down beside the grasp, at a pre-pose P = grasp + b u + a w
    at the grasp height (u the finger axis, w across it), and slides level into the grasp. |b| stays within the
    open fingers' free play around the object less under_box_low_play. Candidates in order of |a| + |b|; the first
    whose vertical descent, level slide and pre-pose reachability keep under_margin, and whose pre-pose the arm
    reaches (error <= under_box_low_reach), is taken. The approach, descent and slide are joined as under.py's."""
    from .under import _blend
    u = np.r_[np.asarray(g.finger_axis, float)[:2], 0.0]; u /= np.linalg.norm(u); w = np.array([-u[1], u[0], 0.0])
    play = 0.5 * (float(g.bounds.get("gap_open", 0.0)) - float(g.width)) - c.under_box_low_play
    bs = [0.0] + [sg * b for b in np.arange(c.under_box_low_db, play + 1e-9, c.under_box_low_db) for sg in (1, -1)]
    cands = sorted(((abs(a) + abs(b), a, b) for a in (0.0,) + tuple(sg * x for x in c.under_box_low_slides for sg in (1, -1))
                    for b in bs if abs(a) + abs(b) > 1e-9), key=lambda r: r[0])
    best, tried, n_arm = (-1.0, None), 0, 0
    if sim is not None:
        import mujoco
        from ...common.arm import solve
        m_, d0_ = S._raw(sim)

    def arm_reaches(q):
        if sim is None:
            return True
        d_ = mujoco.MjData(m_); d_.qpos[:] = d0_.qpos; d_.qvel[:] = 0.0
        return solve(m_, d_, q, Rg) <= c.under_box_low_reach
    for _, a, b in cands:
        P = grasp + b * u + a * w; Q = P + np.r_[0.0, 0.0, h]
        if not reach(Q):
            continue
        if not arm_reaches(P):
            n_arm += 1; continue
        tried += 1
        dn = linear(Q, Rg, P, Rg, c.under_v, prm.a_max); sl = linear(P, Rg, grasp, Rg, c.under_v, prm.a_max)
        pc = min(path_clear(dn.p[::2]), path_clear(sl.p[::2]))
        if pc > best[0]:
            best = (pc, (round(1000 * a), round(1000 * b)))
        if pc < c.under_margin:
            continue
        g_pre = Grasp(target=key, xy=Q[:2], z=float(Q[2]), z_pre=float(Q[2]), finger_axis=u, width=0.0,
                      height=g.height, top=g.top, yaw_delta=g.yaw_delta)
        p1 = plan_grasp(boxes, key, replace(prm, palm_clear=c.rim_palm_clear), var, grasp=g_pre)
        Ra = p1.R[-1]
        dn = linear(p1.p[-1], Ra, P, Ra, c.under_v, prm.a_max); sl = linear(P, Ra, grasp, Ra, c.under_v, prm.a_max)
        PP = np.vstack([p1.p, dn.p[1:], sl.p[1:]]); RR = np.concatenate([p1.R, dn.R[1:], sl.R[1:]])
        starts = [0, p1.T, p1.T + dn.T]; bl = None
        if c.under_blend:
            PP, RR, starts, bl = _blend(Path(p1.p, p1.R, {}), dn, sl, PP, RR, hand, R0, obs_, c)
        v = (grasp - P)[:2]; slide = float(np.linalg.norm(v)); v = v / max(slide, 1e-9)
        clr = path_clear([grasp])
        gb = Grasp(target=key, xy=np.asarray(g.xy, float)[:2], z=float(g.z), z_pre=float(Q[2]), finger_axis=u, width=g.width,
                   contact_width=g.contact_width, height=g.height, top=g.top, yaw_delta=g.yaw_delta,
                   bounds=dict(g.bounds, kind="box_under", low=True, feasible=True, grasp_clear_mm=round(1000 * clr, 1),
                               slide_clear_mm=round(1000 * pc, 1), slide=slide, slide_dir=v.tolist(), pre=P.tolist(), rise_mm=round(1000 * h, 1)))
        plan = Plan(p=PP, R=RR, T_h=p1.T_h, T=len(PP) - 1, stages=p1.stages, grasp=gb, profile=p1.profile,
                    checks=dict(p1.checks, under=True, low=True, T_down=dn.T, T_slide=sl.T, starts=starts))
        return plan, dict(kind="box_under", low=dict(a_mm=round(1000 * a), b_mm=round(1000 * b), play_mm=round(1000 * play, 1), tried=tried, arm_out=n_arm),
                          slide=slide, rise_mm=round(1000 * h, 1), grasp_clear_mm=round(1000 * clr, 1), slide_clear_mm=round(1000 * pc, 1),
                          first=info, blend=bl)
    return None, dict(info, low=dict(reason="no admissible low entry", play_mm=round(1000 * play, 1), tried=tried, arm_out=n_arm,
                                     best_mm=round(1000 * best[0], 1), best=best[1]))


def plan_box_cspace(boxes: S.Scene, hand: S.Scene, key: str, prm, c, var, R0, g: Grasp, sim=None):
    """(Plan, info) or (None, info). Grid search for a path into the grasp (CtrlParams.under_box_level).

    A grid around the grasp: a across the finger axis (under_box_cs_da), s along it (under_box_cs_ds), z up from
    the grasp height (under_box_cs_dz). A cell is free when the posed gripper keeps under_margin from every other
    body, the open fingers keep under_box_cs_target from the object and the fingertips stay above the support.
    Breadth-first from the grasp to the first cell from which the ordinary approach can come down and whose pose
    the arm reaches. The cell path is cut to its turns and run as straight min-jerk pieces after the approach."""
    import mujoco
    from collections import deque
    from ...common.arm import solve
    B = boxes.bodies.get(key)
    if B is None:
        return None, dict(reason="target not a single body")
    xy = np.asarray(g.xy, float)[:2]; z0 = float(g.z); d = float(g.yaw_delta)
    Rz = rodrigues([0.0, 0.0, d]); Rg = Rz @ R0
    u = np.r_[np.asarray(g.finger_axis, float)[:2], 0.0]; u /= np.linalg.norm(u); w = np.array([-u[1], u[0], 0.0])
    obs_ = posed.obstacles(boxes, skip={key}); obs_t = posed.obstacles(replace(boxes, bodies={key: B}))
    parts = posed.part_points(hand, closed=False, spacing=0.006)
    pts = np.vstack([q for _, q in parts]) @ Rz.T
    fa0 = np.r_[hand.finger_axis[:2], 0.0]; fa0 /= np.linalg.norm(fa0)
    gap = float(g.bounds.get("gap_open", 0.0))
    fin = np.vstack([q for n, q in parts if next(p for p in hand.gripper if p.name == n).finger])
    fin = fin[np.abs(fin @ fa0) >= 0.5 * gap - 0.001] @ Rz.T             # each finger on its own side of the gap
    floor = boxes.support_z + c.under_box_cs_floor
    play = 0.5 * (gap - float(g.width)) - c.under_box_low_play
    A = np.round(np.arange(-c.under_box_cs_a_max, c.under_box_cs_a_max + 1e-9, c.under_box_cs_da), 6)
    Ss = np.round(np.arange(-play, c.under_box_cs_s_max + 1e-9, c.under_box_cs_ds), 6)
    Z = np.round(np.arange(0.0, c.under_box_cs_z_max + 1e-9, c.under_box_cs_dz), 6)
    grasp = np.r_[xy, z0]
    pos = lambda i, j, k: grasp + A[i] * w + Ss[j] * u + np.r_[0.0, 0.0, Z[k]]
    memo = {}

    def free_at(q):
        P = q + pts
        if float((q + fin)[:, 2].min()) < floor:
            return False
        if posed.clearance(P, obs_)[0] < c.under_margin:
            return False
        return posed.clearance(q + fin, obs_t)[0] >= c.under_box_cs_target

    def free(cell):
        if cell not in memo:
            memo[cell] = free_at(pos(*cell))
        return memo[cell]
    top = float(B.hi[2])

    def reach(q):
        probe = Grasp(target=key, xy=q[:2], z=float(q[2]), z_pre=float(q[2]), finger_axis=u, width=0.0, height=float(B.hi[2] - B.lo[2]),
                      top=top, yaw_delta=d)
        return required_z(boxes, probe, q[:2], u[:2], replace(prm, palm_clear=c.rim_palm_clear))[0] <= q[2] + 1e-6
    m_ = d0_ = None
    if sim is not None:
        m_, d0_ = S._raw(sim)

    def arm_ok(q):
        if sim is None:
            return True
        dd = mujoco.MjData(m_); dd.qpos[:] = d0_.qpos; dd.qvel[:] = 0.0
        return solve(m_, dd, q, Rg) <= c.under_box_low_reach
    i0 = int(np.argmin(np.abs(A))); j0 = int(np.argmin(np.abs(Ss))); start = (i0, j0, 0)
    if not free(start):
        return None, dict(reason="grasp pose (level hand)")
    par = {start: None}; dq = deque([start]); end = None; n_arm = 0
    while dq and len(memo) < c.under_box_cs_max_cells:
        cell = dq.popleft()
        q = pos(*cell)
        if cell[2] > 0 and q[2] >= top + c.under_box_clear - float(pts[:, 2].min()) and reach(q):
            if arm_ok(q):
                end = cell; break
            n_arm += 1
        for di, dj, dk in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)):
            nb = (cell[0] + di, cell[1] + dj, cell[2] + dk)
            if 0 <= nb[0] < len(A) and 0 <= nb[1] < len(Ss) and 0 <= nb[2] < len(Z) and nb not in par and free(nb):
                par[nb] = cell; dq.append(nb)
    info = dict(cells=len(memo), arm_out=n_arm)
    if end is None:
        return None, dict(info, reason="no path")
    path = [end]
    while par[path[-1]] is not None:
        path.append(par[path[-1]])
    W = [pos(*x) for x in path]                                        # from the entry cell down to the grasp

    def seg_free(p, q):
        n = max(2, int(np.ceil(np.linalg.norm(q - p) / 0.003)) + 1)
        return all(free_at(p + (q - p) * t) for t in np.linspace(0.0, 1.0, n))
    way = [W[0]]; i = 0
    while i < len(W) - 1:                                              # greedy shortcut: the farthest cell reachable in a straight line
        j = len(W) - 1
        while j > i + 1 and not seg_free(W[i], W[j]):
            j -= 1
        way.append(W[j]); i = j
    if not all(arm_ok(q) for q in way):
        return None, dict(info, reason="arm (waypoints)", way=[np.round(q, 3).tolist() for q in way])
    pre = way[0]
    g_pre = Grasp(target=key, xy=pre[:2], z=float(pre[2]), z_pre=float(pre[2]), finger_axis=u, width=0.0, height=g.height, top=g.top, yaw_delta=d)
    p1 = plan_grasp(boxes, key, replace(prm, palm_clear=c.rim_palm_clear), var, grasp=g_pre)
    Ra = p1.R[-1]
    segs = [linear(a_, Ra, b_, Ra, c.under_v, prm.a_max) for a_, b_ in zip(way[:-1], way[1:])]
    PP = np.vstack([p1.p] + [s_.p[1:] for s_ in segs]); RR = np.concatenate([p1.R] + [s_.R[1:] for s_ in segs])
    starts = [0]; t = p1.T
    for s_ in segs:
        starts.append(t); t += s_.T
    exit_xy = next((q[:2] for q in way[::-1][1:] if np.linalg.norm(q[:2] - xy) > 0.01), (grasp + 0.04 * u)[:2])
    clr = posed.clearance(grasp + pts, obs_)[0]
    gb = Grasp(target=key, xy=xy, z=z0, z_pre=float(pre[2]), finger_axis=u, width=g.width, contact_width=g.contact_width, height=g.height,
               top=g.top, yaw_delta=d,
               bounds=dict(g.bounds, kind="box_under", cspace=True, feasible=True, grasp_clear_mm=round(1000 * clr, 1),
                           pre=np.r_[exit_xy, z0].tolist(), way=[np.round(q, 4).tolist() for q in way]))
    plan = Plan(p=PP, R=RR, T_h=p1.T_h, T=len(PP) - 1, stages=p1.stages, grasp=gb, profile=p1.profile,
                checks=dict(p1.checks, under=True, cspace=True, starts=starts))
    return plan, dict(info, kind="box_under", cspace=dict(way=[np.round(q, 3).tolist() for q in way], grasp_clear_mm=round(1000 * clr, 1)))
