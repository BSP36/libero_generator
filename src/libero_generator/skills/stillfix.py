"""stillfix (every flag off by default): removal of three holds that leave a still run of 20 steps or more before done.

- stall_close (sf_stall_v): approach_pick's close fires as soon as the hand has stopped after the arrival.
- gate_reference (sf_gate_boost): while the stacked close gate holds, the reference is pushed past the grasp point by
  boost x the remaining xy error.
- settled_disp (sf_settle_win): lift_off's start wait judges rest on the pose change over the last sf_settle_win steps
  (moved < sf_settle_d, turned < sf_settle_deg) instead of the instantaneous speed.
"""
from __future__ import annotations

import numpy as np

from ..common import scene as S


def stall_close(skill, k: int, p) -> bool:
    """True when the hand has moved less than ctrl.sf_stall_v (m/step) on each of the last 2 steps, at or after the planned
    arrival, within ctrl.sf_stall_xy of the grasp point (xy). Keeps the positions on the skill (read-only otherwise)."""
    c = skill.ctx.ctrl
    h = skill.__dict__.setdefault("_sf_hist", [])
    h.append(np.asarray(p, float).copy())
    if len(h) > 3:
        del h[0]
    if k < skill.plan.T or len(h) < 3:
        return False
    v = float(getattr(c, "sf_stall_v", 0.0))
    if max(np.linalg.norm(h[2] - h[1]), np.linalg.norm(h[1] - h[0])) >= v:
        return False
    err = float(np.linalg.norm(np.asarray(p, float)[:2] - np.asarray(skill.plan.grasp.xy, float)[:2]))
    if err >= float(getattr(c, "sf_stall_xy", 0.015)):
        return False
    skill.trigger_sf = dict(stall_k=int(k), err_mm=round(1000 * err, 2))
    return True


def gate_active(ctx) -> bool:
    return (float(getattr(ctx.ctrl, "sf_gate_boost", 0.0) or 0.0) > 0.0 and ctx.closed_at is None
            and bool((getattr(ctx, "stacked_info", None) or {}).get("chosen"))
            and float(getattr(ctx.ctrl, "stacked_close_tol", 0.0) or 0.0) > 0.0)


def gate_reference(skill, pT, RT):
    """The held reference while the stacked close gate waits: pT + boost * (pT - p) in xy (the step capped at sf_gate_cap)."""
    c = skill.ctx.ctrl
    p = getattr(skill, "_sf_p", None)
    if p is None:
        return pT, pT, RT, RT
    e = np.zeros(3); e[:2] = np.asarray(pT, float)[:2] - np.asarray(p, float)[:2]
    d = float(c.sf_gate_boost) * e
    n = float(np.linalg.norm(d)); cap = float(getattr(c, "sf_gate_cap", 0.006))
    if n > cap:
        d *= cap / n
    q = np.asarray(pT, float) + d
    return q, q, RT, RT


def _free_pose(sim, key: str):
    import mujoco
    m, d = S._raw(sim)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)
    while b > 0:
        if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(m.jnt_qposadr[m.body_jntadr[b]])
            return np.array(d.qpos[a:a + 3], float), np.array(d.qpos[a + 3:a + 7], float)
        b = int(m.body_parentid[b])
    return None, None


def settled_disp(ctx) -> bool:
    """lift_off.settled_target by pose: over the last sf_settle_win steps the target moved < sf_settle_d (m) and turned
    < sf_settle_deg. History on ctx._sf_settle (not in the result record)."""
    c = ctx.ctrl; st = ctx.lift_off_settle
    pos, quat = _free_pose(ctx.env.sim, st["key"])
    if pos is None:
        return True
    h = ctx.__dict__.setdefault("_sf_settle", [])
    h.append((pos, quat, float(ctx.obs["robot0_gripper_qpos"][0])))
    n = int(c.sf_settle_win)
    if len(h) > n + 1:
        del h[0]
    if len(h) < n + 1:
        return False
    p0, q0, f0 = h[0]
    dp = max(float(np.linalg.norm(x - p0)) for x, _, _ in h)
    dq = max(2.0 * float(np.degrees(np.arccos(min(1.0, abs(float(q @ q0)))))) for _, q, _ in h)
    df = max(abs(f - f0) for _, _, f in h)                       # the fingers' opening from the init has finished too: the grasp is
    ok = dp < float(c.sf_settle_d) and dq < float(c.sf_settle_deg) and df < float(c.sf_settle_d)   # planned on the snapshot's finger q
    if ok:
        st["sf_settle"] = dict(win=n, d_mm=round(1000 * dp, 3), deg=round(dq, 3), finger_mm=round(1000 * df, 3))
    return ok
