"""The hook pull's wrist half-turn (CtrlParams oc_hook_wrist, default off).

The hook pull turns the closed hand so that its finger axis lies along the handle bar; two half-turns give the same
contact. With the flag the plan is made for both, the arm configuration along each is estimated by inverse kinematics on
a scratch copy of the simulator, and the other half-turn is taken when the default one leaves joint 7 less than
oc_wrist_margin from its limit."""
from __future__ import annotations

import numpy as np

ARM = tuple(f"robot0_joint{i}" for i in range(1, 8))


def _ik_limited(m, d, site, adr, dof, p, R, iters: int = 150, tol: float = 1e-4, step: float = 0.1) -> float:
    """Damped least squares from d's arm configuration (d is modified), each step at most `step` rad (one unlimited solve from far
    away diverges). Not clamped to the joint ranges: like the robot's OSC (a Jacobian
    tracker, no global solve), it shows a joint running past its range instead of finding another arm configuration. Returns the
    residual."""
    import mujoco
    from ...common.rotation import log_rot
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); err = np.inf
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e = np.r_[p - d.site_xpos[site], log_rot(R @ d.site_xmat[site].reshape(3, 3).T)]
        err = float(np.linalg.norm(e))
        if err < tol:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        Jm = np.vstack([jp, jr])[:, dof]
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-4 * np.eye(6), e)
        n = float(np.abs(dq).max())
        if n > step:
            dq *= step / n
        for a, x in zip(adr, dq):
            d.qpos[a] += x
    return err


def arm_margin(env, poses, n_lead: int = 10) -> dict:
    """Estimated arm joints at each (p, R) of `poses` (site gripper0_grip_site): IK on a scratch MjData, chained from the current
    configuration through n_lead interpolated poses to the first pose, then pose to pose (small steps, as the tracker moves).
    Returns dict(margin=min over poses and joints of the distance to the joint range (rad), joint=index of the binding joint
    (1-based), m7=joint 7's own margin, q7=[joint 7 at each pose], err=[IK residual at each pose]); a pose the IK does not reach
    (residual > 5 mm / 0.005 rad, the far end of a stretched pull) counts as margin <= 0, but m7 keeps the tracked joint-7 angle
    (where the pull's end is out of reach for both half-turns, joint 7 still decides)."""
    import mujoco
    from ...common import scene as S
    from ...common.paths import slerp
    m, d = S._raw(env.sim)
    v = mujoco.MjData(m); mujoco.mj_copyData(v, m, d)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM]
    adr = [m.jnt_qposadr[j] for j in jid]; dof = [m.jnt_dofadr[j] for j in jid]
    lo = np.array([m.jnt_range[j][0] for j in jid]); hi = np.array([m.jnt_range[j][1] for j in jid])
    mujoco.mj_kinematics(m, v)
    p0 = v.site_xpos[site].copy(); R0 = v.site_xmat[site].reshape(3, 3).copy()
    p1, R1 = np.asarray(poses[0][0], float), np.asarray(poses[0][1], float)
    lead = [(p0 + (p1 - p0) * u, slerp(R0, R1, u)[0]) for u in np.linspace(0.0, 1.0, n_lead + 1)[1:-1]]
    for p, R in lead:
        _ik_limited(m, v, site, adr, dof, p, R, iters=60)
    best, who, q7s, errs, m7 = np.inf, 0, [], [], np.inf
    for p, R in poses:
        e = _ik_limited(m, v, site, adr, dof, np.asarray(p, float), np.asarray(R, float))
        q = np.array([v.qpos[a] for a in adr])
        mg = np.minimum(q - lo, hi - q)
        m7 = min(m7, float(mg[6]))                                       # joint 7 as tracked, also where the pose is not reached
        if e > 0.005:
            mg = np.minimum(mg, 0.0)
        if float(mg.min()) < best:
            best, who = float(mg.min()), int(np.argmin(mg)) + 1
        q7s.append(round(float(q[6]), 3)); errs.append(round(float(e), 4))
    return dict(margin=round(best, 3), joint=who, m7=round(m7, 3), q7=q7s, err=errs)
