"""Tail-in (connector): a sequence step that ends with a planned free move hands that move over to the next step while it
still runs, so the hand does not stop between the two steps.

The next step plans its path from the move's end pose and blends its own approach into the rest of the move
(common.paths.blend). Its planning reads a scratch copy of the simulator state with the arm posed at the move's end
(posed_view). Guard (as skills/lead_in.py): the joined path follows the handed-over move until the open hand clears every
body by `margin`, and keeps the unjoined chain's clearance from there; otherwise the move runs to its end first."""
from __future__ import annotations

import numpy as np

from ..common import posed
from ..common import scene as S
from ..common.paths import Path, blend
from ..common.rotation import log_rot

ARM = tuple(f"robot0_joint{i}" for i in range(1, 8))


def _ik(m, d, site, p, R, iters: int = 100, tol: float = 1e-5):
    """Arm joints that put `site` at (p, R) (damped least squares from d's configuration; d is modified)."""
    import mujoco
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM]
    dof = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM]
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    err = np.inf
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        e = np.r_[p - d.site_xpos[site], log_rot(R @ d.site_xmat[site].reshape(3, 3).T)]
        err = float(np.linalg.norm(e))
        if err < tol:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        Jm = np.vstack([jp, jr])[:, dof]
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-6 * np.eye(6), e)
        for a, x in zip(adr, dq):
            d.qpos[a] += x
    return err


class _SimView:
    """Read-only stand-in for the environment's sim: the real model, a scratch MjData (common.scene._raw reads .model / .data)."""
    def __init__(self, model, data):
        self.model, self.data = model, data


class _EnvView:
    """The env with `sim` replaced by a _SimView; every other attribute is the real env's."""
    def __init__(self, env, sim):
        self._real, self.sim = env, sim

    def __getattr__(self, n):
        return getattr(self._real, n)


def posed_view(env, p, R):
    """(env view whose sim is a copy of the current state with the arm posed so that the grip site is at (p, R) and every
    velocity zero, IK residual). The simulator is not written."""
    import mujoco
    m, d = S._raw(env.sim)
    v = mujoco.MjData(m); mujoco.mj_copyData(v, m, d)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    err = _ik(m, v, site, np.asarray(p, float), np.asarray(R, float))
    v.qvel[:] = 0.0
    mujoco.mj_forward(m, v)
    return _EnvView(env, _SimView(m, v)), err


def join_tail(tail: Path, path: Path, k_end: int, R0, parts_open, obs, margin: float, tol: float, overlaps) -> tuple:
    """tail (the handed-over move, from this step on) with path (planned from its end) blended in, the join checked up to
    path step k_end (the first contact). Returns (joined Path, path's start step in it, step from which the gripper may
    close, info)."""
    clr = [posed.path_clearance(tail.p[j:j + 1], tail.R[j:j + 1], R0, parts_open, obs)[0] for j in range(tail.T + 1)]
    j_clear = next((j for j in range(tail.T + 1) if all(x >= margin for x in clr[j:])), None)
    info = dict(T_tail=tail.T, j_clear=j_clear, tail_clear_mm=round(1000 * min(clr), 1))
    A = Path(path.p[:k_end + 1], path.R[:k_end + 1])
    stop = Path(np.vstack([tail.p, path.p[1:]]), np.concatenate([tail.R, path.R[1:]]))
    if j_clear is None:
        info.update(used=False); return stop, tail.T, tail.T, info
    ref, _ = posed.path_clearance(np.vstack([tail.p[j_clear:], A.p[1:]]), np.concatenate([tail.R[j_clear:], A.R[1:]]), R0, parts_open, obs)
    need = min(margin, ref) - tol; room = tail.T - j_clear; tried = []
    for f in overlaps:
        ov = int(round(f * min(room, A.T)))
        if ov <= 0:
            break
        J, starts = blend([tail, path], [ov])
        k1 = starts[1] + k_end
        c, where = posed.path_clearance(J.p[j_clear:k1 + 1], J.R[j_clear:k1 + 1], R0, parts_open, obs)
        tried.append(dict(overlap=ov, T=J.T, clearance_mm=round(1000 * c, 1), binding=where))
        if c >= need:
            info.update(ref_mm=round(1000 * ref, 1), tried=tried, used=True)
            return J, starts[1], j_clear, info
    info.update(ref_mm=round(1000 * ref, 1), tried=tried, used=False)
    return stop, tail.T, tail.T, info


