"""The arm above the hand: its links' clearance to the scene at a planned hand pose. The posed gripper model (common.posed)
covers hand and fingers only; the wrist links above them (robot0_link5 / link6, 15-29 cm over the grip site) can meet a
fixture the hand passes under (an open drawer's side wall during an under-drawer
grasp). The arm's joints for the pose are solved (damped least squares from the current joints, on a copy of the state; the
operational-space controller's posture differs little) and
the distance is MuJoCo's own (mj_geomDistance) between the links' collision geoms and every other collision geom."""
from __future__ import annotations

import mujoco
import numpy as np

from . import scene as S
from .rotation import log_rot

ARM_JOINTS = tuple(f"robot0_joint{i}" for i in range(1, 8))


def solve(m, d, p, R, iters: int = 80, lam: float = 0.05, tol: float = 5e-4):
    """d (a copy) moved to the joints that put the grip site at (p, R); returns the remaining position error (m)."""
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    qa = np.array([m.jnt_qposadr[j] for j in jids]); va = np.array([m.jnt_dofadr[j] for j in jids])
    lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); err = np.inf
    for _ in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep = np.asarray(p) - d.site_xpos[site]; er = log_rot(np.asarray(R) @ d.site_xmat[site].reshape(3, 3).T)
        err = float(np.linalg.norm(ep))
        if err < tol and np.linalg.norm(er) < 1e-2:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, va], jr[:, va]]); e = np.r_[ep, er]
        dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
        d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo, hi)
    mujoco.mj_kinematics(m, d)
    return err


_MARGIN_COPIES: dict = {}


def _margin_copy(m, geoms: tuple, margin: float):
    """A copy of the model (cached) whose `geoms` have their collision margin raised to `margin`: for a clearance query by
    mj_collision only, never stepped."""
    import copy
    key = (geoms, margin)
    hit = _MARGIN_COPIES.get(key)
    if hit is None or hit[0] is not m:                                  # the source model held: its id is never reused
        mc = copy.deepcopy(m)
        mc.geom_margin[list(geoms)] = margin  # fidelity-ok: planning-only copy for a clearance query, never stepped
        _MARGIN_COPIES.clear(); _MARGIN_COPIES[key] = hit = (m, mc)
    return hit[1]


def arm_clearance(sim, p, R, skip=(), links=("robot0_link5", "robot0_link6"), distmax: float = 0.05, only=None, contacts: bool = False):
    """(smallest distance of the links' collision geoms (bodies named in `links`, or starting with a name ending in '*') to every
    other collision geom except the robot's, the gripper's and the bodies in `skip` (scene keys / root names), or only to the
    bodies in `only`; (link geom, other geom)) with the grip site at (p, R). Not usable for fingers against a bowl: its collision
    pieces fill the inside of the wall.
    contacts=True measures through MuJoCo's collision pipeline (the links' geom margin raised to distmax for one mj_collision)
    instead of mj_geomDistance, which returns spurious 0.0 for mesh-mesh pairs."""
    m, d0 = S._raw(sim)
    d = mujoco.MjData(m); d.qpos[:] = d0.qpos; d.qvel[:] = 0.0
    solve(m, d, p, R)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    lid = {b for b, n in enumerate(names) if any(n == l or (l.endswith("*") and n.startswith(l[:-1])) for l in links)}
    mine = [g for g in range(m.ngeom) if m.geom_bodyid[g] in lid and S.is_collision(m, g)]
    pref = lambda keys: tuple(S.owner(k).replace("_main", "") for k in keys)
    best = (distmax, None)
    if contacts:
        others = set()
        for h in range(m.ngeom):
            bn = names[int(m.geom_bodyid[h])]
            if only is not None:
                if bn.startswith(pref(only)):
                    others.add(h)
            elif not (bn.startswith(("robot0_", "gripper0_", "mount0_")) or (skip and bn.startswith(pref(skip)))):
                others.add(h)
        mc = _margin_copy(m, tuple(mine), distmax)                     # a planning copy: the environment's model is never written
        dc = mujoco.MjData(mc); dc.qpos[:] = d.qpos
        mujoco.mj_kinematics(mc, dc); mujoco.mj_collision(mc, dc); d = dc
        for i in range(d.ncon):
            c = d.contact[i]
            g, h = (c.geom1, c.geom2) if c.geom1 in mine else (c.geom2, c.geom1)
            if g in mine and h in others and c.dist < best[0]:
                best = (float(c.dist), (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, h) or names[int(m.geom_bodyid[h])]))
        return best
    for h in range(m.ngeom):
        if not S.is_collision(m, h) or m.geom_type[h] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        bn = names[int(m.geom_bodyid[h])]
        if only is not None:
            if not bn.startswith(pref(only)):
                continue
        elif bn.startswith(("robot0_", "gripper0_", "mount0_")) or (skip and bn.startswith(pref(skip))):
            continue
        for g in mine:
            dist = mujoco.mj_geomDistance(m, d, g, h, distmax, None)
            if dist < best[0]:
                best = (float(dist), (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, h) or bn))
    return best
