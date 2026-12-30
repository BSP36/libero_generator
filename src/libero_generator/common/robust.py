"""Robustness audit (test only, default off): pose errors injected into planned paths at the critical moments, as a
policy that is a few mm or degrees off would make them (PlanParams.rb_grasp / rb_place / rb_lead). Nothing here runs unless
one of those options is non-zero."""
from __future__ import annotations

import numpy as np

from .timing import mj


def active(v) -> bool:
    return any(float(x) != 0.0 for x in (v or ()))


def blend(j: int, j_end: int, lead: int) -> float:
    """0 before j_end - lead, min-jerk to 1 at j_end, 1 after."""
    lead = max(int(lead), 1)
    return float(mj(np.clip((j - (j_end - lead)) / lead, 0.0, 1.0)))


def shift_path(P, R, j_end: int, lead: int, d, yaw_deg: float = 0.0):
    """Copies of positions P (n, 3) and rotations R (n, 3, 3) with the offset d (3,) and a turn of yaw_deg about the world
    vertical blended in over the `lead` steps before index j_end and held after it."""
    P = np.array(P, float, copy=True); R = np.array(R, float, copy=True)
    d = np.asarray(d, float)[:3]; a = np.radians(float(yaw_deg))
    for j in range(len(P)):
        f = blend(j, j_end, lead)
        if f <= 0.0:
            continue
        P[j] = P[j] + f * d
        if a != 0.0:
            c, s = np.cos(f * a), np.sin(f * a)
            R[j] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R[j]
    return P, R


def grasp_offset(prm) -> tuple:
    """(d (3,), yaw deg) of PlanParams.rb_grasp, or None when off."""
    v = tuple(getattr(prm, "rb_grasp", ()) or ())
    if not active(v):
        return None
    v = (tuple(float(x) for x in v) + (0.0, 0.0, 0.0, 0.0))[:4]
    return np.asarray(v[:3]), v[3]


def place_offset(prm):
    """d (3,) of PlanParams.rb_place, or None when off."""
    v = tuple(getattr(prm, "rb_place", ()) or ())
    if not active(v):
        return None
    return np.asarray((tuple(float(x) for x in v) + (0.0, 0.0, 0.0))[:3])
