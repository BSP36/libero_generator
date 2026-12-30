"""wine (every flag off by default): still runs >= 10 steps in wine-bottle episodes.

- reach_aligned (wn_reach_xy): the wine bottle on the cabinet top is grasped near the arm's reach: during the last vertical
  descent the hand drifts off the grasp point in xy (and stops high) while the reference goes on. approach_pick's close gate
  (xy within 6 mm) then fails at the predicted close time and the close comes at T + 8 (or, with sf_stall_v, at the stall).
  Accept the gate up to wn_reach_xy when the error is that drift: a box (top) grasp, the reference already over the grasp
  point (remaining plan vertical, < 1 mm in xy) and the hand above the grasp height.
"""
from __future__ import annotations

import numpy as np


def reach_aligned(skill, k: int, p, g) -> bool:
    c = skill.ctx.ctrl
    if str(getattr(skill.ctx, "grasp_kind", None) or "box") != "box":
        return False
    P, T = skill.plan.p, skill.plan.T
    ref = np.asarray(P[min(k, T)], float); xy = np.asarray(g.xy, float)[:2]
    if float(np.linalg.norm(ref[:2] - xy)) >= 0.001:                     # the plan still moves sideways: not a drift
        return False
    p = np.asarray(p, float)
    if p[2] < float(g.z) - 0.002:
        return False
    err = float(np.linalg.norm(p[:2] - xy))
    ok = err < float(c.wn_reach_xy)
    if ok and getattr(skill, "trigger_wn", None) is None:
        skill.trigger_wn = dict(k=int(k), err_mm=round(1000 * err, 2))
    return ok
