"""quality (every flag off by default): fixes for still runs of >= 10 steps.

- handle_aligned (q_handle_gate): the frying pan's handle (vertical handle grasp, pick_and_place pan_handle and insert) lies near
  the arm's reach: during the last descent the hand lags off the grasp point in xy and does not catch up, so the 6 mm gate
  holds the close until the forced T + 8. The pads straddle a 25 mm handle with a 78 mm opening, so an offset ACROSS the
  handle (along the finger axis) up to half the free opening less q_handle_margin still lands the handle between the pads;
  ALONG the handle the offset is harmless up to q_handle_gate. Accept the gate there once the reference is over the grasp
  point (remaining plan vertical, < 1 mm in xy); the close then fires at its predicted time.
"""
from __future__ import annotations

import numpy as np


def handle_aligned(skill, k: int, p, gap: float, g) -> bool:
    c = skill.ctx.ctrl
    if str((g.bounds or {}).get("kind", "")) != "handle":
        return False
    P, T = skill.plan.p, skill.plan.T
    ref = np.asarray(P[min(k, T)], float); xy = np.asarray(g.xy, float)[:2]
    if float(np.linalg.norm(ref[:2] - xy)) >= 0.001:                     # the plan still moves sideways
        return False
    u = np.asarray(g.finger_axis, float)[:2]; n = float(np.linalg.norm(u))
    if n < 1e-6:
        return False
    u = u / n; e = np.asarray(p, float)[:2] - xy
    across = abs(float(e @ u)); along = float(np.linalg.norm(e - u * float(e @ u)))
    w = float(g.contact_width or g.width)
    tol = max(0.006, 0.5 * (float(gap) - w) - float(getattr(c, "q_handle_margin", 0.008)))
    ok = across < tol and along < float(c.q_handle_gate)
    if ok and getattr(skill, "trigger_q", None) is None:
        skill.trigger_q = dict(k=int(k), across_mm=round(1000 * across, 2), along_mm=round(1000 * along, 2), tol_mm=round(1000 * tol, 2))
    return ok
