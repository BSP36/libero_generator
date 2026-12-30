"""Close-push options for drawer closes that stall short of the close threshold (CtrlParams cp_*, default off).

cp_graze: a push candidate is skipped when its contact distance changes by more than cp_graze_tol with the posed hand
cp_graze higher or lower (the contact surface is ambiguous).
cp_wrist: the turn of the pitched bar push goes the way that keeps joint 7 nearer wrist_mid when it exceeds
wrist_turn_max.
"""
from __future__ import annotations

import numpy as np


def grazing(ray_hit, pts, obt, direction, t: float, graze: float, tol: float) -> dict | None:
    """The contact found at distance t is ambiguous: with the posed points `graze` higher or lower the first contact along
    `direction` moves by more than `tol` (or disappears). Returns the evidence (distances in mm), else None."""
    out = {}
    for name, dz in (("up", graze), ("down", -graze)):
        t2, _, _ = ray_hit(pts + np.array([0.0, 0.0, dz]), obt, direction)
        out[name] = round(1000 * float(t2), 1) if np.isfinite(t2) else None
        if not np.isfinite(t2) or abs(float(t2) - t) > tol:
            out["t_mm"] = round(1000 * t, 1)
            return out
    return None
