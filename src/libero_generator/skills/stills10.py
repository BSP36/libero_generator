"""stills10 (all off by default): removal of still runs of 10 steps or more at the stacked close gate
(stacked.close_gate).

- s10_gate_pred: the gate passes once the error predicted at pad contact, err * r ** n_touch, is within the tolerance
  (s10_gate_tol), r being the measured convergence ratio per step (accepted when r <= s10_gate_decay).
- s10_gate_rate (0 off): r is this fixed ratio after the planned arrival instead of the measured one.
- s10_gate_stall (m/step, 0 off): the gate also passes once the hand, at or after the planned arrival, moved less than
  this on each of the last 2 steps.
"""
from __future__ import annotations


def gate_predicted(ctx, skill, k: int, err: float, tol: float, p=None) -> bool:
    h = skill.__dict__.setdefault("_s10_err", {})
    h[int(k)] = float(err)
    v_st = float(getattr(ctx.ctrl, "s10_gate_stall", 0.0) or 0.0)
    if v_st > 0.0 and p is not None:                                   # s10_gate_stall: the hand blocked after the arrival
        import numpy as np
        hp = skill.__dict__.setdefault("_s10_p", {}); hp[int(k)] = np.asarray(p, float).copy()
        a, b = hp.get(int(k) - 1), hp.get(int(k) - 2)
        if (k >= skill.plan.T and a is not None and b is not None and float(np.linalg.norm(hp[int(k)] - a)) < v_st
                and float(np.linalg.norm(a - b)) < v_st):
            (ctx.stacked_info or {}).setdefault("close_gate", {})["s10_stall"] = int(k)
            return True
    e1 = h.get(int(k) - 1)
    if e1 is None or e1 <= 1e-6:
        return False
    rate = float(getattr(ctx.ctrl, "s10_gate_rate", 0.0) or 0.0)
    if rate > 0.0:                                                     # s10_gate_rate: the lag is held until the reference stops
        if err > e1 + 2e-4:                                            # at T, then decays at `rate` per step (not diverging)
            return False
        n = float((getattr(skill, "trigger", None) or {}).get("n_touch", 0.0))
        m = max(0.0, k + n - float(skill.plan.T))
        t = float(getattr(ctx.ctrl, "s10_gate_tol", 0.0) or 0.0) or tol
        return err * rate ** m < t
    r = err / e1
    if not (0.0 < r <= float(getattr(ctx.ctrl, "s10_gate_decay", 0.9))):
        return False
    n = float((getattr(skill, "trigger", None) or {}).get("n_touch", 0.0))
    t = float(getattr(ctx.ctrl, "s10_gate_tol", 0.0) or 0.0) or tol    # s10_gate_tol: the predicted error's own tolerance
    return err * r ** n < t
