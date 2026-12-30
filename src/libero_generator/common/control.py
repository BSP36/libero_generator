"""Reference tracking for the environment's OSC_POSE controller (task-agnostic).

Per step, with the reference pose p_ref[k], R_ref[k] and the next one:
    a_xyz = InverseFF(p_ref[k+1] - p_ref[k]) + kp G_ss^-1 (p_ref[k] - p_k)      (plant.py: MIMO ARX(3) inverse)
    a_rot = (w_k - rho w_{k-1}) / g + kr log(R_ref[k] R_k^T) / (g / (1 - rho))   (first-order rotation lag, world axis-angle)
with w_k = log(R_ref[k+1] R_ref[k]^T). The feed-forward is driven by the REFERENCE, never by measured
velocities (that inversion oscillates in the simulator: x/z/pitch coupling). Actions are clipped to [-1, 1]
and rounded to float32, which is what a dataset stores, so the open-loop replay reproduces the run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .plant import G_SS_INV, InverseFF
from .rotation import log_rot


@dataclass
class Gains:
    g_rot: tuple = (0.0322, 0.0149, 0.0239)     # rotation lag gain per world axis
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.30                           # position error fraction corrected per step (steady-state units)
    kr: float = 0.15                           # rotation error fraction corrected per step


class Tracker:
    def __init__(self, gains: Gains):
        self.g = gains
        self.ff = InverseFF()

    def action(self, pr, pr1, Rr, Rr1, Rm, p, Rn) -> np.ndarray:
        """Six arm actions for this step (reference now / next / previous orientation, measured pose)."""
        g = self.g
        gr, rhor = np.asarray(g.g_rot), np.asarray(g.rho_rot)
        a = np.zeros(6)
        w, w_prev = log_rot(Rr1 @ Rr.T), log_rot(Rr @ Rm.T)
        a[:3] = self.ff.step(pr1 - pr) + g.kp * (G_SS_INV @ (pr - p))
        a[3:6] = (w - rhor * w_prev) / gr + g.kr * log_rot(Rr @ Rn.T) / (gr / (1 - rhor))
        return np.clip(a, -1.0, 1.0)


def as_stored(a: np.ndarray) -> np.ndarray:
    """Round an action to what the dataset stores (float32)."""
    return np.asarray(a).astype(np.float32).astype(np.float64)
