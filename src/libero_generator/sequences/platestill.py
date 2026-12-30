"""Final rise after the last step (default off): after the LAST step of a sequence the composer holds the hand
at zero action ("done" phase) until done fires. When the goal still waits on the placed object (a plate sliding flat in
a drawer) that hold is a still run right before done. With
SequenceParams.ps_final_rise > 0 the hand withdraws instead: straight up by ps_final_rise (orientation and xy held), from the
running release rise's speed to rest (quintic, peak speed <= ps_final_rise_v, peak acceleration <= a_max), as the release tail
does after done (runtime/release.py)."""
from __future__ import annotations

import numpy as np


def quintic_from(v0: float, D: float, T: int):
    """s(t), t = 0..T: s(0) = 0, s'(0) = v0, s''(0) = 0, s(T) = D, s'(T) = s''(T) = 0 (per step units)."""
    A = np.array([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]], float)
    a3, a4, a5 = np.linalg.solve(A, np.array([D - v0 * T, -v0, 0.0]))
    t = np.arange(T + 1, dtype=float)
    return v0 * t + a3 * t ** 3 + a4 * t ** 4 + a5 * t ** 5


def final_rise(p0, v0: float, D: float, v_max: float, a_max: float):
    """(T+1, 3) positions: p0 raised by s(t) (quintic_from), the shortest T whose profile rises monotonically with peak speed
    <= max(v_max, v0) and peak acceleration <= a_max; None when D <= 0."""
    if D <= 0.0:
        return None
    v0 = max(0.0, float(v0)); vm = max(float(v_max), v0)
    for T in range(3, 400):
        s = quintic_from(v0, D, T)
        v = np.diff(s); a = np.diff(v)
        if v.min() >= -1e-6 and v.max() <= vm + 1e-9 and (len(a) == 0 or np.abs(a).max() <= a_max + 1e-9):
            return np.asarray(p0, float)[None, :] + np.outer(s, [0.0, 0.0, 1.0])
    return None
