"""Bridge: the speed dip of a lead-in replaced by a quintic in time (suite option approach_bridge; default off).

Where a sequence's lift-out is joined into the next approach (skills/lead_in.py), the steps around the remaining speed
dip are replaced by fewer steps of a quintic that matches position, velocity and acceleration at both ends. A candidate
is kept only when its acceleration and jerk stay within bridge_acc_gain / bridge_jerk_gain of the replaced window's, the
reference's SPARC improves by at least bridge_gain_min and the lead-in join's clearance guard holds on the new piece.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common.paths import slerp
from ..metrics.trajectory import compute_sparc


@dataclass
class BridgeParams:
    approach_bridge: tuple = ()       # which dips to bridge: ("lead_in",) = the lift-out joined into the approach (lead_in.py);
                                      # () = off (the four suites)
    bridge_acc_gain: float = 1.0      # the new piece's peak acceleration <= this x the replaced window's (+-2 steps)
    bridge_jerk_gain: float = 1.0     # ... and its peak jerk (third difference) <= this x the window's
    bridge_jerk_sum: float = 1.0      # ... and the reference's summed |jerk| <= this x the original's (the mean jerk metric)
    bridge_gain_min: float = 0.005    # kept only when the reference's SPARC improves by this fraction
    bridge_tries: int = 60            # candidates checked against the clearance rule, best SPARC first


def quintic(p0, v0, a0, p1, v1, a1, n: int) -> np.ndarray:
    """(n + 1, d) samples of the quintic from (p0, v0, a0) to (p1, v1, a1) in n steps (v, a per step, per step^2)."""
    T = float(n); t = (np.arange(n + 1) / T)[:, None]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    V0, V1, A0, A1 = np.asarray(v0) * T, np.asarray(v1) * T, np.asarray(a0) * T * T, np.asarray(a1) * T * T
    d = p1 - p0
    c3 = 10 * d - 6 * V0 - 4 * V1 - 1.5 * A0 + 0.5 * A1
    c4 = -15 * d + 8 * V0 + 7 * V1 + 1.5 * A0 - A1
    c5 = 6 * d - 3 * V0 - 3 * V1 - 0.5 * A0 + 0.5 * A1
    return p0 + V0 * t + 0.5 * A0 * t ** 2 + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5


def warp(D: int, n: int) -> np.ndarray:
    """Fractional input step (0..D) per new step (0..n) of a cubic time warp with unit rate at both ends: the orientation in
    the new piece keeps the reference's own rotation rate where the piece joins it (an arc-length map makes the rotation rate
    jump at the join)."""
    s = np.arange(n + 1) / n
    return np.clip(n * (s ** 3 - 2 * s ** 2 + s) + D * (-2 * s ** 3 + 3 * s ** 2) + n * (s ** 3 - s ** 2), 0.0, D)


def splice(P, R, q1: int, q2: int, n: int):
    """P, R with steps q1..q2 replaced by the n-step quintic (q1 >= 1, q2 <= len(P) - 2); returns (P', R')."""
    v = lambda k: 0.5 * (P[k + 1] - P[k - 1])
    a = lambda k: P[k + 1] - 2.0 * P[k] + P[k - 1]
    B = quintic(P[q1], v(q1), a(q1), P[q2], v(q2), a(q2), n)
    x = warp(q2 - q1, n)
    i0 = np.clip(np.floor(x).astype(int), 0, q2 - q1 - 1); f = x - i0
    RB = np.stack([slerp(R[q1 + i], R[q1 + i + 1], [w])[0] for i, w in zip(i0, f)])
    RB[0], RB[-1] = R[q1], R[q2]
    return np.vstack([P[:q1], B, P[q2 + 1:]]), np.concatenate([R[:q1], RB, R[q2 + 1:]])


def speed(P) -> np.ndarray:
    return np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1)


def _peaks(v, lo: int, hi: int, floor: float = 1e-3) -> list:
    return [k for k in range(max(lo, 1), min(hi, len(v) - 1)) if v[k] >= v[k - 1] and v[k] > v[k + 1] and v[k] > floor]


def window(P, lo: int, hi: int):
    """(q1 range, q2 range, dip step) around the first speed dip of the reference after step lo (the step the hand clears
    every body) and before hi, or None (no dip below 0.7 x the next peak)."""
    v = speed(P); T = len(P) - 1
    pk = _peaks(v, lo, hi)
    m = next((k for k in range(max(lo, 1) + 1, min(hi, T - 1)) if v[k] <= v[k - 1] and v[k] < v[k + 1]), None)
    if m is None:
        return None
    b = next((k for k in pk if k > m), None)
    if b is None or v[m] > 0.7 * v[b]:
        return None
    a = max([k for k in pk if k < m] + [lo])
    return range(max(a, 1), m + 1), range(m + 1, b + 1), m


def best(P, R, q1s, q2s, ok, prm, info: dict | None = None):
    """The best spliced reference (by its SPARC) over q1 in q1s, q2 in q2s, n in [ceil((q2-q1)/2), q2-q1] passing the
    limits and ok(P', R', q1, n); (P', R', record) or (None, None, record)."""
    P = np.asarray(P, float); dt = 0.05
    s0 = compute_sparc(P, dt)
    js0 = float(np.linalg.norm(np.diff(P, 3, axis=0), axis=1).sum())
    rows = []
    for q1 in q1s:
        for q2 in q2s:
            if q2 - q1 < 3 or q1 < 2 or q2 > len(P) - 3:
                continue
            w = P[q1 - 2: q2 + 3]
            a_ref = float(np.linalg.norm(np.diff(w, 2, axis=0), axis=1).max()); j_ref = float(np.linalg.norm(np.diff(w, 3, axis=0), axis=1).max())
            v_ref = float(speed(w).max())
            for n in range(max(2, (q2 - q1 + 1) // 2), q2 - q1 + 1):
                P2, _ = _quick(P, q1, q2, n)
                u = P2[q1 - 2: q1 + n + 3]
                if np.linalg.norm(np.diff(u, 2, axis=0), axis=1).max() > prm.bridge_acc_gain * a_ref + 1e-9:
                    continue
                if np.linalg.norm(np.diff(u, 3, axis=0), axis=1).max() > prm.bridge_jerk_gain * j_ref + 1e-9:
                    continue
                if speed(u).max() > v_ref + 1e-9:
                    continue
                if np.linalg.norm(np.diff(P2, 3, axis=0), axis=1).sum() > prm.bridge_jerk_sum * js0 + 1e-12:
                    continue
                s = compute_sparc(P2, dt)
                if s >= s0 + prm.bridge_gain_min * abs(s0):
                    rows.append((s, -n, q1, q2, n))
    rows.sort(reverse=True)
    rec = dict(info or {}, sparc0=round(float(s0), 4), candidates=len(rows))
    for i, (s, _, q1, q2, n) in enumerate(rows[: prm.bridge_tries]):
        P2, R2 = splice(P, R, q1, q2, n)
        if ok(P2, R2, q1, n):
            rec.update(q1=int(q1), q2=int(q2), n=int(n), saved=int(q2 - q1 - n), sparc=round(float(s), 4), tried=i + 1)
            return P2, R2, rec
    rec.update(tried=min(len(rows), prm.bridge_tries))
    return None, None, rec


def _quick(P, q1, q2, n):
    """Position-only splice (the candidate screen)."""
    v = lambda k: 0.5 * (P[k + 1] - P[k - 1])
    a = lambda k: P[k + 1] - 2.0 * P[k] + P[k - 1]
    B = quintic(P[q1], v(q1), a(q1), P[q2], v(q2), a(q2), n)
    return np.vstack([P[:q1], B, P[q2 + 1:]]), None

