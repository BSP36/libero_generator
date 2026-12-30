"""Time laws for rest-to-rest moves: minimum jerk and the S-curve (min-jerk ramps + cruise), and
sums of vertical stages. Units: metres and env steps (1 step = 1/20 s)."""
from __future__ import annotations

import numpy as np

def mj(u):
    """Minimum-jerk blend 10u^3 - 15u^4 + 6u^5 on [0, 1] (clipped outside)."""
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def mj_duration(dist: float, v_max: float, a_max: float) -> int:
    """Shortest integer duration of a rest-to-rest minimum-jerk move with peak speed 1.875 D/T <= v_max
    and peak acceleration 5.7735 D/T^2 <= a_max."""
    if dist < 1e-6:
        return 0
    return int(np.ceil(max(1.875 * dist / v_max, np.sqrt(5.7735 * dist / a_max))))


class Law:
    """Time law of a rest-to-rest move of length D: progress u(t) in [0, 1] and integer duration T.
    'minjerk': u = mj(t/T), T = mj_duration. 'scurve': velocity rises as v*mj(t/T_a), cruises at v and falls
    symmetrically (T_a = 1.875 v / a_max keeps the peak acceleration at a_max). Falls back to min-jerk when D is
    too short to reach the cruise speed. The cruise speed is lowered slightly so that T is an integer."""

    def __init__(self, D: float, v: float, a: float, kind: str = "scurve"):
        self.D = D; self.kind = kind
        T_a = 1.875 * v / a
        if kind == "scurve" and D > v * T_a * 1.2:
            T = int(np.ceil(D / v + T_a)); self.T = T; self.T_a = T_a; self.v = D / (T - T_a)
        else:
            self.kind = "minjerk"; self.T = max(mj_duration(D, v, a), 1); self.T_a = None; self.v = None

    @staticmethod
    def _I(r):
        r = np.clip(r, 0.0, 1.0)
        return 2.5 * r ** 4 - 3 * r ** 5 + r ** 6

    def __call__(self, t):
        t = np.asarray(t, float)
        if self.kind == "minjerk" or self.D < 1e-9:
            return mj(t / self.T)
        v, Ta, T = self.v, self.T_a, self.T
        s = np.where(t <= Ta, v * Ta * self._I(t / Ta),
            np.where(t >= T - Ta, self.D - v * Ta * self._I((T - t) / Ta), v * Ta / 2 + v * (t - Ta)))
        return np.clip(s / self.D, 0.0, 1.0)


def ramp_steps(law: Law) -> float:
    """Duration of a horizontal law's acceleration (= deceleration) ramp: T_a of an S-curve, half the duration of a min-jerk move."""
    return float(law.T_a) if law.kind == "scurve" and law.T_a is not None else 0.5 * law.T


def vertical_law(D: float, prm, T_min: float = 0.0) -> Law:
    """Law of a vertical move of length D (prm.v_max / a_max / timing_v), slowed to a min-jerk move of at least T_min steps
    when it would be shorter: a short lift or set-down then spans the horizontal ramp it overlaps, so the corner between
    them is a curve instead of a hook (T_min = prm.v_blend x the ramp; 0 = off)."""
    law = Law(D, prm.v_max, prm.a_max, prm.timing_v)
    if T_min > law.T and D > 1e-6:
        T = int(np.ceil(T_min))
        law = Law(D, 1.875 * D / T, prm.a_max, "minjerk")
    return law


def descent(t, stages, z0):
    """z0 plus the stages (t0, T, dz[, law]); a stage with a Law uses it, otherwise min-jerk over T."""
    z = np.full_like(np.asarray(t, float), z0)
    for st in stages:
        t0, T, dz = st[:3]
        law = st[3] if len(st) > 3 and st[3] is not None else None
        z = z + dz * (law(np.asarray(t, float) - t0) if law is not None else mj((t - t0) / max(T, 1)))
    return z


def axis_limits(prm, d) -> tuple[float, float]:
    """(speed, acceleration) limits along direction d. Default: prm.v_max / prm.a_max on the path norm.
    With prm.axis_speed the limits apply per world axis (the OSC saturates each action axis at ~13 mm/step
    separately), so a diagonal move may go up to sqrt(2) faster, capped at prm.v_norm_cap."""
    if not getattr(prm, "axis_speed", False):
        return prm.v_max, prm.a_max
    d = np.asarray(d, float); n = float(np.linalg.norm(d))
    if n < 1e-9:
        return prm.v_max, prm.a_max
    k = n / float(np.max(np.abs(d)))
    return min(prm.v_max * k, prm.v_norm_cap), prm.a_max * k


def peak_speed(P, prm) -> float:
    """Peak step of a path for the speed check: norm, or (prm.axis_speed) the largest single-axis step."""
    dP = np.diff(np.asarray(P, float), axis=0)
    if getattr(prm, "axis_speed", False):
        return float(np.max(np.abs(dP)))
    return float(np.max(np.linalg.norm(dP, axis=1)))


def sharpen_end(P, R, search: int = 20, rot_w: float = 0.05, gain: float = 1.0):
    """Retime the end of a rest-to-rest reference (same path, same final pose) so that its speed falls linearly to
    zero from the step of steepest deceleration. The progress along the path is arc length plus rot_w (m/rad) times
    the rotation angle. gain > 1: the fall is that many times steeper.
    P (T+1, 3), R (T+1, 3, 3). Returns (P', R', saved steps); saved <= 0 means no change."""
    from .rotation import log_rot, rodrigues
    P = np.asarray(P, float); R = np.asarray(R, float); T = len(P) - 1
    if T < 4:
        return P, R, 0
    ang = np.array([np.linalg.norm(log_rot(R[k + 1] @ R[k].T)) for k in range(T)])
    s = np.linalg.norm(np.diff(P, axis=0), axis=1) + rot_w * ang       # progress per step (m)
    nz = np.nonzero(s > 1e-7)[0]
    if len(nz) < 4:
        return P, R, 0
    last = int(nz[-1])                                                  # last moving step (the reference may already rest)
    lo = max(0, last - search)
    a = np.diff(s[lo:last + 1])
    if len(a) < 2:
        return P, R, 0
    m = lo + int(np.argmin(a))                                         # s[m] -> s[m + 1] is the steepest deceleration
    v0 = float(s[m]); D = float(np.sum(s[m + 1:last + 1]))
    if v0 < 1e-6 or D < 1e-6:
        return P, R, 0
    n_d = max(1, int(round(2 * D / v0 / max(gain, 1.0))))             # steps of the linear fall
    n_c = max(0, int(round((D - 0.5 * v0 * n_d) / v0)))               # steps held at v0 before it (gain > 1)
    n = n_c + n_d
    saved = (last - m) - n
    if saved <= 0:
        return P, R, 0
    w = np.r_[np.full(n_c, v0), v0 * (1 - np.arange(1, n_d + 1) / (n_d + 1))]; w = w * D / w.sum()
    cum_old = np.r_[0.0, np.cumsum(s[m + 1:last + 1])]                # progress at P[m + 1 + i]
    cum_old = cum_old + 1e-12 * np.arange(len(cum_old))               # strictly increasing
    cum_new = np.r_[0.0, np.cumsum(w)]; cum_new[-1] = cum_old[-1]
    fi = np.interp(cum_new, cum_old, np.arange(len(cum_old), dtype=float)) + (m + 1)
    Pn, Rn = [], []
    for f in fi:
        i = int(np.floor(f)); u = f - i
        if i >= last + 1 or u < 1e-9:
            i = min(i, last + 1); Pn.append(P[i]); Rn.append(R[i]); continue
        Pn.append((1 - u) * P[i] + u * P[i + 1]); Rn.append(rodrigues(u * log_rot(R[i + 1] @ R[i].T)) @ R[i])
    Pn[-1] = P[last + 1]; Rn[-1] = R[last + 1]
    P2 = np.vstack([P[:m + 1], np.array(Pn), P[last + 2:]]) if last + 2 <= T else np.vstack([P[:m + 1], np.array(Pn)])
    R2 = np.concatenate([R[:m + 1], np.array(Rn), R[last + 2:]]) if last + 2 <= T else np.concatenate([R[:m + 1], np.array(Rn)])
    return P2, R2, saved


def sharpen_start(P, R, search: int = 20, rot_w: float = 0.05, gain: float = 1.0):
    """sharpen_end mirrored: the speed rises linearly from rest to the step of steepest acceleration. Returns (P', R', saved);
    every index of the original path after the window moves by -saved."""
    P2, R2, saved = sharpen_end(np.asarray(P, float)[::-1], np.asarray(R, float)[::-1], search, rot_w, gain)
    if saved <= 0:
        return np.asarray(P, float), np.asarray(R, float), 0
    return P2[::-1].copy(), R2[::-1].copy(), saved


def skew_retime(P, R, c: float, rot_w: float = 0.05):
    """Retime a rest-to-rest reference along its own path (same poses, same order) so that its speed bell leans: the
    old time tau advances by f(tau) = 1 + c (2 tau / T - 1) per step, capped at the reference's fastest step.
    c > 0: slower start, faster end; c < 0: the reverse. The progress along the path is arc length plus rot_w
    (m/rad) times the rotation angle. P (T+1, 3), R (T+1, 3, 3). Returns (P', R', tau) with tau[n] the old
    (fractional) index of new step n; c == 0 or a path shorter than 4 steps returns the arrays as given."""
    from .rotation import log_rot, rodrigues
    P = np.asarray(P, float); R = np.asarray(R, float); T = len(P) - 1
    if T < 4 or abs(c) < 1e-9:
        return P, R, np.arange(T + 1, dtype=float)
    ang = np.array([np.linalg.norm(log_rot(R[k + 1] @ R[k].T)) for k in range(T)])
    s = np.linalg.norm(np.diff(P, axis=0), axis=1) + rot_w * ang
    s_max = float(s.max())
    if s_max < 1e-9:
        return P, R, np.arange(T + 1, dtype=float)
    tau = [0.0]
    while tau[-1] < T - 1e-9:
        t = tau[-1]; i = min(int(t), T - 1); f = 1.0 + c * (2.0 * t / T - 1.0)
        v = max(s[i], s[min(i + 1, T - 1)])
        if v * f > s_max:
            f = s_max / v
        tau.append(min(float(T), t + max(f, 0.05)))
    tau = np.array(tau)
    Pn, Rn = [], []
    for t in tau:
        i = min(int(np.floor(t)), T - 1); u = t - i
        Pn.append((1 - u) * P[i] + u * P[i + 1]); Rn.append(rodrigues(u * log_rot(R[i + 1] @ R[i].T)) @ R[i])
    Pn[-1] = P[-1]; Rn[-1] = R[-1]
    return np.array(Pn), np.array(Rn), tau


def stretch_retime(P, R, f: float):
    """Retime a rest-to-rest reference uniformly along its own path (same poses, same order): new step n is old time
    n / f, so every speed is divided by f, every acceleration by f^2 (f > 1: slower).
    P (T+1, 3), R (T+1, 3, 3). Returns (P', R'); f <= 1 or a path shorter than 2 steps returns the arrays as given."""
    from .rotation import log_rot, rodrigues
    P = np.asarray(P, float); R = np.asarray(R, float); T = len(P) - 1
    if T < 2 or f <= 1.0 + 1e-9:
        return P, R
    n = int(np.ceil(T * f))
    tau = np.minimum(np.arange(n + 1) * (T / n), float(T))
    Pn, Rn = [], []
    for t in tau:
        i = min(int(np.floor(t)), T - 1); u = t - i
        Pn.append((1 - u) * P[i] + u * P[i + 1]); Rn.append(rodrigues(u * log_rot(R[i + 1] @ R[i].T)) @ R[i])
    Pn[-1] = P[-1]; Rn[-1] = R[-1]
    return np.array(Pn), np.array(Rn)


def retimed_index(tau, k: int) -> int:
    """New step index of old index k after skew_retime (the first new step at or after it)."""
    return int(np.searchsorted(np.asarray(tau), float(k) - 1e-9))


def release_rise(t: float, total: float, v: float, n_ramp: int) -> float:
    """Height (m) of the rise that follows a release, t steps after it starts (t <= 0: 0): speed ramps up as v * mj(t / n_ramp),
    then cruises at v until `total` (the hand leaves the dropped object at once instead of holding still until the
    goal holds; the speed then ramps down again as the next move takes over)."""
    if t <= 0 or total <= 0:
        return 0.0
    n = max(int(n_ramp), 1)
    ramp = v * n * 0.5                                    # travel during the ramp (integral of v * mj(t / n) over n steps)
    if t <= n:
        u = t / n
        z = v * n * (2.5 * u ** 4 - 3 * u ** 5 + u ** 6)  # integral of mj
    else:
        z = ramp + v * (t - n)
    return float(min(z, total))
