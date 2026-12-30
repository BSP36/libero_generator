"""Posed site paths: a site position / orientation per env step, concatenation, orientation slerp and a
straight move under an S-curve / min-jerk law. Opt-in helper for primitives whose hand tilts or turns
(open_close, insert)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rotation import log_rot, rodrigues
from .timing import Law


@dataclass
class Path:
    p: np.ndarray                 # (T+1, 3)
    R: np.ndarray                 # (T+1, 3, 3)
    info: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.p) - 1


def concat(*paths: Path) -> Path:
    P = [paths[0].p]; R = [paths[0].R]
    for q in paths[1:]:
        P.append(q.p[1:]); R.append(q.R[1:])
    return Path(np.vstack(P), np.concatenate(R), {})


def slerp(R0, R1, u):
    w = log_rot(R1 @ R0.T)
    return np.stack([rodrigues(w * x) @ R0 for x in np.atleast_1d(u)])


def linear(p0, R0, p1, R1, v: float, a: float, kind: str = "scurve", w: float = 0.09) -> Path:
    """Straight move (position and orientation together) with an S-curve / min-jerk law on the length; the
    duration is at least what the rotation needs at an average of w / 1.875 rad/step (min-jerk peak w)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    D = float(np.linalg.norm(p1 - p0)); ang = float(np.linalg.norm(log_rot(R1 @ R0.T)))
    law = Law(max(D, 1e-6), v, a, kind)
    T = max(law.T, int(np.ceil(1.875 * ang / w)) if ang > 1e-4 else 1, 1)
    if law.T < T:
        law = Law(max(D, 1e-6), max(D, 1e-6) * 1.875 / T, a, "minjerk")
    u = law(np.arange(T + 1, dtype=float))
    return Path(p0 + np.outer(u, p1 - p0), slerp(R0, R1, u), dict(D=D, T=T))


def blend(paths, overlaps) -> tuple[Path, list]:
    """Rest-to-rest moves joined without the stops between them: move i + 1 starts overlaps[i] steps before move i ends and
    the displacements add up (position: sum of each move's displacement; orientation: each move's rotation applied in turn).
    With an overlap equal to the deceleration of one move and the acceleration of the next the speed does not fall to zero
    at the via point; the corner between non-parallel moves is cut. Returns the path and each move's start step."""
    starts = [0]
    for q, o in zip(paths[:-1], overlaps):
        starts.append(starts[-1] + q.T - int(o))
    T = max(s + q.T for s, q in zip(starts, paths))
    t = np.arange(T + 1)
    P = np.repeat(paths[0].p[:1], T + 1, 0).astype(float)
    R = np.repeat(paths[0].R[:1], T + 1, 0).astype(float)
    for s, q in zip(starts, paths):
        j = np.clip(t - s, 0, q.T)
        P += q.p[j] - q.p[0]
        dR = np.einsum("tij,kj->tik", q.R[j], q.R[0])                  # R_q(t) R_q(0)^T
        R = np.einsum("tij,tjk->tik", dR, R)
    return Path(P, R, dict(starts=starts, overlaps=list(overlaps))), starts


def retime(path: Path, v: float, a: float, keep=()) -> tuple[Path, list]:
    """The same curve run with one S-curve law on its length (accelerate, cruise at v, decelerate once); orientation follows the
    position along the curve. keep: step indices of the input whose new step indices are returned (phase boundaries)."""
    P = path.p; s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    law = Law(max(float(s[-1]), 1e-6), v, a, "scurve"); T = max(law.T, 2)
    u = law(np.arange(T + 1, dtype=float)) * s[-1]
    x = np.interp(u, s, np.arange(len(P), dtype=float))                 # fractional input index per new step
    i0 = np.clip(np.floor(x).astype(int), 0, len(P) - 2); f = x - i0
    Pn = P[i0] * (1 - f)[:, None] + P[i0 + 1] * f[:, None]
    Rn = np.stack([slerp(path.R[i], path.R[i + 1], [w])[0] for i, w in zip(i0, f)])
    idx = [int(np.searchsorted(u, s[min(k, len(s) - 1)] - 1e-9)) for k in keep]
    return Path(Pn, Rn, dict(path.info, retimed=dict(v=v, a=a, T=T, L=float(s[-1])))), idx
