"""Quality components of an episode and relative comparisons between two episodes of the same scene.

Five quantities describe how good a valid demonstration is: time (step count), jerk, SPARC, trajectory (end-effector path
length) and rotation (end-effector rotation). Lower magnitude is better for all five. They are used for quality control and
for choosing between candidate plans, always after validity: a failed or colliding episode is not compared at all, so
smoothness is never bought with validity, and the five are improved together rather than one at the expense of another.

Absolute values depend on the scene, so comparisons are RELATIVE: the ratio new / reference per component for two episodes
of the same scene (< 1 = better) and the geometric mean of the five ratios. `proxy_score` folds them into one number with
equal weights (min(1, |ref| / |new|) per component, 0 for an invalid episode); it is a convenience for ranking variants,
with weights and normalisation chosen here.
"""
from __future__ import annotations

import numpy as np

# component -> episode quantity (lower magnitude is better for all five)
COMPONENTS = {"time": "n_steps", "jerk": "avg_cartesian_jerk", "sparc": "sparc", "trajectory": "cartesian_path_length",
              "rotation": "orientation_path_length"}


def components(m: dict) -> dict:
    """The five smoothness components of one episode (raw values) from trajectory.episode_metrics + steps + SPARC."""
    return {c: float(m[k]) for c, k in COMPONENTS.items() if k in m}


def ratios(new: dict, ref: dict) -> dict:
    """new / ref per raw metric (SPARC: both negative, so < 1 = smoother) and the geometric mean of the five components."""
    r = {k: new[k] / ref[k] for k in new if k in ref and ref[k]}
    g = [r[k] for k in COMPONENTS.values() if r.get(k, 0) > 0]
    r["geo_mean"] = float(np.exp(np.mean(np.log(g)))) if g else float("nan")
    return r


def proxy_score(success: bool, collided: bool, new: dict, ref: dict, weights: dict | None = None) -> float:
    """success (1 - collision) sum_c w_c min(1, |ref_c| / |new_c|), equal weights by default.
    For ranking variants only: the weights and the normalisation are choices of this module."""
    if not success or collided:
        return 0.0
    w = weights or {c: 1.0 / len(COMPONENTS) for c in COMPONENTS}
    s = 0.0
    for c, k in COMPONENTS.items():
        if k in new and k in ref and new[k]:
            s += w.get(c, 0.0) * min(1.0, abs(ref[k]) / abs(new[k]))
    return float(s)
