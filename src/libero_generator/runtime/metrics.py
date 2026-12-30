"""Per-episode metrics of a generated run, computed with the metric functions of trajectory.py and score.py
(libero_generator.metrics)."""
from __future__ import annotations

import numpy as np

from .. import metrics as M

FIVE = tuple(M.COMPONENTS.values())                              # n_steps, avg_cartesian_jerk, sparc, cartesian_path_length, orientation_path_length
JOINT = ("joint_path_length", "avg_joint_jerk")                  # not among the five components; recorded for comparisons


def official(run: dict) -> dict:
    """Every metric of one EpisodeOracle.run result, plus SPARC and the step count:
    the 7 trajectory metrics on the post-step observation logs, SPARC on the EE path, n_steps, and the
    episode gates (done, collided, success, max displacement)."""
    n = int(run["total_steps"]); ee = np.asarray(run["ee_positions"])[:n]
    m = M.episode_metrics(ee, np.asarray(run["joint_positions"])[:n], np.asarray(run["ee_orientations"])[:n], n) or {}
    m["sparc"] = float(M.compute_sparc(ee)) if n >= 4 else float("nan")
    m["n_steps"] = n
    collided = M.collision(run.get("object_max_disp", {}))
    return dict(metrics={k: float(v) for k, v in m.items()}, done=bool(run["done"]), collided=collided,
                oracle_agrees=(collided == bool(run["collided"]) and M.success(run["done"], collided) == bool(run["success"])),
                success=M.success(run["done"], collided), max_disp_mm=round(1000 * float(run.get("max_disp_m", 0.0)), 3))


def five(run: dict) -> dict:
    """The five smoothness components (+ joint path / jerk) of a run."""
    m = official(run)["metrics"]
    return {k: float(m[k]) for k in FIVE + JOINT if k in m}


def ratios(new: dict, ref: dict) -> dict:
    """new / reference per metric and the geometric mean of the five components (< 1 = better)."""
    return M.ratios(new, ref)


def approach_stats(p: np.ndarray, grip: np.ndarray) -> dict:
    """Steps / path / mean jerk up to the first close command (p = post-step site path incl. the start)."""
    idx = np.where(grip > 0)[0]; n = int(idx[0]) if len(idx) else len(grip)
    seg = p[: n + 1]
    path = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
    dt = 0.05; j = np.diff(seg, n=3, axis=0) / dt ** 3 if len(seg) > 3 else np.zeros((1, 3))
    return dict(close_step=n, path_m=path, mean_jerk=float(np.linalg.norm(j, axis=1).mean()))
