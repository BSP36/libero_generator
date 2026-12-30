"""Evaluation metrics, ported line by line from a public evaluation kit for LIBERO-plus (numpy only).

This file is a port of code from that kit, which states no licence; it is not covered by this repository's
Apache-2.0 licence.

Conventions of the kit:
- trajectories are the observations after each env.step, counted from the first policy action after 10 zero-action
  settle steps;
- dt is fixed at 0.05 s (20 Hz);
- episodes with fewer than 4 steps get no trajectory metrics;
- collision: an object that is not an object of interest moved more than 0.001 m (L1, xyz) from its pose after the
  settle steps; success = goal reached and not collided.
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.05
COLLISION_THRESHOLD_M = 0.001
MIN_STEPS = 4
EPISODE_METRICS = ("cartesian_path_length", "joint_path_length", "orientation_path_length",
                   "avg_cartesian_jerk", "rms_cartesian_jerk", "avg_joint_jerk", "rms_joint_jerk")


def compute_jerk(positions: np.ndarray, dt: float = DT) -> tuple[float, float]:
    """Scorer._compute_jerk: (mean, rms) of the jerk norm by third finite differences."""
    vel = np.diff(positions, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    jerk_norms = np.linalg.norm(jerk, axis=1)
    avg_jerk = float(np.mean(jerk_norms))
    rms_jerk = float(math.sqrt(np.mean(jerk_norms ** 2)))
    return avg_jerk, rms_jerk


def orientation_path_length(quats: np.ndarray) -> float:
    """Scorer._orientation_path_length: sum of 2 acos(|q_i . q_i+1|) (rad), sign-invariant."""
    total = 0.0
    for i in range(len(quats) - 1):
        dot = np.clip(np.abs(np.dot(quats[i], quats[i + 1])), 0.0, 1.0)
        total += 2.0 * math.acos(dot)
    return total


def episode_metrics(ee_positions, joint_positions, ee_orientations, total_steps: int, dt: float = DT) -> dict | None:
    """Scorer._compute_episode_metrics (None below 4 steps). Inputs are the post-step observation logs."""
    n = total_steps
    if n < MIN_STEPS:
        return None
    metrics: dict[str, float] = {}
    if ee_positions is not None and len(ee_positions):
        ee = np.array(ee_positions)
        metrics["cartesian_path_length"] = float(np.sum(np.linalg.norm(np.diff(ee, axis=0), axis=1)))
    if joint_positions is not None and len(joint_positions):
        jp = np.array(joint_positions)
        metrics["joint_path_length"] = float(np.sum(np.linalg.norm(np.diff(jp, axis=0), axis=1)))
    if ee_orientations is not None and len(ee_orientations):
        metrics["orientation_path_length"] = float(orientation_path_length(np.array(ee_orientations)))
    if ee_positions is not None and len(ee_positions) >= 4:
        avg_j, rms_j = compute_jerk(np.array(ee_positions), dt)
        metrics["avg_cartesian_jerk"] = avg_j
        metrics["rms_cartesian_jerk"] = rms_j
    if joint_positions is not None and len(joint_positions) >= 4:
        avg_j, rms_j = compute_jerk(np.array(joint_positions), dt)
        metrics["avg_joint_jerk"] = avg_j
        metrics["rms_joint_jerk"] = rms_j
    return metrics


def compute_sparc(eef_pos_seq: np.ndarray, dt: float = DT, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05,
                  min_speed: float = 1e-6) -> float:
    """total_score.compute_sparc: spectral arc length of the EE speed (negative; closer to 0 = smoother)."""
    if len(eef_pos_seq) < 2:
        return float("nan")
    velocity = np.gradient(eef_pos_seq, dt, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    if np.max(np.abs(speed)) < min_speed:
        return float("nan")
    n = len(speed)
    nfft = int(2 ** np.ceil(np.log2(n)) * padlevel)
    fft_mag = np.abs(np.fft.rfft(speed, n=nfft))
    freq = np.fft.rfftfreq(nfft, d=dt)
    mag_max = fft_mag.max()
    if mag_max == 0.0:
        return float("nan")
    magnitude = fft_mag / mag_max
    above_th = np.where(magnitude >= amp_th)[0]
    if len(above_th) == 0:
        return 0.0
    fc_adaptive = min(float(freq[above_th[-1]]), fc)
    freq_mask = freq <= fc_adaptive
    if np.sum(freq_mask) < 2:
        return 0.0
    freq_sel = freq[freq_mask]
    mag_sel = magnitude[freq_mask]
    d_freq = np.diff(freq_sel)
    d_mag = np.diff(mag_sel)
    return -float(np.sum(np.sqrt((d_freq / fc_adaptive) ** 2 + d_mag ** 2)))


def collision(object_max_disp_m: dict, threshold_m: float = COLLISION_THRESHOLD_M) -> bool:
    """The episode loop's verdict from the per-object max L1 displacement of non-interest objects."""
    return any(d > threshold_m for d in object_max_disp_m.values())


def success(done: bool, collided: bool) -> bool:
    return bool(done) and not collided


def task_summary(episodes: list[dict]) -> dict:
    """Scorer.score_task over episode dicts {success, total_steps, ee_positions, joint_positions, ee_orientations}:
    success rate, mean steps of the SUCCESSFUL episodes, and the mean of every trajectory metric over all
    episodes with >= 4 steps (successful or not)."""
    n = len(episodes)
    ok = [e for e in episodes if e["success"]]
    out = dict(success_rate=(len(ok) / n if n else 0.0), avg_steps_to_success=(sum(e["total_steps"] for e in ok) / len(ok) if ok else 0.0))
    ms = [m for m in (episode_metrics(e.get("ee_positions"), e.get("joint_positions"), e.get("ee_orientations"), e["total_steps"]) for e in episodes) if m]
    if ms:
        for k in ms[0]:
            vals = [m[k] for m in ms if k in m]
            out[k] = float(np.mean(vals))
    return out
