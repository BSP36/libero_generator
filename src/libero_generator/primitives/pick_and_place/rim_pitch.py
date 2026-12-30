"""Rim grasp pitched to the wall's flare.

A bowl's wall flares outward (the akita black bowl's upper wall slabs lean 14.7 deg). Pads closed square to the
vertical touch it only on their edges (one pad low, the other high); the couple turns the bowl about the rim
tangent until the gripped wall stands vertical, and the bowl tilts ~16 deg, snapping over at the top of the lift.
Pitching the hand about the rim tangent
(its top leaning away from the object's centre) puts the pads closer to parallel with the wall.
The pitch is applied progressively over the approach (min-jerk in the plan's
progress); the open outer finger then dips toward the support, so the pitched
approach is checked in 3-D (common.posed: every other body, and the finger points above the support) and the
pitch is lowered until it passes."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common.rotation import rodrigues, wrap
from ...common.timing import mj


def wall_flare(B, centre, u, top: float, band: float = 0.012, half_angle: float = 20.0) -> float | None:
    """Outward lean (rad, positive = wider at the top) of the rim's wall slabs within `half_angle` of the radial
    direction u: each slab's thinnest axis is its wall normal. None when no wall slab is found."""
    out = []
    for i in range(len(B.geoms)):
        P = B.corners[8 * i: 8 * i + 8]
        if P[:, 2].max() < top - band:
            continue
        c = P.mean(0)
        if abs(wrap(np.arctan2(c[1] - centre[1], c[0] - centre[0]) - np.arctan2(u[1], u[0]))) > np.radians(half_angle):
            continue
        E = [P[4] - P[0], P[2] - P[0], P[1] - P[0]]
        n = E[int(np.argmin([np.linalg.norm(e) for e in E]))]; n = n / max(np.linalg.norm(n), 1e-9)
        if float(n[:2] @ u) < 0:
            n = -n                                                     # outward normal
        if float(np.linalg.norm(n[:2])) < 0.5:
            continue                                                   # a floor slab, not a wall
        out.append(float(-np.arcsin(np.clip(n[2], -1.0, 1.0))))       # outward flare: the outward normal points down
    return float(np.median(out)) if out else None


def pitched(R, u, pitch: float):
    """Orientation sequence R (T+1, 3, 3) turned progressively (min-jerk in the step index) by `pitch` (rad) about the
    horizontal axis z x u: the hand's top leans toward +u (away from the object's centre for a radial u)."""
    a = np.cross([0.0, 0.0, 1.0], np.r_[np.asarray(u, float)[:2], 0.0]); a = a / np.linalg.norm(a)
    s = mj(np.arange(len(R)) / max(len(R) - 1, 1))
    return np.stack([rodrigues(a * pitch * x) @ Rk for x, Rk in zip(s, R)])


def _gaps(T: int, gap_open: float, width: float, profile, rate: float) -> np.ndarray:
    """Pad gap per approach step: open until the close command (fired steps_to_close(open - width) before the arrival, as
    the policy's close trigger does), then shrinking by the measured closing profile, never below the contact width."""
    from ...common.gripper import steps_to_close
    t_c = T - steps_to_close(max(0.0, gap_open - width), profile, rate)
    prof = np.asarray(profile)
    j = np.arange(T + 1) - t_c
    travel = np.where(j <= 0, 0.0, np.where(j <= len(prof) - 1, np.interp(j, np.arange(len(prof)), prof), prof[-1] + rate * (j - len(prof) + 1)))
    return np.maximum(gap_open - travel, width)


def _finger_points(boxes, gap: float, spacing: float = 0.008):
    """Points of the two fingers (snapshot frame, site origin) at pad gap `gap`: a slab on each side of the site plane."""
    from ...common.scene import Q_OPEN
    u = np.r_[boxes.finger_axis[:2], 0.0]; w = np.array([-u[1], u[0], 0.0]); z = np.array([0.0, 0.0, 1.0])
    open_extra = max(0.0, Q_OPEN - boxes.finger_q)
    out = []
    for q in boxes.gripper:
        if not q.finger:
            continue
        th = max(0.004, q.eu - open_extra - 0.5 * boxes.pad_gap)
        for sgn in (1.0, -1.0):
            a, b_, c = np.meshgrid(np.linspace(0.5 * gap, 0.5 * gap + th, 3), np.linspace(-q.ew, q.ew, max(2, int(np.ceil(2 * q.ew / spacing)) + 1)),
                                   np.linspace(q.z_lo, q.z_hi, max(2, int(np.ceil((q.z_hi - q.z_lo) / spacing)) + 1)), indexing="ij")
            out.append(sgn * a.reshape(-1, 1) * u + b_.reshape(-1, 1) * w + c.reshape(-1, 1) * z)
    return np.vstack(out)


def check(P, Rs, R0, boxes, target: str, gaps):
    """(3-D clearance of the gripper to every body but the target, lowest gripper point above the support, binding) along
    the approach P, Rs with the pad gap per step `gaps` (common.posed boxes; the hand from the planning scene `boxes`)."""
    hand = np.vstack([p for name, p in posed.part_points(boxes) if not any(q.name == name and q.finger for q in boxes.gripper)])
    obs = posed.obstacles(boxes, skip={target})
    best, low, where = np.inf, np.inf, None
    for k in range(len(P)):
        pts = np.vstack([hand, _finger_points(boxes, float(gaps[k]))])
        W = P[k] + pts @ (Rs[k] @ R0.T).T
        d, j = posed.clearance(W, obs)
        if d < best:
            best, where = d, (k, obs[3][j] if j >= 0 else "")
        low = min(low, float(W[:, 2].min()))
    return float(best), float(low - boxes.support_z), where


def choose(plan, boxes, target: str, R0, flare: float, frac: float, max_deg: float, step_deg: float,
           min_clear: float, min_floor: float, gaps, arm=None, arm_margin: float = 0.0):
    """(orientation sequence, pitch in deg, record): the largest pitch <= min(frac x flare, max_deg) on a step_deg grid whose
    pitched approach keeps the 3-D clearance >= min(min_clear, the unpitched approach's) and the gripper >= min(min_floor,
    the unpitched approach's) above the support; `gaps` = pad gap per approach step (_gaps). `arm(p, R) -> (distance, binding)`:
    the arm's links above the hand (common.arm) at the grasp, kept >= min(arm_margin, the unpitched grasp's): the pitch swings the
    wrist 15-29 cm above the site sideways."""
    u = plan.grasp.finger_axis[:2]
    c0, f0, _ = check(plan.p, plan.R, R0, boxes, target, gaps)
    rec = dict(flare_deg=round(float(np.degrees(flare)), 1), clear0_mm=round(1000 * c0, 1), floor0_mm=round(1000 * f0, 1))
    a0 = arm(plan.p[-1], plan.R[-1])[0] if arm is not None else np.inf
    if arm is not None:
        rec["arm0_mm"] = round(1000 * a0, 1)
    top = min(float(np.degrees(flare)) * frac, max_deg)
    for deg in np.arange(np.floor(top / step_deg) * step_deg, 0.5 * step_deg, -step_deg):
        Rs = pitched(plan.R, u, np.radians(deg))
        c, f, where = check(plan.p, Rs, R0, boxes, target, gaps)
        if arm is not None and c >= min(min_clear, c0) - 1e-6 and f >= min(min_floor, f0) - 1e-6:
            a, aw = arm(plan.p[-1], Rs[-1])
            if a < min(arm_margin, a0) - 1e-6:
                rec.setdefault("rejected", []).append(dict(deg=float(deg), arm_mm=round(1000 * a, 1), binding=(aw[1] if aw else "")))
                continue
            rec["arm_mm"] = round(1000 * a, 1)
        if c >= min(min_clear, c0) - 1e-6 and f >= min(min_floor, f0) - 1e-6:
            rec.update(pitch_deg=float(deg), clear_mm=round(1000 * c, 1), floor_mm=round(1000 * f, 1))
            return Rs, float(deg), rec
        rec.setdefault("rejected", []).append(dict(deg=float(deg), clear_mm=round(1000 * c, 1), floor_mm=round(1000 * f, 1),
                                                   binding=(str(where[1]) if where else "")))
    rec["pitch_deg"] = 0.0
    return plan.R, 0.0, rec
