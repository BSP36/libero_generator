"""Toppled-object rule of the generator's acceptance.

A target object that starts upright (its body z-axis within UPRIGHT_DEG of world z) and ends tilted by TOPPLE_DEG or
more is "toppled": result.json `upright` records it and, with LG_UPRIGHT_GATE=on, the episode gets the qc flag `toppled`
and is not accepted. Not judged: objects that start tilted, objects the policy lays down on purpose
(`PrimitivePolicy.upright_exempt`) and an object still held when the episode ends.

Pure numpy, read-only: it reads recorded quaternions, never the simulator.
"""
from __future__ import annotations

import os

import numpy as np

UPRIGHT_DEG = 10.0       # "starts upright": body z-axis within this of world z at the first step
TOPPLE_DEG = 45.0        # "toppled": final tilt at least this


def gate_enabled() -> bool:
    """Whether the toppled verdict gates acceptance, candidate choice, retries and qc: only with LG_UPRIGHT_GATE=on, which
    scripts/make_demos.py sets in its environment. Off by default: with the gate on, the selection of four-suite and
    LIBERO-90 runs changes (N-75 / N-80 / N-83 lay the book into the caddy compartment at > 45 deg). result.json `upright` is
    recorded either way."""
    return os.environ.get("LG_UPRIGHT_GATE", "off").lower() in ("on", "1", "true", "yes")


def tilt_deg(q, order: str = "wxyz") -> float:
    """Angle (deg) between the body z-axis of quaternion q and world z. order: "wxyz" (MuJoCo body_xquat, the episode npz
    object_quat) or "xyzw" (robosuite observations `<name>_quat`). R[2, 2] = 1 - 2 (x^2 + y^2) for a unit quaternion."""
    q = np.asarray(q, np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    x, y = (q[1], q[2]) if order == "wxyz" else (q[0], q[1])
    return float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))))


def check(names, q_first, q_last, order: str = "wxyz", upright_deg: float = UPRIGHT_DEG, topple_deg: float = TOPPLE_DEG,
          exempt: dict | None = None) -> dict:
    """The rule over the target objects `names` with their first / last quaternions (sequences aligned with names); `exempt`:
    {name: reason} of objects reoriented on purpose (not judged). Returns dict(ok, toppled=[names], objects={name: dict(start_deg,
    end_deg, judged[, exempt])}, reason (None when ok), limits)."""
    objs, top = {}, []
    exempt = exempt or {}
    for n, a, b in zip(names, q_first, q_last):
        t0, t1 = tilt_deg(a, order), tilt_deg(b, order)
        judged = t0 <= upright_deg and str(n) not in exempt
        objs[str(n)] = dict(start_deg=round(t0, 2), end_deg=round(t1, 2), judged=bool(judged), **({"exempt": exempt[str(n)]} if str(n) in exempt else {}))
        if judged and t1 >= topple_deg:
            top.append(str(n))
    reason = None
    if top:
        reason = "toppled: " + ", ".join(f"{n} {objs[n]['end_deg']:.1f} deg from upright (start {objs[n]['start_deg']:.1f} deg)" for n in top) + \
                 f" >= {topple_deg:g} deg"
    return dict(ok=not top, toppled=top, objects=objs, reason=reason, limits=dict(upright_deg=upright_deg, topple_deg=topple_deg))


def targets_of(env, obj_of_interest) -> list:
    """Movable objects of interest of an environment (objects_dict keys that are in :obj_of_interest), in objects_dict order."""
    e = env
    while not hasattr(e, "objects_dict") and hasattr(e, "env"):
        e = e.env
    ooi = set(obj_of_interest or ())
    return [n for n in getattr(e, "objects_dict", {}) if n in ooi]


def check_obs(obs_log, names, exempt: dict | None = None) -> dict:
    """The rule on a EpisodeOracle observation log (record_obs: [settled observation, post-step observations...]): first = the
    settled observation the policy sees first, last = the observation after the final step. Quaternions `<name>_quat` (xyzw).
    Names without an observation are skipped."""
    if not obs_log:
        return dict(ok=True, toppled=[], objects={}, reason=None, limits=dict(upright_deg=UPRIGHT_DEG, topple_deg=TOPPLE_DEG), skipped="no observations")
    first, last = obs_log[0], obs_log[-1]
    ns = [n for n in names if f"{n}_quat" in first and f"{n}_quat" in last]
    return check(ns, [first[f"{n}_quat"] for n in ns], [last[f"{n}_quat"] for n in ns], order="xyzw", exempt=exempt)


# ---------------------------------------------------------------- rest-axis tilt
# tilt_deg() measures the body z-axis. Several LIBERO meshes are modelled lying in their own frame and stood up by the init
# quaternion (libero_object's orange_juice, milk, ketchup, salad_dressing, ...: body z is horizontal, body y is vertical when the
# bottle stands on the table, start_deg = 90). For them tilt_deg() says nothing about standing: check() does not judge them (a
# bottle that falls over passes), and a `toppled_held` rule (end tilt_deg >= 45 for a held target) would reject every
# libero_object bottle standing on the table.
# rest_tilt_deg() measures the axis that is vertical in the first recorded step: the
# tilt of the object relative to the pose it rested in, whatever its mesh frame.

def _rot(q, order: str = "wxyz") -> np.ndarray:
    q = np.asarray(q, np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = (q[0], q[1], q[2], q[3]) if order == "wxyz" else (q[3], q[0], q[1], q[2])
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rest_tilt_deg(q_first, q, order: str = "wxyz") -> float:
    """Angle (deg) between world z and the object axis that was world z at q_first (u = R_first^T e_z; tilt = angle(R u, e_z)).
    0 when the object keeps its resting attitude (any yaw), 90 when it lies on its side, independent of the mesh frame."""
    u = _rot(q_first, order)[2]                    # R_first^T e_z = third row of R_first
    v = _rot(q, order) @ u
    return float(np.degrees(np.arccos(np.clip(v[2], -1.0, 1.0))))
