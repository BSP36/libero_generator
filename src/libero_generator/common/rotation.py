"""Rotation helpers (matrices, axis-angle, quaternions xyzw as robosuite reports them, planar rotation)."""
from __future__ import annotations

import numpy as np

def rodrigues(v) -> np.ndarray:
    v = np.asarray(v, float); th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def quat_xyzw_to_mat(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def log_rot(R) -> np.ndarray:
    cos = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(cos)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-6:
        ax = np.sqrt(np.maximum(np.diag(R) + 1, 0) / 2); i = int(np.argmax(ax))
        for j in range(3):
            if j != i:
                ax[j] = (R[i, j] + R[j, i]) / (4 * ax[i])
        return ax / np.linalg.norm(ax) * th
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th)) * th


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot2(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
