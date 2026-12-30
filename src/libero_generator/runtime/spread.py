"""Scene spread for sampled initial states: distances between scenes, the distance
floor, and the greedy max-min (farthest-point) order in which scripts/sample_inits.py --rank maxmin settles its draws.

A scene is the xy of every movable object (K x 2, metres, the order of sample_inits.free_adr). The distance of two scenes
is the L-inf over all objects and both axes, in mm: two scenes are near-duplicates when every object lies within d of its
place in the other. Pure numpy; no simulator.
"""
from __future__ import annotations

import numpy as np


def dist_to(pool: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Distance (mm) of every scene of pool (N x K x 2) to the scene x (K x 2)."""
    if len(pool) == 0:
        return np.zeros(0)
    return np.abs(pool - x[None]).reshape(len(pool), -1).max(axis=1) * 1000


def nearest(pool: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Distance (mm) of every scene of pool to its nearest scene in others (inf when others is empty)."""
    out = np.full(len(pool), np.inf)
    for x in others:
        out = np.minimum(out, dist_to(pool, x))
    return out


def auto_floor(demos: np.ndarray, factor: float = 0.5) -> float:
    """The floor d_min (mm): factor x the median nearest-neighbour distance among the task's own demo scenes."""
    if len(demos) < 2:
        raise ValueError("auto floor needs at least two demo scenes")
    nn = [float(np.delete(dist_to(demos, x), i).min()) for i, x in enumerate(demos)]
    return factor * float(np.median(nn))


class MaxMin:
    """Lazy greedy max-min order over a pool of draws.

    Every draw keeps its distance to the nearest anchor (demo / excluded scene) or accepted draw. next() returns the
    remaining draw farthest from all of them, or None once even that one is closer than the floor. accept() makes a
    draw a neighbour of the rest; reject() drops it without changing anyone's distance, so the floor and the order are
    always taken against the anchors and the accepted draws only.
    """

    def __init__(self, pool: np.ndarray, anchors: np.ndarray, floor_mm: float):
        self.pool = np.asarray(pool, float)
        self.floor = float(floor_mm)
        self.anchor_nn = nearest(self.pool, np.asarray(anchors, float))
        self.nn = self.anchor_nn.copy()
        self.open = np.ones(len(self.pool), bool)
        self.kept: list[int] = []

    def next(self) -> int | None:
        if not self.open.any():
            return None
        d = np.where(self.open, self.nn, -np.inf)
        i = int(d.argmax())                               # ties: the lowest index, i.e. the earliest draw seed
        return i if d[i] >= self.floor else None

    def accept(self, i: int) -> None:
        self.open[i] = False
        self.kept.append(i)
        self.nn = np.minimum(self.nn, dist_to(self.pool, self.pool[i]))

    def reject(self, i: int) -> None:
        self.open[i] = False

    def blocked(self) -> int:
        """Open draws that the floor already rules out."""
        return int((self.open & (self.nn < self.floor)).sum())


def spacing(kept: np.ndarray, anchors: np.ndarray | None = None) -> np.ndarray:
    """Nearest-neighbour distance (mm) of every kept scene among the kept scenes (and the anchors, when given)."""
    kept = np.asarray(kept, float)
    out = np.array([float(np.delete(dist_to(kept, x), i).min()) if len(kept) > 1 else np.inf for i, x in enumerate(kept)])
    if anchors is not None and len(anchors):
        out = np.minimum(out, nearest(kept, np.asarray(anchors, float)))
    return out
