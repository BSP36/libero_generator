"""Save / load the fixture draw of an oracle episode in a form `EpisodeOracle.run(fixture_poses=...)`
accepts, so that any verdict can be reproduced from disk.

    poses = {body_name: (pos (3,), quat (4,))}
"""
from __future__ import annotations
from pathlib import Path
import numpy as np


def save_fixture_poses(path: Path, poses: dict) -> None:
    arrays = {}
    for name, (pos, quat) in poses.items():
        arrays[f"{name}__pos"] = np.asarray(pos, np.float64)
        arrays[f"{name}__quat"] = np.asarray(quat, np.float64)
    np.savez(path, **arrays)


def load_fixture_poses(path: Path) -> dict:
    z = np.load(path)
    names = sorted({k[: -len("__pos")] for k in z.files if k.endswith("__pos")})
    if not names:
        raise ValueError(f"{path}: not a fixture file written by save_fixture_poses")
    return {n: (np.asarray(z[f"{n}__pos"], np.float64), np.asarray(z[f"{n}__quat"], np.float64)) for n in names}


def fixture_delta_m(a: dict, b: dict) -> float:
    """Largest position difference (m) of any fixture between two draws (0.0 = same scene)."""
    return max((float(np.max(np.abs(a[n][0] - b[n][0]))) for n in a if n in b), default=0.0)
