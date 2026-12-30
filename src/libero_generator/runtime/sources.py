"""Scene sources: where the initial state of a generated episode comes from.

DatasetScene: the scene of one episode: its init_state and pinned fixture poses (a scene shipped in ops/scenes, a
sampled layout, or an episode of the optional reference dataset), the task's BDDL and, when one is available, a
reference action sequence the generated demonstration is compared with.
Paths are inside the simulation container (workspace mounted at /work).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
WS = Path(os.environ.get("LG_WORKSPACE", "/work"))                       # workspace ($LG_WORKSPACE; default /work, the container's mount)
BUILD = Path(os.environ.get("LG_REFERENCE_DATASET", WS / "datasets/reference"))   # optional reference dataset (not shipped)
LIBERO_ROOT = Path(os.environ.get("LG_LIBERO_ROOT", "/workspace/LIBERO-plus/libero/libero"))
SCENES = REPO / "ops/scenes"                # shipped scenes: <episode_id>.npz (init_state, fixture poses, suite, task_name, demo)
TASKS_CSV = REPO / "ops/libero_tasks.csv"   # task_id,suite,task_name of the LIBERO tasks (S-01, G-04, L-10, O-03, N-12, ...)
REFERENCE_ACTIONS = tuple(Path(p) for p in os.environ.get("LG_REFERENCE_ACTIONS", "").split(os.pathsep) if p)   # optional: <root>/<episode_id>.npy
# An optional reference dataset can supply reference action sequences for comparison (one <episode_id>.npy each): for the
# suites in EXPORTED_REFERENCE_SUITES from EXPORTED_ACTIONS (checked against provenance action_sha256_exported), for the
# other suites from the REFERENCE_ACTIONS roots.
EXPORTED_ACTIONS = Path(os.environ.get("LG_EXPORTED_ACTIONS", WS / "reference_actions"))
EXPORTED_REFERENCE_SUITES = ("libero_90",)
LIBERO_HDF5 = Path(os.environ.get("LG_LIBERO_HDF5", WS / "datasets/libero"))   # LIBERO demonstration files: <suite>/<task>_demo.hdf5


class ReferenceDataError(LookupError):
    """The optional reference dataset is present but lacks what an episode needs; the message names the file and the entry."""


@dataclass
class DatasetScene:
    episode_id: str
    suite: str
    task_name: str
    demo: str
    init_state: np.ndarray
    fixture_poses: dict
    bddl_path: Path
    reference_actions: np.ndarray | None        # reference sequence of the same scene (comparison only)

    @property
    def bddl_text(self) -> str:
        return self.bddl_path.read_text()


def _provenance(eid: str) -> dict:
    src = BUILD / "meta/provenance.csv"
    with open(src) as f:
        for r in csv.DictReader(f):
            if r["episode_id"] == eid:
                return r
    raise ReferenceDataError(f"{src}: no row with episode_id {eid} (the reference dataset given by LG_REFERENCE_DATASET does not "
                             f"cover this episode; unset the variable to run without a reference)")


def _exported_actions(eid: str, sha16: str, n: int) -> np.ndarray:
    import hashlib
    src = EXPORTED_ACTIONS / f"{eid}.npy"
    if not src.exists():
        raise ReferenceDataError(f"{src}: the exported action sequence of episode {eid} is missing (the directory given by "
                                 f"LG_EXPORTED_ACTIONS does not cover this episode; unset LG_REFERENCE_DATASET to run without a reference)")
    a = np.load(src).astype(np.float32)
    if len(a) != n or hashlib.sha256(a.tobytes()).hexdigest()[:16] != sha16:
        raise ValueError(f"{src}: not the reference dataset's exported sequence (length / action_sha256_exported)")
    return a


def _reference_actions(eid: str, n: int) -> np.ndarray | None:
    for root in REFERENCE_ACTIONS:
        src = root / f"{eid}.npy"
        if src.exists():
            return np.load(src).astype(np.float32)[:n]
    return None


SAMPLED = Path(os.environ.get("LG_INITS", WS / "inits"))   # sampled initial states: <set>/<task_id>/<draw_seed>.npz (scripts/sample_inits.py); LG_INITS overrides


def task_of(task_id: str) -> tuple[str, str]:
    """(suite, task_name) of a LIBERO task id (S-01, G-04, L-10, O-03, N-12, ...), from ops/libero_tasks.csv."""
    with open(TASKS_CSV) as f:
        for r in csv.DictReader(f):
            if r["task_id"] == task_id:
                return r["suite"], r["task_name"]
    raise KeyError(task_id)


def shipped_scene(eid: str) -> DatasetScene | None:
    """A scene shipped with the repository (ops/scenes/<episode_id>.npz), or None. The reference sequence is attached only
    when the optional reference data is present (comparison only)."""
    p = SCENES / f"{eid}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    fx = {str(n): (np.asarray(q0, np.float64), np.asarray(q1, np.float64)) for n, q0, q1 in zip(z["fixture_names"], z["fixture_pos"], z["fixture_quat"])}
    suite, task = str(z["suite"]), str(z["task_name"])
    ref = None
    if (BUILD / "meta/provenance.csv").exists():
        r = _provenance(eid)
        ref = (_exported_actions(eid, r["action_sha256_exported"], int(r["n_frames"])) if suite in EXPORTED_REFERENCE_SUITES
               else _reference_actions(eid, int(r["n_frames"])))
    return DatasetScene(eid, suite, task, str(z["demo"]), np.asarray(z["init_state"], np.float64), fx,
                        LIBERO_ROOT / "bddl_files" / suite / f"{task}.bddl", ref)


def sampled_scene(eid: str) -> DatasetScene:
    """A scene drawn by the environment's own env.reset() from a draw seed of its own (not a dataset / LIBERO demo initial state):
    episode id R<set>-<task_id>-<draw_seed>, e.g. R1-S-01-100042, loaded from SAMPLED/<set>/<task_id>/<draw_seed>.npz.
    No reference demonstration exists for it (reference_actions None: no reference comparison)."""
    head, tid1, tid2, seed = eid.split("-")
    task_id = f"{tid1}-{tid2}"
    z = np.load(SAMPLED / head[1:] / task_id / f"{seed}.npz", allow_pickle=False)
    names = [str(n) for n in z["fixture_names"]]
    fx = {n: (np.asarray(p, float), np.asarray(q, float)) for n, p, q in zip(names, z["fixture_pos"], z["fixture_quat"])}
    suite, task = str(z["suite"]), str(z["task_name"])
    bddl_dir = Path(suite) if Path(suite).is_absolute() else LIBERO_ROOT / "bddl_files" / suite   # absolute suite = custom BDDL dir
    return DatasetScene(eid, suite, task, f"sampled:{seed}", np.asarray(z["init_state"], np.float64), fx, bddl_dir / f"{task}.bddl", None)


def scene(eid: str) -> DatasetScene:
    """The scene of an episode id: a sampled scene (R<set>-...) or a shipped dataset episode."""
    return sampled_scene(eid) if eid.startswith("R") else dataset_scene(eid)


def dataset_scene(eid: str) -> DatasetScene:
    sc = shipped_scene(eid)
    if sc is not None:
        return sc
    if not (BUILD / "meta/provenance.csv").exists():
        raise FileNotFoundError(f"{eid}: not a shipped scene (ops/scenes) and no reference dataset at {BUILD} (LG_REFERENCE_DATASET)")
    import h5py
    from libero_cleaner.oracle.fixtures import load_fixture_poses
    r = _provenance(eid)
    with h5py.File(LIBERO_HDF5 / r["suite"] / f"{r['task_name']}_demo.hdf5", "r") as f:
        init = np.asarray(f["data"][r["demo"]].attrs["init_state"], np.float64)
    return DatasetScene(eid, r["suite"], r["task_name"], r["demo"], init, load_fixture_poses(BUILD / r["fixture_file"]),
                        LIBERO_ROOT / "bddl_files" / r["suite"] / f"{r['task_name']}.bddl",
                        (_exported_actions(eid, r["action_sha256_exported"], int(r["n_frames"])) if r["suite"] in EXPORTED_REFERENCE_SUITES
                         else _reference_actions(eid, int(r["n_frames"]))))
