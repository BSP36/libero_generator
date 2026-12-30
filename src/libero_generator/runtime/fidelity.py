"""Evaluator-fidelity guard: the compiled physics model a demonstration is generated in must be the one the oracle's environment
compiles for the task.

The signature hashes every compiled array that affects the dynamics, plus the robot controller configuration and control
frequency; fixture placements are excluded (they are re-drawn at every reset). Every record is frozen at 20 Hz
(REFERENCE_CONTROL_FREQ). An environment built at another control rate (LG_CONTROL_FREQ; untested, scripts/make_demos.py warns)
is hashed as if it ran at 20 Hz, so that everything else is still compared with the record; its real rate is in `control_freq`. runtime.episode refuses to save a run whose
model differs from the frozen signature. Freeze new tasks with scripts/freeze_models.py.

Lookup order: ops/evaluator_models/<platform_key>.json (LIBERO tasks) -> the shipped
ops/evaluator_models/<platform_key>.derived.json (the tasks of examples/) -> the workspace record
<workspace>/evaluator_models/<platform_key>.derived.json (frozen at first use of a new BDDL, keyed by its file name) ->
the fallback record ops/evaluator_models.json.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .platform import platform_key

OPS = Path(__file__).resolve().parents[3] / "ops"
FROZEN = OPS / "evaluator_models.json"                   # fallback record, frozen on aarch64; read-only
PLATFORM_DIR = OPS / "evaluator_models"                  # <platform_key>.json, written by scripts/freeze_models.py
REFERENCE_CONTROL_FREQ = 20.0                            # the control rate of every frozen record
MODEL_ARRAYS = ("body_mass", "body_inertia", "body_ipos", "body_iquat", "geom_type", "geom_size", "geom_pos", "geom_quat",
                "geom_friction", "geom_solref", "geom_solimp", "geom_condim", "geom_contype", "geom_conaffinity", "geom_margin",
                "dof_damping", "dof_armature", "dof_frictionloss", "jnt_stiffness", "jnt_range", "actuator_gainprm",
                "actuator_biasprm", "actuator_ctrlrange", "actuator_gear")


def _plain(v):
    """Controller config without live objects (their repr carries memory addresses that change per reset)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0])) if _plain(x) is not None}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return np.round(v.astype(np.float64), 9).tolist() if v.dtype.kind in "biuf" else None
    if isinstance(v, (bool, int, float, str)) or v is None:
        return None if (isinstance(v, str) and " at 0x" in v) else v
    return None


def _raw(env):
    sim = env.sim
    return sim.model._model if hasattr(sim.model, "_model") else sim.model


def reference_view(sig: dict) -> dict:
    """The controller configuration and control rate of a signature as they are hashed and compared: at the reference rate.
    At 20 Hz (and for an environment without a rate) they are unchanged; at another rate `control_freq` and the controller's
    `policy_freq` are replaced by the reference rate."""
    ctrl, freq = sig.get("controller") or {}, sig.get("control_freq")
    if isinstance(freq, (int, float)) and freq == freq and freq != REFERENCE_CONTROL_FREQ:
        if ctrl.get("policy_freq") == freq:
            ctrl = dict(ctrl, policy_freq=int(REFERENCE_CONTROL_FREQ))
        freq = REFERENCE_CONTROL_FREQ
    return dict(controller=ctrl, control_freq=freq)


def model_signature(env) -> dict:
    """sha256 of the physics-relevant compiled arrays + controller config, and the masses per root body."""
    import mujoco
    m = _raw(env)
    h = hashlib.sha256()
    for name in MODEL_ARRAYS:
        a = np.ascontiguousarray(np.asarray(getattr(m, name)))
        h.update(name.encode()); h.update(str(a.shape).encode()); h.update(np.round(a.astype(np.float64), 9).tobytes())
    for name in ("timestep", "gravity", "impratio", "tolerance", "noslip_iterations", "iterations"):
        v = getattr(m.opt, name, None)
        h.update(f"opt.{name}={np.round(np.asarray(v, dtype=np.float64), 12).tolist() if v is not None else None}".encode())
    inner = getattr(env, "env", env)
    robot = inner.robots[0]
    ctrl = _plain(getattr(robot, "controller_config", None) or {})
    ctrl_s = json.dumps(ctrl, sort_keys=True)
    freq = float(getattr(inner, "control_freq", float("nan")))
    ref = reference_view(dict(controller=ctrl, control_freq=freq))
    h.update(json.dumps(ref["controller"], sort_keys=True).encode()); h.update(f"control_freq={ref['control_freq']}".encode())
    masses = {}
    for i in range(m.nbody):
        root = int(m.body_rootid[i]); rn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root) or ""
        if rn and not rn.startswith(("robot", "gripper", "mount", "world")):
            masses[rn] = round(masses.get(rn, 0.0) + float(m.body_mass[i]), 6)
    return dict(sha256=h.hexdigest(), control_freq=freq, controller=json.loads(ctrl_s) if ctrl_s else {}, masses_kg=masses,
                nbody=int(m.nbody), ngeom=int(m.ngeom), timestep=float(m.opt.timestep))


def platform_file(key: str | None = None) -> Path:
    return PLATFORM_DIR / f"{key or platform_key()}.json"


def derived_file(key: str | None = None) -> Path:
    """The shipped signatures of derived tasks on this platform (the tasks of examples/). Read-only: nothing writes it."""
    return PLATFORM_DIR / f"{key or platform_key()}.derived.json"


def workspace_dir() -> Path:
    """<workspace>/evaluator_models: the records written at run time ($LG_WORKSPACE, default <checkout>/workspace)."""
    return Path(os.environ.get("LG_WORKSPACE") or OPS.parent / "workspace") / "evaluator_models"


def workspace_file(key: str | None = None) -> Path:
    """Signatures of derived tasks frozen at run time on this platform; written only by scripts/freeze_models.py."""
    return workspace_dir() / f"{key or platform_key()}.derived.json"


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(OPS.parent))
    except ValueError:
        return str(p)


def _load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def frozen(key: str | None = None) -> dict:
    """All frozen signatures visible on this platform: the fallback record overlaid by the workspace record, the shipped derived
    file, then the platform file (the reverse of the lookup order)."""
    return {**_load(FROZEN), **_load(workspace_file(key)), **_load(derived_file(key)), **_load(platform_file(key))}


def lookup(task_name: str, key: str | None = None) -> tuple[dict | None, Path | None]:
    """(signature, file it came from): the platform file first, then the shipped derived-task file, then the workspace record,
    then the fallback record."""
    for p in (platform_file(key), derived_file(key), workspace_file(key), FROZEN):
        ref = _load(p).get(task_name)
        if ref is not None:
            return ref, p
    return None, None


def check(task_name: str, sig: dict, strict: bool = True, key: str | None = None) -> str:
    """'match'; with strict=True (generation) an unfrozen task or a mismatch raises, otherwise
    'unfrozen' / 'MISMATCH' is returned (diagnostics)."""
    key = key or platform_key()
    pf = platform_file(key)
    ref, src = lookup(task_name, key)
    freeze_cmd = f"`python scripts/freeze_models.py --suite <suite> --tasks {task_name}` (writes {_rel(pf)})"
    if ref is None:
        if strict:
            raise RuntimeError(f"{task_name}: no frozen evaluator-model signature for platform {key}; run {freeze_cmd} "
                               f"in the evaluator's environment first")
        return "unfrozen"
    if ref["sha256"] == sig["sha256"]:
        return "match"
    diff = {k: (ref["masses_kg"].get(k), v) for k, v in sig["masses_kg"].items() if ref["masses_kg"].get(k) != v}
    msg = (f"{task_name}: the compiled model differs from the evaluator's frozen signature in {_rel(src)} "
           f"({ref['sha256'][:12]} vs {sig['sha256'][:12]}; mass differences {diff}). Generation must run in the evaluator's "
           f"model (EpisodeOracle); see docs/troubleshooting.md, 'Model signatures'.")
    if src == workspace_file(key):
        msg += (f" The entry was frozen at run time from a BDDL file named {task_name}.bddl: if that file was edited since, or "
                f"another BDDL has the same file name, delete the entry `{task_name}` from {src} and run again.")
    elif src not in (pf, derived_file(key)):
        msg += (f" This platform ({key}) has no own entry: if the masses agree and this is a new machine, freeze it with "
                f"{freeze_cmd}; never freeze to hide a mass difference.")
    if strict:
        raise RuntimeError(msg)
    return "MISMATCH"
