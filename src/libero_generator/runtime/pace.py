"""Episode pacing: an episode that is much shorter than its reference but jerkier than wanted is generated once more with a
lower acceleration limit.

An episode with steps ratio < steps_max and jerk ratio > jerk_target is re-generated with the acceleration limit scaled by

    f = clip(max((jerk_target / jerk_ratio)^(1 / jerk_exp), (steps_ratio / steps_max)^(1 / steps_exp)), f_min, 1)

The paced run is kept only when it is a valid demonstration. Applied by scripts/generate.py (--pace) to episodes whose
execution parameters have `pace` on (runtime/suite_options.py). `pace_ref`: "scene" = the ratios to the reference episode
of the same scene (needs LG_REFERENCE_DATASET); "task" = the ratios to the task's entry in ops/pace_reference.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PACE_PRIMITIVES = ("pick_and_place", "pick_and_drop")


@dataclass(frozen=True)
class PaceParams:
    jerk_target: float = 0.85     # wanted mean-jerk ratio to the reference
    steps_max: float = 0.6        # the paced episode's predicted steps ratio stays below this
    jerk_exp: float = 1.0         # mean jerk ~ a_max^jerk_exp
    steps_exp: float = 0.38       # steps ~ a_max^-steps_exp
    f_min: float = 0.3            # lowest acceleration scale
    f_skip: float = 0.95          # a scale above this is not worth a second run


TASK_PARAMS = PaceParams(jerk_target=0.6, steps_max=0.9)    # against the task reference (undiluted; pace_ref "task")
TASK_REFERENCE = Path(__file__).resolve().parents[3] / "ops" / "pace_reference.json"


@lru_cache(maxsize=None)
def task_reference() -> dict:
    """The frozen task-level pacing reference (ops/pace_reference.json, shipped as data)."""
    return json.loads(TASK_REFERENCE.read_text())


def task_ratios(five: dict | None, suite: str, task_name: str) -> dict | None:
    """Steps / mean-jerk ratios of a run's five components to its task's frozen reference (None: no entry, no metrics)."""
    if not five:
        return None
    ref = task_reference()["tasks"].get(f"{suite}/{task_name}")
    if ref is None:
        return None
    return {k: float(five[k]) / ref[k] for k in ("n_steps", "avg_cartesian_jerk") if five.get(k) is not None}


def pace_ratios(r: dict, mode: str) -> tuple[dict | None, PaceParams]:
    """(ratios, rule parameters) for a nominal run's result: the scene's five_ratio ("scene") or the task reference ("task")."""
    if mode == "task":
        return task_ratios(r.get("five"), r.get("suite"), r.get("task")), TASK_PARAMS
    if mode != "scene":
        raise ValueError(f"pace_ref {mode!r}: 'scene' or 'task'")
    return r.get("five_ratio"), PaceParams()


def pace_factor(ratios: dict | None, p: PaceParams = PaceParams()) -> float | None:
    """Acceleration scale for the paced run from the nominal run's five ratios (None: keep the nominal run)."""
    if not ratios:
        return None
    jr, sr = ratios.get("avg_cartesian_jerk"), ratios.get("n_steps")
    if jr is None or sr is None or not (jr > p.jerk_target) or not (sr < p.steps_max):
        return None
    f_j = (p.jerk_target / jr) ** (1.0 / p.jerk_exp)
    f_s = (sr / p.steps_max) ** (1.0 / p.steps_exp)
    f = min(1.0, max(f_j, f_s, p.f_min))
    return f if f <= p.f_skip else None


def applies(ctrl, primitive: str, mode: str = "auto") -> bool:
    """--pace auto: the primitive's `pace` option (runtime/suite_options.py: libero_90 only); on: any pick episode; off: never."""
    if mode == "off" or primitive not in PACE_PRIMITIVES:
        return False
    return mode == "on" or bool(getattr(ctrl, "pace", False))
