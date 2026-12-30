"""Strategy consistency: one candidate path family per task across scenes.

scripts/generate.py generates every pick episode with two path families and keeps the better-scoring one. With this
rule each task has a preferred family in ops/strategy_pref.json, and the preferred candidate is kept unless
  - it is not a valid run, or
  - it breaks the acceptance box on a criterion the best candidate keeps (not applied with "strict": true), or
  - its score exceeds the best candidate's by more than `tol`.
route_prefer does the same for the place planner's lateral route bow. The switch is per suite
(runtime/suite_options.SUITE_STRATEGY).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PREF_FILE = Path(__file__).resolve().parents[3] / "ops" / "strategy_pref.json"
BOX = dict(avg_cartesian_jerk=1.0, sparc=1.1, n_steps=1.1)   # jerk strictly below; SPARC / steps at most
from libero_cleaner.oracle.episode_oracle import MAX_STEPS    # the episode step budget (LG_MAX_STEPS, default 300)


@lru_cache(maxsize=None)
def preference_table() -> dict:
    return json.loads(PREF_FILE.read_text()) if PREF_FILE.exists() else {"tasks": {}}


def preferred(suite: str, task_name: str, key: str) -> str | None:
    """The task's preferred candidate value for the candidate key (None: no entry)."""
    t = preference_table()["tasks"].get(f"{suite}/{task_name}") or {}
    c = (t.get("candidates") or {}).get(key) or {}
    return c.get("preferred") if c.get("active", True) else None


def strict(suite: str, task_name: str, key: str) -> bool:
    """Is the task's preferred candidate family kept whenever valid (no per-run box exception; default False)?"""
    t = preference_table()["tasks"].get(f"{suite}/{task_name}") or {}
    c = (t.get("candidates") or {}).get(key) or {}
    return bool(c.get("active", True) and c.get("strict", False))


def task_options(suite: str, task_name: str, st: dict) -> dict:
    """Per-task execution options from the table: the task's route family ("straight" / "bow", pick_and_place
    CtrlParams.route_prefer) when the suite's strategy options switch route_prefer on."""
    if not st.get("route_prefer"):
        return {}
    r = (preference_table()["tasks"].get(f"{suite}/{task_name}") or {}).get("route") or {}
    return {"route_prefer": r["preferred"]} if r.get("preferred") and r.get("active", False) else {}


def box_violations(r: dict) -> set:
    """Acceptance-box criteria the run breaks (empty: inside the box)."""
    from .pace import task_ratios
    v = set()
    five = r.get("five") or {}
    if five.get("n_steps") is not None and five["n_steps"] > MAX_STEPS:
        v.add(f"steps>{MAX_STEPS}")
    ratios = r.get("five_ratio") or task_ratios(five, r.get("suite"), r.get("task")) or {}
    for k, lim in BOX.items():
        x = ratios.get(k)
        if x is None:
            continue
        if (k == "avg_cartesian_jerk" and x >= lim) or (k != "avg_cartesian_jerk" and x > lim):
            v.add(k)
    return v


def prefer(rows_ok: list, best, pref: str | None, score, tol: float | None = None, box: bool = True):
    """(chosen row, reason) among the valid rows (value, dir, result): the preferred family unless one of the rule's
    exceptions holds. `score(row)` is the selection score (lower is better). box False: no per-run box exception (strict)."""
    if pref is None:
        return best, None
    p = next((x for x in rows_ok if x[0] == pref), None)
    if p is None:
        return best, "preferred invalid"
    if p is best:
        return best, "preferred best"
    extra = box_violations(p[2]) - box_violations(best[2]) if box else set()
    if extra:
        return best, "preferred breaks box: " + ",".join(sorted(extra))
    if tol is not None and score(p) > (1.0 + tol) * score(best):
        return best, "preferred score > tol"
    return p, "preferred kept"
