"""The remedy stage of the failure feedback loop (docs/failure_feedback.md): what ONE remedy
retry of a judged failure changes, as data. The batch driver is scripts/apply_remedies.py; nothing here builds an environment.

- margin presets (`--set` tokens; unknown keys are skipped by --set-lenient, so one preset serves every primitive);
- the speed scale of the D remedy (fields that limit the hand's speed);
- alternative chains for class C (a different TaskSpec for the same BDDL goal), keyed by the shape of the resolved spec, and the
  execution-order instruction of a chain that reorders the steps;
- the plan of a remedy for a verdict (class + judge remedy -> what to run);
- the ledgers (needs-skill, infeasible). Remedy episodes are accepted by scripts/make_demos.run_task like any other attempt.
"""
from __future__ import annotations

import csv
import datetime as dt
import re
from pathlib import Path

# Margin preset `tight`: carry 3 mm, hand 3 mm,
# floor_gap 2 mm. Acceptance is unchanged (the oracle's done / collision rule + the 1 mm non-target displacement of the export).
PRESETS = {
    "tight": (
        "carry_margin=0.003",          # insert: held object to every other body along the carry (default 8 mm)
        "hand_margin=0.003",           # insert: posed hand to the enclosure (default 6 mm)
        "floor_gap=0.002",             # insert: object bottom over the enclosure floor at the release (default 3 mm)
        "drawer_carry_margin=0.003",   # pick_and_place into a drawer: held object and hand to the drawer (default 10 mm)
        "pitch_held_margin=0.003",     # pitched insert: held object to the shelf (default 4 mm)
        "pitch_floor_gap=0.002",       # pitched insert: over the compartment floor (default 6 mm)
    ),
}

SPEED_FIELDS = {"v_max": 0.013, "v_app": 0.005, "w_max": 0.06}   # PlanParams defaults (common/params.py)


def speed_tokens(scale: float = 0.7, base: dict | None = None) -> list[str]:
    """--set tokens scaling the hand's speed limits (cruise, final approach, rotation) by `scale`; `base` = values already set by
    the configuration (e.g. a --set v_max=...), else the PlanParams defaults."""
    b = dict(SPEED_FIELDS, **(base or {}))
    return [f"{k}={round(scale * float(v), 6)}" for k, v in b.items()]


# ------------------------------------------------------------------------------------------------------------- alternative chains
def alt_tray_first(spec_args: dict):
    """Stack-into-container goal `(On top bottom) (In bottom region)` resolved as [stack top->bottom, carry bottom+nested top ->
    region]: the stack carry needs a stack grasp (planner.stack candidates; none for a bowl / ramekin stack, class C). The same
    final state is reached by [bottom -> region, top -> bottom] with two plain pick_and_place steps and no stack grasp.
    Returns the new sequence args or None when the spec does not have that shape."""
    st = spec_args.get("steps") or []
    if len(st) != 2:
        return None
    s0, s1 = st
    a0, a1 = s0.get("args") or {}, s1.get("args") or {}
    if not (s0.get("primitive") == s1.get("primitive") == "pick_and_place" and a1.get("nested")
            and a0.get("target") in tuple(a1["nested"]) and a0.get("dest") == a1.get("target")):
        return None
    bottom = dict(s1, args={k: v for k, v in a1.items() if k != "nested"})
    return {"steps": [bottom, dict(s0)]}


ALT_CHAINS = {"tray_first": alt_tray_first}

# An alternative chain that changes the order of the steps also changes the instruction to
# the execution order; the episode keeps the original text in meta.instruction_original. The BDDL (and its :language) is not edited.
_STACK_INTO = re.compile(r"^stack the (?P<top>.+?) on the (?P<bottom>.+?) and (?:place|put) them in the (?P<container>.+?)\s*$")
INSTRUCTION_NOTE = {"tray_first": "rewritten to the execution order of the tray_first chain"}


def tray_first_instruction(instruction: str) -> str | None:
    """'stack the <top> on the <bottom> and place / put them in the <container>' ->
    'put the <bottom> in the <container> and stack the <top> on it' (the order tray_first executes); None when the sentence
    does not have that shape (the caller must not run the chain with the original-order sentence)."""
    m = _STACK_INTO.match(instruction.strip())
    if m is None:
        return None
    return f"put the {m['bottom']} in the {m['container']} and stack the {m['top']} on it"


ALT_CHAIN_INSTRUCTION = {"tray_first": tray_first_instruction}


def chain_instruction(chain: str | None, instruction: str) -> tuple[str, dict]:
    """(instruction for meta / record, extra fields) of an episode run with `chain`. A chain listed in ALT_CHAIN_INSTRUCTION gets
    the execution-order text and {instruction_original, instruction_note}; any other chain (or None) keeps the instruction.
    Raises ValueError when the chain needs a rewrite and the sentence cannot be rewritten."""
    fn = ALT_CHAIN_INSTRUCTION.get(chain)
    if fn is None:
        return instruction, {}
    new = fn(instruction)
    if new is None:
        raise ValueError(f"{chain}: instruction not in the expected shape, cannot rewrite to the execution order: {instruction!r}")
    return new, dict(instruction_original=instruction, instruction_note=INSTRUCTION_NOTE[chain])


def alt_chain(spec) -> tuple[str, dict] | tuple[None, None]:
    """(name, new sequence args) of the first alternative chain that applies to a resolved TaskSpec, else (None, None)."""
    if getattr(spec, "primitive", None) != "sequence":
        return None, None
    for name, fn in ALT_CHAINS.items():
        a = fn(spec.args)
        if a is not None:
            return name, a
    return None, None


# --------------------------------------------------------------------------------------------------------------------- remedy plan
def plan(cls: str, judge_remedy: str | None, has_alt_chain: bool) -> dict:
    """What one remedy retry does for a verdict class (the remedy table of docs/failure_feedback.md):
    A -> no run, infeasible ledger; B -> same init, preset tight; C -> same init with the alternative chain if one applies, else no
    run and the needs-skill ledger; D -> the next initial state of the task's own list (tried before or not), speed 0.7x (the
    judge's D variant is recorded, the run is always the combined one: another init removes the same-init determinism, the slower
    hand addresses slip / drag); E -> no run."""
    if cls == "A":
        return dict(kind="ledger_infeasible", run=False)
    if cls == "B":
        return dict(kind="margin_tight", run=True, init="same", set=list(PRESETS["tight"]))
    if cls == "C":
        if has_alt_chain:
            return dict(kind="alt_chain", run=True, init="same")
        return dict(kind="ledger_needs_skill", run=False)
    if cls == "D":
        return dict(kind="other_init_speed_0.7", run=True, init="next", speed=0.7, judge_variant=judge_remedy)
    return dict(kind="human_review", run=False)


# ------------------------------------------------------------------------------------------------------------------------ ledgers
LEDGER_FIELDS = ("task_id", "bddl_stem", "episode", "class", "remedy", "reason", "evidence", "source", "date")


def ledger_append(path: Path, row: dict) -> bool:
    """Append one row to a ledger CSV (header written when the file is new or empty); a row already present (same task_id, bddl_stem, episode, class)
    is not repeated. Returns True when written."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0  # an empty file gets the header too
    if not new:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if all(r.get(k, "") == str(row.get(k, "")) for k in ("task_id", "bddl_stem", "episode", "class")):
                    return False
    row = dict(row); row.setdefault("date", dt.date.today().isoformat())
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})
    return True
