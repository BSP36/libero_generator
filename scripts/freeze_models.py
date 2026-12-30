"""Freeze the evaluator's compiled-model signature of tasks for this platform. Runs inside the simulation environment.

    python scripts/freeze_models.py --suite libero_object [--tasks task_a task_b ...] [--check]
    python scripts/freeze_models.py --suite /abs/dir/with/bddls --tasks my_task     # custom BDDL dir

A LIBERO suite is written to ops/evaluator_models/<platform_key>.json; any other suite goes to the workspace record
<workspace>/evaluator_models/<platform_key>.derived.json. The signature is taken from EpisodeOracle after two resets with
different fixture draws, which must agree. --check only compares (docs/troubleshooting.md, "Model signatures").
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SKIP = ("_view_", "_add_", "_level", "_light", "_noise", "_language", "_table", "_tb_", " copy")
LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")


def default_tasks(suite: str, root: Path) -> list:
    """The tasks frozen without --tasks. A LIBERO suite given by name: its tasks in ops/libero_tasks.csv (the directory also
    holds the perturbed variants of LIBERO-plus, and a name filter would drop the task `..._from_table_center_...`). Any other
    directory: every BDDL whose name does not mark a perturbed variant."""
    if suite in LIBERO_SUITES:
        import csv
        with open(Path(__file__).resolve().parents[1] / "ops" / "libero_tasks.csv", newline="") as f:
            return sorted(r["task_name"] for r in csv.DictReader(f) if r["suite"] == suite)
    return sorted(p.stem for p in root.glob("*.bddl") if not any(s in p.stem for s in SKIP))


def is_libero_suite(suite: str, libero_root) -> bool:
    """True for the five LIBERO suites, by name or as the absolute path of their bddl_files dir (resolved)."""
    if not Path(suite).is_absolute():
        return suite in LIBERO_SUITES
    r = Path(suite).resolve()
    return any(r == (Path(libero_root) / "bddl_files" / s).resolve() for s in LIBERO_SUITES)


def target_file(suite: str, libero_root, key: str | None = None) -> Path:
    """The record file a freeze of `suite` writes: the platform file for a LIBERO suite, the workspace record of derived tasks
    otherwise."""
    from libero_generator.runtime.fidelity import platform_file, workspace_file
    return platform_file(key) if is_libero_suite(suite, libero_root) else workspace_file(key)


def write_entry(out: Path, task: str, entry: dict):
    """Add / replace one entry: re-read under the file's lock (freeze_derived writes the workspace record concurrently), atomic replace."""
    import fcntl
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        data = json.loads(out.read_text()) if out.exists() else {}
        data[task] = entry
        tmp = out.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(data, indent=1, sort_keys=True)); os.replace(tmp, out)
        fcntl.flock(lk, fcntl.LOCK_UN)


def main():
    from libero_cleaner.oracle import EpisodeOracle, assert_frozen, frozen_record
    from libero_cleaner.oracle.episode_oracle import LIBERO_ROOT
    from libero_generator.runtime.fidelity import check, model_signature
    from libero_generator.runtime.platform import platform_key, platform_record
    ap = argparse.ArgumentParser(description="Freeze the evaluator's compiled-model signature of tasks for this platform, or with "
                                             "--check compare it with the frozen records.")
    ap.add_argument("--suite", required=True, help="a LIBERO suite name (libero_spatial, libero_object, libero_goal, libero_10, "
                    "libero_90), or the absolute path of a directory of BDDL files")
    ap.add_argument("--tasks", nargs="*", help="task names (BDDL file names without .bddl; default: every task of the suite)")
    ap.add_argument("--check", action="store_true", help="compare only: write nothing")
    a = ap.parse_args()
    assert_frozen()
    key, prec = platform_key(), platform_record()
    out = target_file(a.suite, LIBERO_ROOT, key)
    root = Path(a.suite) if Path(a.suite).is_absolute() else LIBERO_ROOT / "bddl_files" / a.suite
    tasks = a.tasks or default_tasks(a.suite, root)
    print(f"platform {key} -> {out}", flush=True)
    for t in tasks:
        o = EpisodeOracle(a.suite, t)
        try:
            o.env.reset(); s1 = model_signature(o.env)
            o.env.reset(); s2 = model_signature(o.env)
        finally:
            o.close()
        if s1["sha256"] != s2["sha256"]:
            print(t, "UNSTABLE across resets - not frozen", flush=True); continue
        if a.check:
            print(t, check(t, s1, strict=False, key=key), flush=True); continue
        s1.update(suite=a.suite, oracle_version=frozen_record()["version"], platform=prec)
        print(t, s1["sha256"][:12], {k: v for k, v in list(s1["masses_kg"].items())[:4]}, flush=True)
        write_entry(out, t, s1)                                      # after each task (long suites); atomic, generators may be reading it


# ---------------------------------------------------------------- derived tasks (swap BDDLs; additive)
# A derived BDDL (an object instance changed class) is a new task with no evaluator record to compare with.
# Its signature is frozen here the first time a derivation builds it, only when (1) two resets give the same signature (as above)
# and (2) every root body's mass equals a mass frozen for that body's class in an existing record (runtime.fidelity.frozen: every
# record file; a derived scene contains only classes the evaluator already compiles), and the controller / control rate / timestep equal
# the existing records'. Anything else raises: a mass difference is never frozen.

def _cls(body: str) -> str:
    import re
    return re.sub(r"_\d+$", "", body[:-5] if body.endswith("_main") else body)


def class_masses(records: dict) -> dict:
    out = {}
    for rec in records.values():
        for body, m in rec.get("masses_kg", {}).items():
            out.setdefault(_cls(body), set()).add(m)
    return out


def freeze_derived(oracle, bddl_path, sig) -> str:
    """Freeze a derived task's signature on this platform if it has none ('frozen'), else 'present'. Raises on any check failure.
    Writes ONLY the workspace record <workspace>/evaluator_models/<platform_key>.derived.json (atomic replace under a lock;
    same record format); an existing entry is never rewritten."""
    import fcntl
    from pathlib import Path as _P
    from libero_cleaner.oracle import frozen_record
    from libero_generator.runtime.fidelity import frozen, lookup, model_signature, reference_view, workspace_file
    from libero_generator.runtime.platform import platform_key, platform_record
    task = _P(bddl_path).stem
    if lookup(task)[0] is not None:
        return "present"
    oracle.env.reset(); s1 = model_signature(oracle.env)
    oracle.env.reset(); s2 = model_signature(oracle.env)
    if not (s1["sha256"] == s2["sha256"] == sig["sha256"]):
        raise RuntimeError(f"{task}: compiled model unstable across resets - not frozen")
    recs = frozen(); cm = class_masses(recs)
    bad = {b: (m, sorted(cm.get(_cls(b), ()))) for b, m in sig["masses_kg"].items() if m not in cm.get(_cls(b), ())}
    if bad:
        raise RuntimeError(f"{task}: body masses not seen for their class in any frozen record {bad} - not frozen")
    view = lambda r: dict(reference_view(r), timestep=r.get("timestep"))   # noqa: E731  (the control rate as it is hashed)
    for k in ("controller", "control_freq", "timestep"):               # the robot set-up differs by scene: equal to SOME frozen record
        if not any(view(sig)[k] == view(r)[k] for r in recs.values()):
            raise RuntimeError(f"{task}: {k} equals no frozen record - not frozen")
    entry = dict(sig, suite=str(_P(bddl_path).parent.resolve()), oracle_version=frozen_record()["version"], platform=platform_record(),
                 derived=dict(rule="derived BDDL: class masses match frozen records", bddl=str(bddl_path)))
    out = workspace_file(platform_key()); out.parent.mkdir(parents=True, exist_ok=True)   # derived tasks: the workspace record only
    with open(str(out) + ".lock", "w") as lk:                        # several processes may freeze at once: re-read under the lock
        fcntl.flock(lk, fcntl.LOCK_EX)
        data = json.loads(out.read_text()) if out.exists() else {}
        if task not in data:
            data[task] = entry
            tmp = out.with_suffix(f".tmp{os.getpid()}"); tmp.write_text(json.dumps(data, indent=1, sort_keys=True)); os.replace(tmp, out)
        fcntl.flock(lk, fcntl.LOCK_UN)
    return "frozen"


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    main()
