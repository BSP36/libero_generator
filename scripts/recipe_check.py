"""Check a recipe run against the reference (needs numpy): every episode's action sequence (float32) must have the
sha256 recorded for this machine's architecture (ops/recipe/actions_sha256.<machine>.txt when there is one, else
ops/recipe/actions_sha256.txt, the record of aarch64), and every run must succeed without collision.

    python scripts/recipe_check.py TAG                  # the episodes present under <workspace>/runs/TAG (a partial run is fine)
    python scripts/recipe_check.py TAG --require-all    # the full check: every reference episode must be present
    python scripts/recipe_check.py TAG --episodes FILE  # only the episode ids of FILE (one per line), all of them required

TAG = the recipe.sh tag (docs/recipe_four_suites.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("LG_WORKSPACE") or HERE / "workspace") / "runs"
REFERENCE = HERE / "ops/recipe/actions_sha256.txt"       # the record of aarch64, the platform the reference was first made on
REFERENCE_MACHINE = "aarch64"


def reference_file(machine: str | None = None) -> Path:
    """The reference hashes of this machine's architecture: actions_sha256.<machine>.txt beside the aarch64 record when there
    is one (the actions differ in the last bits between architectures), else the aarch64 record."""
    own = REFERENCE.with_name(f"{REFERENCE.stem}.{machine or platform.machine()}.txt")
    return own if own.exists() else REFERENCE


def read_reference(path=REFERENCE) -> dict:
    """{episode id: (number of actions, sha256)} of the reference file (`episode n sha256` per line)."""
    ref = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            e, n, h = line.split()
            ref[e] = (int(n), h)
    return ref


def check(run_set: Path, ref: dict, require_all: bool = False) -> tuple[int, list[str]]:
    """(exit status, report lines) of the run set directory against `ref`."""
    import numpy as np
    same, bad, missing, failed = [], [], [], []
    for e, (n, h) in ref.items():
        d = Path(run_set) / e
        if not (d / "log.npz").exists():
            missing.append(e)
            continue
        try:
            a = np.ascontiguousarray(np.load(d / "log.npz")["actions"], np.float32)
            ident = len(a) == n and hashlib.sha256(a.tobytes()).hexdigest() == h
            n_got = len(a)
        except Exception as ex:  # noqa: BLE001  (an unreadable log is a difference, not a crash of the check)
            ident, n_got = False, f"unreadable: {type(ex).__name__}"
        (same if ident else bad).append(e if ident else (e, n_got, n))
        try:
            r = json.loads((d / "result.json").read_text())
            ok = bool(r.get("success") and r.get("accepted") and not r.get("oracle_collided"))
        except (OSError, ValueError):
            ok = False
        if not ok:
            failed.append(e)
    present = len(ref) - len(missing)
    if present == 0:
        lines = [f"0 of {len(ref)} reference episodes present under {run_set}: nothing to check"]
    elif not bad and not failed:
        lines = [f"{present} of {len(ref)} present, all present ones identical to the reference and successful without collision"]
    else:
        lines = [f"{present} of {len(ref)} present: {len(same)} identical to the reference, {len(bad)} different, "
                 f"{len(failed)} not successful / not collision-free"]
    if missing:
        lines.append(f"missing {len(missing)}" + ("" if require_all else " (not required; --require-all makes them an error)"))
    for label, x in (("different (episode, actions, reference actions)", bad), ("missing", missing), ("failed", failed)):
        if x:
            lines.append(f"  {label}: {x[:10]}" + (" ..." if len(x) > 10 else ""))
    code = 0 if (present > 0 and not bad and not failed and not (require_all and missing)) else 1
    return code, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare the action sequences of a recipe run with the reference hashes of this "
                                             "machine's architecture (ops/recipe/actions_sha256*.txt).")
    ap.add_argument("tag", metavar="TAG", help="the recipe.sh tag (run set <workspace>/runs/TAG), or a run-set directory")
    ap.add_argument("--require-all", action="store_true", help="every reference episode must be present (the full check)")
    ap.add_argument("--episodes", default=None, help="a file of episode ids (one per line): check exactly these, all required")
    ap.add_argument("--runs-dir", default=None, help="directory that holds the run sets (default: <workspace>/runs)")
    ap.add_argument("--reference", default=None, help="the reference file (default: ops/recipe/actions_sha256.<machine>.txt "
                    "when this machine's architecture has one, else ops/recipe/actions_sha256.txt)")
    a = ap.parse_args(argv)
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("recipe_check.py: numpy is not installed; install it, or run the tool in the simulation image: "
              "docker/run_sim.sh python scripts/recipe_check.py ...", file=sys.stderr)
        return 2
    ref_file = Path(a.reference) if a.reference else reference_file()
    ref = read_reference(ref_file); require_all = a.require_all
    if a.episodes:
        ids = [l.strip() for l in Path(a.episodes).read_text().splitlines() if l.strip()]
        unknown = [e for e in ids if e not in ref]
        if unknown:
            print(f"{a.episodes}: not in the reference: {unknown[:10]}", file=sys.stderr); return 2
        ref = {e: ref[e] for e in ids}; require_all = True
    run_set = Path(a.tag) if (a.runs_dir is None and Path(a.tag).is_dir()) else Path(a.runs_dir or RUNS) / a.tag
    code, lines = check(run_set, ref, require_all)
    print("\n".join(lines))
    if a.reference is None and ref_file == REFERENCE and platform.machine() != REFERENCE_MACHINE and code:
        print(f"note: no reference for {platform.machine()} ships; the episodes were compared with the hashes of "
              f"{REFERENCE_MACHINE}, from which the actions of another architecture differ in the last bits "
              f"(docs/troubleshooting.md, 'Platforms')")
    return code


if __name__ == "__main__":
    sys.exit(main())
