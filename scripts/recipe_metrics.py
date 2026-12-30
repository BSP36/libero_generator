"""Absolute metrics of a recipe run set, over every result.json in it (host; needs numpy): the trajectory metrics
(means / medians), action length against the reference hashes, and still steps.

    python scripts/recipe_metrics.py TAG [RUNS_DIR]        # RUNS_DIR default: <workspace>/runs

Runs without metrics (a planning rejection) are counted as not ok and left out of the statistics.
"""
import argparse
import glob
import hashlib
import json
import os
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REFERENCE = None                                         # a reference file to use instead of the one of this architecture


def collect(run_set: Path, ref: dict) -> tuple[list, list]:
    """(rows of the runs that have metrics, episode ids of the runs without)."""
    import numpy as np
    rows, without = [], []
    for f in sorted(glob.glob(str(Path(run_set) / "*" / "result.json"))):
        r = json.load(open(f)); d = Path(f).parent; eid = r.get("episode_id") or d.name
        m = ((r.get("official") or {}).get("generated") or {}).get("metrics")
        if not m or not (d / "log.npz").exists():
            without.append(eid); continue
        z = np.load(d / "log.npz", allow_pickle=True)
        a = np.ascontiguousarray(z["actions"], np.float32)
        n, h = ref.get(eid, (None, None))
        p = np.asarray(z["ee_post"]) if "ee_post" in z.files else np.asarray(z["p"])
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) * 1000
        still = v < 1.0
        runs, cur = [], 0
        for s in still:
            cur = cur + 1 if s else 0; runs.append(cur)
        rows.append(dict(eid=eid, ok=bool(r.get("success") and r.get("accepted") and not r.get("oracle_collided")),
                         bit=(len(a) == n and hashlib.sha256(a.tobytes()).hexdigest() == h),
                         len_eq=len(a) == n, dlen=len(a) - (n or 0), steps=m["n_steps"], jerk=m["avg_cartesian_jerk"], sparc=m["sparc"], path=m["cartesian_path_length"],
                         rot=m["orientation_path_length"], still=float(still.mean()) if len(still) else 0.0, maxrun=max(runs) if runs else 0, retry=r.get("retry")))
    return rows, without


def main(argv=None) -> int:
    import numpy as np
    ap = argparse.ArgumentParser(description="Absolute metrics of a recipe run set (no reference sequences needed).")
    ap.add_argument("tag", metavar="TAG", help="the recipe.sh tag")
    ap.add_argument("runs_dir", metavar="RUNS_DIR", nargs="?", default=None, help="directory that holds the run sets (default: <workspace>/runs)")
    a = ap.parse_args(argv)
    R = Path(a.runs_dir) if a.runs_dir else Path(os.environ.get("LG_WORKSPACE") or HERE / "workspace") / "runs"
    import recipe_check                                  # the reference hashes of this machine's architecture
    ref = recipe_check.read_reference(REFERENCE or recipe_check.reference_file())
    rows, without = collect(R / a.tag, ref)
    if not rows:
        print(f"{R / a.tag}: no run with metrics found ({len(without)} result.json without metrics)", file=sys.stderr)
        return 1
    N = len(rows)
    print(f"n={N} ok={sum(x['ok'] for x in rows)} bit_identical={sum(x['bit'] for x in rows)} same_length={sum(x['len_eq'] for x in rows)} retried={sum(bool(x['retry']) for x in rows)}"
          + (f" without_metrics={len(without)}" if without else ""))
    for k in ("steps", "jerk", "sparc", "path", "rot", "still"):
        print(f"  {k}: mean {st.mean(x[k] for x in rows):.4f} median {st.median(x[k] for x in rows):.4f}")
    print("  still steps (<1 mm/step) overall %.1f %%; episodes with a still run >= 10 steps: %d (max run %d)" % (
        100 * st.mean(x["still"] for x in rows), sum(x["maxrun"] >= 10 for x in rows), max(x["maxrun"] for x in rows)))
    print("  |len diff| distribution:", np.percentile([abs(x["dlen"]) for x in rows], [50, 90, 100]).tolist())
    bad = [x["eid"] for x in rows if not x["ok"]] + without; print("  not ok:", bad)
    print("  long still runs:", [(x["eid"], x["maxrun"]) for x in rows if x["maxrun"] >= 10][:20])
    return 0


if __name__ == "__main__":
    sys.exit(main())
