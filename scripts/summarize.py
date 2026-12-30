"""Summarise generator runs (host; reads result.json only, standard library only).

    python scripts/summarize.py <tag> [<tag> ...]          # one line per run set
    python scripts/summarize.py --runs <tag> [<tag> ...]   # one line per episode
    python scripts/summarize.py --root DIR <tag>           # run sets under DIR instead of <workspace>/runs

Per run set: successes, collisions, mean episode length and the medians of the trajectory metrics; ratios to the reference
demonstration when the runs were made with a reference dataset, absolute values otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

RUNS = Path(os.environ.get("LG_WORKSPACE") or Path(__file__).resolve().parents[1] / "workspace") / "runs"
K = ("n_steps", "cartesian_path_length", "avg_cartesian_jerk", "orientation_path_length", "sparc", "geo_mean")


def load(tag: str, root: Path | None = None) -> list[dict]:
    """The result.json of every run of a run set, in name order; unreadable files are skipped with a message."""
    d = Path(tag) if Path(tag).is_dir() else Path(root or RUNS) / tag
    out = []
    for f in sorted(glob.glob(str(d / "*" / "result.json"))):
        try:
            r = json.loads(Path(f).read_text())
        except (OSError, ValueError) as e:
            print(f"skip {f}: {type(e).__name__}: {e}", file=sys.stderr); continue
        if isinstance(r, dict):
            out.append(r)
    return out


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _fmt(v, width, prec):
    return f"{v:{width}.{prec}f}" if v is not None else f"{'-':>{width}s}"


def _med(vals):
    vals = [v for v in vals if v is not None]
    return st.median(vals) if vals else None


def set_row(tag: str, rs: list[dict]) -> dict:
    """The numbers of one run set (None where no run has the value)."""
    ok = [r for r in rs if r.get("success")]
    kind = "ratio" if any(r.get("five_ratio") for r in ok) else "abs"
    src = "five_ratio" if kind == "ratio" else "five"
    med = {k: _med(_num((r.get(src) or {}).get(k)) for r in ok) for k in K}
    lens = [v for v in (_num((r.get("steps") or {}).get("done")) for r in ok) if v is not None]
    trk = [v for v in (_num((r.get("track_err_mm") or {}).get("max")) for r in rs) if v is not None]
    clr = [v for v in (_num(r.get("min_clearance_mm")) for r in rs) if v is not None]
    slip = [v for v in (_num(r.get("slip_mm")) for r in rs) if v is not None]
    return dict(tag=tag, n=len(rs), ok=len(ok), collided=sum(bool(r.get("oracle_collided")) for r in rs), len_mean=(st.mean(lens) if lens else None),
                kind=kind, med=med, track_max=(max(trk) if trk else None), clearance_min=(min(clr) if clr else None), slip_max=(max(slip) if slip else None))


def sets(tags, root=None) -> list[str]:
    lines = [f"{'run set':16s} ok/n   coll    len  kind  " + " ".join(f"{k[:7]:>8s}" for k in K) + "  trk_max clr_min slip_max"]
    for tag in tags:
        rs = load(tag, root)
        if not rs:
            lines.append(f"{tag:16s} no result.json found"); continue
        x = set_row(tag, rs)
        lines.append(f"{tag:16s} {x['ok']:2d}/{x['n']:<3d} {x['collided']:4d} {_fmt(x['len_mean'], 6, 1)}  {x['kind']:5s} "
                     + " ".join(_fmt(x["med"][k], 8, 3) for k in K)
                     + f"  {_fmt(x['track_max'], 7, 1)} {_fmt(x['clearance_min'], 7, 1)} {_fmt(x['slip_max'], 8, 2)}")
    return lines


def runs(tag, root=None) -> list[str]:
    lines = []
    for r in load(tag, root):
        s = r.get("steps") or {}; f = r.get("five_ratio") or {}; m = r.get("five") or {}
        parts = [str(r.get("episode_id")), f"s{r.get('seed')}", "OK  " if r.get("success") else "FAIL", str(r.get("primitive") or "-"),
                 "len", str(s.get("done")), "disp", str(r.get("max_disp_mm"))]
        ev = [f"{lab} {s[k]}" for k, lab in (("close", "close"), ("touched", "touch"), ("grasped", "lift"), ("released", "open")) if s.get(k) is not None]
        if ev:
            parts += ["|"] + ev
        yaw = _num(((r.get("plan") or {}).get("grasp") or {}).get("yaw_delta_deg"))
        if yaw is not None:
            parts += ["| yaw", str(round(yaw))]
        vals = f or m
        if vals:
            parts += ["|", "ratio" if f else "abs"] + [f"{k[:5]}={v:.2f}" for k, v in vals.items() if k in K and _num(v) is not None]
        why = r.get("reject_reason") or ((r.get("infeasible") or {}).get("reason") if isinstance(r.get("infeasible"), dict) else None)
        if why and not r.get("success"):
            parts += ["|", str(why)[:80]]
        lines.append(" ".join(parts))
    if not lines:
        lines.append(f"{tag}: no result.json found")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Summarise generator runs: one line per run set, or per episode with --runs.")
    ap.add_argument("tags", nargs="+", help="run-set tags under <workspace>/runs, or run-set directories")
    ap.add_argument("--runs", action="store_true", help="one line per episode instead of one per run set")
    ap.add_argument("--root", default=None, help="directory that holds the run sets (default: <workspace>/runs)")
    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else None
    for line in ([l for t in a.tags for l in runs(t, root)] if a.runs else sets(a.tags, root)):
        print(line)
    missing = [t for t in a.tags if not (Path(t).is_dir() or (Path(root or RUNS) / t).is_dir())]
    if missing:
        print(f"summarize.py: no such run set under {Path(root or RUNS)}: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
