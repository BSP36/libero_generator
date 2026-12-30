"""dataset_qc command line (numpy and pandas only; no simulator).

  python -m dataset_qc catalog [L1|L2]                          the checks, by layer
  python -m dataset_qc scan DEMOS_DIR FINDINGS.csv [--workers N] [--strict]
                                                                episode checks on every DEMOS_DIR/npz/*.npz -> findings table

DEMOS_DIR is the output directory of scripts/make_demos.py (a directory that holds the npz files directly also works).

Exit status of `scan`: 0 = every npz was checked; 1 = at least one npz could not be checked (`scan.error` row);
2 = nothing was scanned; 3 = only with --strict: every npz was checked and at least one row has the verdict `fail`.
The stability probe is a separate command for the simulation image: python -m dataset_qc.replay.stability (see README.md)."""
from __future__ import annotations

import argparse, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import REGISTRY, catalog, episode as ep
from .findings import frame

LEAD_WAIT_K = 2                              # leading zero-action steps from which an episode is flagged
TAIL_TARGET_MM, TAIL_OTHER_MM = 10.0, 1.0    # after done: an object the task names may settle up to 10 mm, any other object up to 1 mm
PREFIX_OTHER_MM = 1.0                        # up to done: an object the task does not name moves > 1 mm = collision
FRONT_BLANK, SKY_TOP = 0.95, 0.3
SCAN_CHECKS = [c.id for c in REGISTRY.values() if c.scan]
MOTION = ("state", "eef_quat", "action", "object_pos", "object_names")   # arrays of the motion checks
# ep.air_close is kept (not reviewed) only when the instruction puts a book into a caddy: "... the book ... in / into ... the caddy"
CADDY_BOOK = re.compile(r"\bbook\b[^.;]*\b(?:in|into|inside)\b[^.;]*\bcaddy\b")


def npz_files(demos_dir) -> list:
    """the episodes of a make_demos output directory (DIR/npz/*.npz), or of a directory of npz files"""
    d = Path(demos_dir); sub = d / "npz"
    return sorted((sub if sub.is_dir() else d).glob("*.npz"))


def primitives_of(meta: dict) -> list:
    """Adapter: the primitives the episode ran (meta['primitives'] of make_demos; older files: the one of meta['generation'])."""
    p = meta.get("primitives")
    if p is None: p = [(meta.get("generation") or {}).get("primitive")]
    return [str(x) for x in p if x]


def done_of(meta: dict, n: int) -> int:
    """Adapter: the done step d of an npz with n frames. make_demos stores an episode either cut at done (d = n) or extended by
    the release tail, in which case meta['release'] has extended = True and its done_step. A top-level meta['done_step'] wins."""
    rel = meta.get("release") or {}
    d = meta.get("done_step")
    if d is None and rel.get("extended"): d = rel.get("done_step")
    return n if d is None else max(0, min(int(d), n))


def goal_objects(meta: dict, names) -> tuple:
    """Adapter: (targets, objects of interest) of an episode. meta['targets'] / meta['obj_of_interest'] when they are filled;
    otherwise read from the goal literals in meta['goal'], e.g. "(On mug_1 plate_1)": the targets are the first arguments that
    are movable objects (in `names`), the objects of interest are all arguments that are."""
    lits = [re.findall(r"[^\s()]+", x) for g in _names(meta.get("goal")) for x in re.findall(r"\(([^()]*)\)", str(g))]
    first = [l[1] for l in lits if len(l) > 1 and l[1] in names]; every = [w for l in lits for w in l[1:] if w in names]
    tg = list(_names(meta.get("targets")) or dict.fromkeys(first)); ooi = list(_names(meta.get("obj_of_interest")) or dict.fromkeys(every + tg))
    return tg, ooi


def _names(v) -> list:
    """a meta field that lists strings (goal, targets, obj_of_interest): a single string counts as a list of one"""
    return [v] if isinstance(v, str) else list(v or [])


def _meta_problem(meta: dict) -> str:
    """goal / targets / obj_of_interest must be absent, a string or a list of strings: anything else would be read as "no
    object named" and switch the object checks off without a word"""
    bad = [f"{k} is a {type(v).__name__}" + ("" if not isinstance(v, (list, tuple)) else " with a non-string item") for k in ("goal", "targets", "obj_of_interest")
           for v in [meta.get(k)] if not (v is None or isinstance(v, str) or (isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v)))]
    return "unexpected meta type: " + "; ".join(bad) if bad else ""


def _raw_done(meta: dict):
    """the done step as the meta states it (None = not stated: the episode is cut at done)"""
    d = meta.get("done_step"); rel = meta.get("release")
    if d is None and isinstance(rel, dict) and rel.get("extended"): d = rel.get("done_step")
    return d


def read_episode(path) -> tuple:
    """(arrays, meta, problem) of one npz. problem = "" when the file has what the checks need, else one sentence that says
    what is wrong: unreadable file, missing keys, unreadable meta, array shapes or lengths that do not fit, a done step outside
    the episode. `front` (frame 0 only) is optional."""
    try:
        with np.load(path, allow_pickle=False) as z:
            miss = [k for k in MOTION + ("meta",) if k not in z.files]
            if miss: return {}, {}, "missing keys: " + ", ".join(miss)
            try: m = json.loads(str(z["meta"][()]))
            except Exception as e:  # noqa: BLE001
                return {}, {}, "unreadable meta: " + repr(e)[:160]
            if not isinstance(m, dict): return {}, {}, f"unreadable meta: a JSON {type(m).__name__}, not an object"
            X = {k: z[k] for k in MOTION}
            for k in ("front", "object_quat"):                       # optional arrays
                if k in z.files: X[k] = z[k]
    except Exception as e:  # noqa: BLE001
        return {}, {}, "unreadable npz: " + repr(e)[:160]
    S, Q, A, O, N = (X[k] for k in MOTION); bad = []
    for k, x, ok in (("state", S, S.ndim == 2 and S.shape[1] >= 7), ("eef_quat", Q, Q.ndim == 2 and Q.shape[1] == 4), ("action", A, A.ndim == 2 and A.shape[1] == 7),
                     ("object_pos", O, O.ndim == 3 and O.shape[2] == 3), ("object_names", N, N.ndim == 1)):
        if not ok: bad.append(f"{k} has shape {x.shape}")
    if "object_quat" in X and X["object_quat"].shape != O.shape[:2] + (4,): bad.append(f"object_quat has shape {X['object_quat'].shape}")
    if bad: return {}, m, "unexpected shape: " + "; ".join(bad)
    T = {k: len(X[k]) for k in ("state", "eef_quat", "action", "object_pos") + (("front",) if "front" in X else ())}
    if len(set(T.values())) > 1: return {}, m, "inconsistent lengths: " + ", ".join(f"{k} {v}" for k, v in T.items())
    if len(A) == 0: return {}, m, "no frames"
    if O.shape[1] != len(N): return {}, m, f"inconsistent objects: object_pos has {O.shape[1]}, object_names {len(N)}"
    d = _raw_done(m)
    if d is not None and not (isinstance(d, (int, float)) and not isinstance(d, bool) and d == int(d) and 0 <= d <= len(A)):
        return {}, m, f"done step {d!r} outside the episode (0..{len(A)} frames)"
    mp = _meta_problem(m)
    if mp: return {}, m, mp
    return X, m, ""


def _rows(demo, out) -> list:
    return [dict(demo_id=demo, check=c, layer="L1 filter", value=v, limit=l, detail=dt, verdict=vd, decided_by="rule") for c, v, l, dt, vd in out]


def _moved(O, names, start, end) -> dict:
    """name -> max L1 displacement (mm) over frames [start, end) from frame start"""
    return {n: float(np.abs(O[start:end, i] - O[start, i]).sum(-1).max() * 1000) for i, n in enumerate(names)} if end > start else {}


def scan_npz(path) -> tuple:
    """(findings rows, ids of the checks that could not run) of one npz"""
    demo = Path(path).stem; out = []; skipped = []
    try:
        X, m, problem = read_episode(path)
        if problem: return _rows(demo, [("scan.error", "", "", problem, "review")]), list(SCAN_CHECKS)
        S, Q, A, O = X["state"], X["eef_quat"], X["action"], X["object_pos"]; names = [str(x) for x in X["object_names"]]
        nbad, what = ep.bad_values(S, Q, A, O, X.get("object_quat"))
        if nbad:   # no rule can judge such values (every comparison with NaN is False): one fail row, no other check
            return _rows(demo, [("ep.nonfinite", nbad, 0, "; ".join(what), "fail")]), [c for c in SCAN_CHECKS if c != "ep.nonfinite"]
        n = len(A); d = done_of(m, n); tg, ooi = goal_objects(m, names)
        named = set(tg) | set(ooi)               # the objects the task names; every other object of the episode is "other"
        r = ep.still_report(S, Q, d, A)
        if r["still2_max_done"] >= ep.STILL_RUN: out.append(("ep.still_v2", r["still2_max_done"], ep.STILL_RUN, "max run before done", "fail"))
        # every still run >= 10 has one owner (episode.still_tail): ep.still_v2 above when >= 10 of its observed steps are before
        # done, else ep.still_tail. The step of the last action is not observed (its result is not a stored frame): when no
        # observed run is reported, a run that reaches the last frame is counted one step longer.
        st = ep.still_tail(S, Q, d)
        if st["length"] < ep.STILL_RUN: st = ep.still_tail(S, Q, d, open_end=True)
        if st["length"] >= ep.STILL_RUN:
            a, e = st["span"]
            where = (f"crosses done {d}: {st['before']} before, {st['after']} from done on" if st["before"] and st["after"]
                     else f"after done {d}" if st["after"] else f"ends at done {d}: {st['before']} before")
            unseen = "; the last step is not observed and counted as still" if st["unseen"] else ""
            out.append(("ep.still_tail", st["length"], ep.STILL_RUN, f"steps [{a}, {e}) {where}; longest still run of the episode {st['max_all']}{unseen}", "review"))
        if r["lead_wait_k"] >= LEAD_WAIT_K: out.append(("ep.lead_wait", r["lead_wait_k"], LEAD_WAIT_K, "", "fail"))
        gs = ep.gripper_stick(A, S, O, names)
        if gs: out.append(("ep.gripper_stick", len(gs), 0, ";".join(gs), "fail"))
        ac = ep.air_closes(A[:, 6], O)
        if ac:   # closing briefly before a book goes into a caddy compartment narrows the fingers on purpose -> kept
            pre = bool(CADDY_BOOK.search(str(m.get("instruction", "")).lower()))
            out.append(("ep.air_close", len(ac), 0, json.dumps(ac) + (" caddy-book pre-shape" if pre else ""), "keep" if pre else "review"))
        if tg:
            if n > d:
                f = ep.fall_after(O, names, tg, d, n)
                if f > ep.FALL_MM:   # a pick_and_drop episode lets go above the container by design: a look, not a fail
                    drop = primitives_of(m)[-1:] == ["pick_and_drop"]   # the last primitive: the one whose target is let go at the end
                    out.append(("ep.fall", round(f, 1), ep.FALL_MM, "frames after done" + ("; pick_and_drop releases above the container by design" if drop else ""),
                                "review" if drop else "fail"))
        else: skipped.append("ep.fall")
        rel = m.get("release") or {}
        if rel and not rel.get("extended"):   # make_demos tried the tail and did not keep it
            why = "; ".join(map(str, rel.get("reasons") or [])) or str(rel.get("reason") or "")
            out.append(("ep.no_release", "", "", "ends at the step the goal is reached" + (": " + why if why else ""), "review"))
        if named:
            if n > d:   # every object is judged: one the task names (target or other object of interest) or any other object
                D = _moved(O, names, d, n); who = lambda lim, cls: ", ".join(f"{k} {v:.1f} mm" for k, v in D.items() if v > lim and (k in named) == cls)
                t, o = ep.displacement(O, names, named, d, n)
                if o > TAIL_OTHER_MM: out.append(("ep.tail_disp_other", round(o, 2), TAIL_OTHER_MM, "object the task does not name, after done: " + who(TAIL_OTHER_MM, False), "fail"))
                if t > TAIL_TARGET_MM: out.append(("ep.tail_disp", round(t, 2), TAIL_TARGET_MM, "object the task names, after done: " + who(TAIL_TARGET_MM, True), "review"))
            # up to done, including the frame at done when the episode continues (the observation after the last action before done)
            o = ep.displacement(O, names, named, 0, min(d + 1, n))[1]
            if o > PREFIX_OTHER_MM: out.append(("ep.prefix_disp", round(o, 2), PREFIX_OTHER_MM, "object the task does not name, up to done", "fail"))
        else: skipped += ["ep.tail_disp", "ep.tail_disp_other", "ep.prefix_disp"]
        if "front" in X:
            f0 = X["front"][0]; fb = ep.front_blank(f0); sk = ep.sky_fraction(f0)[0]
            if fb > FRONT_BLANK: out.append(("ep.front_blank", round(fb, 3), FRONT_BLANK, "", "fail"))
            if sk > SKY_TOP: out.append(("ep.sky", round(sk, 3), SKY_TOP, "", "review"))
        else: skipped += ["ep.front_blank", "ep.sky"]
    except Exception as e:  # noqa: BLE001
        return _rows(demo, [("scan.error", "", "", "check failed: " + repr(e)[:200], "review")]), list(SCAN_CHECKS)
    return _rows(demo, out), skipped


def summary(n_demos: int, F, skipped: dict) -> str:
    """one screen: demos, demos with a flag, and per check the flagged demos by verdict"""
    L = [f"{n_demos} demos scanned, {F.demo_id.nunique()} with at least one flag, {len(F)} flags"]
    for c in SCAN_CHECKS + sorted(set(F.check) - set(SCAN_CHECKS)):
        G = F[F.check == c]; v = ", ".join(f"{k}: {x}" for k, x in G.groupby("verdict").demo_id.nunique().items())
        L.append(f"  {c:18s} {G.demo_id.nunique():5d}" + (f"  ({v})" if v else "") + (f"  [not run on {skipped[c]}: input missing or malformed]" if skipped.get(c) else ""))
    return "\n".join(L)


def _scan_safe(path) -> tuple:
    """scan_npz in this process; an exception that escapes it becomes the episode's `scan.error` row"""
    try: return scan_npz(path)
    except Exception as e:  # noqa: BLE001
        return _rows(Path(path).stem, [("scan.error", "", "", "scan failed: " + repr(e)[:200], "review")]), list(SCAN_CHECKS)


def scan_files(files, workers: int = 1) -> list:
    """scan_npz of every file, in order. With workers > 1 the files go to a process pool; a file whose worker raised, or that
    was lost because a worker process died (which fails every pending file of the pool), is scanned again in this process, so
    the scan ends with one result per file instead of an exception."""
    if workers <= 1: return [_scan_safe(p) for p in files]
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = []
        try:
            for p in files: futs.append((p, ex.submit(scan_npz, p)))
        except Exception:  # noqa: BLE001  (the pool broke while the files were being queued)
            pass
        for p, f in futs:
            try: res[p] = f.result()
            except Exception:  # noqa: BLE001  (raised in the worker, or BrokenProcessPool)
                pass
    again = [p for p in files if p not in res]
    if again: print(f"{len(again)} of {len(files)} episodes scanned again in the main process (a worker failed)", file=sys.stderr)
    for p in again: res[p] = _scan_safe(p)
    return [res[p] for p in files]


def scan(demos_dir, out_csv, workers: int = 1):
    """Run the episode checks on every npz of demos_dir, write the findings table to out_csv and print the summary."""
    files = [str(p) for p in npz_files(demos_dir)]
    if not files:
        d = Path(demos_dir); sub = sorted(p.name for p in d.iterdir() if p.is_dir() and npz_files(p)) if d.is_dir() else []
        hint = "the directory does not exist" if not d.is_dir() else ("it holds demos directories, scan each of them: " + ", ".join(sub[:20]) if sub else f"expected {demos_dir}/npz/*.npz")
        print(f"no npz files in {demos_dir} ({hint})", file=sys.stderr); raise SystemExit(2)
    try:   # before the scan: a findings path that cannot be written must not cost the whole scan
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "a"): pass
    except OSError as e:
        print(f"cannot write {out_csv}: {e}", file=sys.stderr); raise SystemExit(2)
    res = scan_files(files, workers)
    F = frame([x for rows, _ in res for x in rows]); skipped = {}
    for _, sk in res:
        for c in sk: skipped[c] = skipped.get(c, 0) + 1
    F.to_csv(out_csv, index=False)
    print(summary(len(files), F, skipped)); print(f"findings -> {out_csv}")
    return F


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dataset_qc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("catalog", help="print the checks"); c.add_argument("layer", nargs="?", default=None, choices=("L1", "L2"), help="L1 or L2")
    s = sub.add_parser("scan", help="episode checks on a make_demos output directory")
    s.add_argument("demos_dir"); s.add_argument("findings_csv"); s.add_argument("--workers", type=int, default=1, help="processes (default 1)")
    s.add_argument("--strict", action="store_true", help="exit status 3 when a row has the verdict fail (default: flags do not change the status)")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd in (None, "catalog"): print(catalog(getattr(a, "layer", None))); return 0
    F = scan(a.demos_dir, a.findings_csv, a.workers)
    if (F.check == "scan.error").any(): return 1            # at least one npz could not be checked: before --strict's 3
    return 3 if a.strict and (F.verdict == "fail").any() else 0


if __name__ == "__main__":
    sys.exit(main())
