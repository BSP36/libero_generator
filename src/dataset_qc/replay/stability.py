#!/usr/bin/env python3
"""Stability probe: does a demonstration survive numeric differences (another CPU, another library build)?

    python -m dataset_qc.replay.stability PATH [PATH ...] [--log LOG.jsonl] [--sigmas 1e-9,1e-6] [--reps 2] [--bddl TASK.bddl]

PATH is one episode npz or a make_demos output directory (every DIR/npz/*.npz). Runs inside the simulation environment
(docker/run_sim.sh).

The stored actions are replayed open-loop from the stored initial state with a tiny Gaussian perturbation of the simulator
state. An episode is `stable` when the unperturbed replay and every replay at the smallest sigma keep the done step, the
goal and the collision verdict. With --log, one JSON line per episode is appended and an episode already judged there is
not replayed again.

Exit status: 0 = every episode is stable; 1 = an episode is fragile, not_run or has an error; 2 = nothing was probed."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

SIGMA = (1e-9, 1e-6); REPS = 2


def episodes(paths) -> list:
    """npz files named by the arguments: a file, a make_demos output directory (DIR/npz/*.npz) or a directory of npz files.
    Resolved paths, each once (the same file under two spellings is one episode), in the order given."""
    out = []
    for p in map(Path, paths):
        if p.is_dir(): out += sorted(((p / "npz") if (p / "npz").is_dir() else p).glob("*.npz"))
        else: out.append(p)
    return list(dict.fromkeys(p.resolve() for p in out))


def noise_seed(sigma: float, k: int) -> list:
    """the seed of replay k at one level: the repetition and the bits of the level itself, so two levels never share a noise
    vector (not even two of one decade), every level > 0 has a seed, and the order of --sigmas does not matter"""
    return [int(k), int(np.float64(sigma).view(np.uint64))]


def done_of(meta: dict, n: int) -> int:
    """the done step of an npz with n actions: n when the episode is cut at done, the release block's done_step when it is extended"""
    rel = meta.get("release") or {}
    d = meta.get("done_step")
    if d is None and rel.get("extended"): d = rel.get("done_step")
    return n if d is None else int(d)


def passes(run: dict, done: int, tail: bool) -> bool:
    """the pass rule of one replay: same first done, the goal holds at the end of a tail, no collision"""
    return run["done_step"] == done and (run["done_final"] or not tail) and not run["collided"]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def probe(rep, npz, sigmas=SIGMA, reps=REPS, bddl=None) -> dict:
    """Replay one episode at level 0 and at every sigma x reps; `rep` is a libero_generator.replay.replayer.Replayer. `stable` is
    True / False, or None with `not_run` = True when no perturbed replay ran (no sigma or reps < 1): the reference replay
    alone tests nothing. A sigma that is not a finite number > 0 raises ValueError (0 would be a second reference replay)."""
    sigmas = tuple(float(x) for x in sigmas)
    if any(not (np.isfinite(x) and x > 0) for x in sigmas): raise ValueError(f"sigmas must be finite and > 0, got {sigmas}")
    z = np.load(npz, allow_pickle=False); m = json.loads(str(z["meta"])); own = m.get("bddl")
    if not (bddl or own): raise ValueError("the npz meta names no BDDL file; pass --bddl")
    sha = m.get("bddl_sha256")
    if bddl and own and not sha and Path(bddl).name != Path(own).name:
        raise ValueError(f"{bddl} is not the BDDL file the episode was made from (meta['bddl'] names {Path(own).name}, and the meta holds no sha256 to compare)")
    bddl = bddl or own
    if sha and os.path.isfile(bddl) and hashlib.sha256(Path(bddl).read_bytes()).hexdigest() != sha:
        raise ValueError(f"{bddl} is not the BDDL file the episode was made from (sha256 differs from meta['bddl_sha256'])")
    A = np.asarray(z["action"], np.float32); n = len(A); d = done_of(m, n); tail = n > d
    fx = {str(k): (np.asarray(pp, np.float64), np.asarray(q, np.float64)) for k, pp, q in zip(z["fixture_names"], z["fixture_pos"], z["fixture_quat"])}
    init0 = np.asarray(z["init_state"], np.float64); runs = []
    for s in (0.0,) + sigmas:
        for k in (range(1) if s == 0 else range(reps)):
            init = init0.copy()
            if s: init[1:] += np.random.default_rng(noise_seed(s, k)).normal(0, s, len(init) - 1)
            r = rep.replay(bddl, init, fx, A, through_done=True, record=False)   # no rendering
            runs.append(dict(sigma=s, k=k, done_step=r["done_step"], done_final=bool(r.get("done_final")), collided=bool(r["oracle_collided"]), max_disp_mm=round(float(r["max_disp_mm"]), 3)))
    ok = [passes(x, d, tail) for x in runs]; lv = sorted({x["sigma"] for x in runs[1:]})
    by = {f"{s:g}": [sum(o for x, o in zip(runs, ok) if x["sigma"] == s), sum(x["sigma"] == s for x in runs)] for s in lv}
    out = dict(done_step=d, n_actions=n, tail=tail, runs=runs, ref_ok=ok[0], n_ok=sum(ok[1:]), n=len(ok) - 1, by_sigma=by)
    if not lv or by[f"{lv[0]:g}"][1] < 1: return dict(out, stable=None, not_run=True)     # zero perturbed replays: no verdict
    gate = by[f"{lv[0]:g}"]
    return dict(out, stable=bool(ok[0] and gate[0] == gate[1]))


def read_log(path) -> dict:
    """resolved npz path -> the last record of the episode in a --log file (a record without `npz`: its episode_id). A line
    that is not a JSON object with an episode_id (e.g. a last line cut off by an interrupted run) is skipped."""
    out = {}
    if not (path and os.path.exists(path)): return out
    with open(path) as f:
        for l in f:
            try: r = json.loads(l)
            except ValueError: continue
            if isinstance(r, dict) and "episode_id" in r: out[str(Path(str(r["npz"])).resolve()) if r.get("npz") else str(r["episode_id"])] = r
    return out


def verdict(rec: dict) -> str:
    """stable | fragile | not_run | error of one record; a record with an error or without a verdict is never stable, and
    neither is one whose perturbed replays did not run (not_run, or a `stable` record that counts no perturbed replay)"""
    if "error" in rec: return "error"
    if rec.get("not_run") or (rec.get("stable") is True and not (isinstance(rec.get("n"), int) and rec["n"] >= 1)): return "not_run"
    if not isinstance(rec.get("stable"), bool): return "error"
    return "stable" if rec["stable"] else "fragile"


def _sigmas(text: str) -> tuple:
    try: sig = tuple(float(x) for x in text.split(",") if x.strip())
    except ValueError: raise argparse.ArgumentTypeError(f"not a comma-separated list of numbers: {text!r}")
    if not sig or any(not (np.isfinite(x) and x > 0) for x in sig):
        raise argparse.ArgumentTypeError(f"needs at least one level, every level finite and > 0 (0 = an unperturbed replay, which tests nothing): {text!r}")
    return sig


def _reps(text: str) -> int:
    try: k = int(text)
    except ValueError: k = 0
    if k < 1: raise argparse.ArgumentTypeError(f"must be an integer >= 1: {text!r}")
    return k


def append_log(path, rec: dict):
    """one JSON line; a file that does not end with a newline (a cut-off last line) gets one first"""
    cut = os.path.exists(path) and os.path.getsize(path) > 0 and open(path, "rb").read()[-1:] != b"\n"
    with open(path, "a") as f: f.write(("\n" if cut else "") + json.dumps(rec) + "\n")


def main(argv=None, rep=None):
    """`rep` = a ready Replayer (tests pass a stand-in); None = build libero_generator.replay.replayer.Replayer when an episode has to
    be replayed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="episode npz files and / or make_demos output directories")
    ap.add_argument("--log", default=None, help="JSON lines, one per episode (appended; a logged verdict is reused while the npz is unchanged, a logged error is probed again)")
    ap.add_argument("--sigmas", type=_sigmas, default=SIGMA, help="perturbation levels, comma-separated, each > 0 (default 1e-9,1e-6)")
    ap.add_argument("--reps", type=_reps, default=REPS, help="replays per level, >= 1 (default 2)")
    ap.add_argument("--bddl", default=None, help="BDDL file to use instead of meta['bddl'] of the npz")
    a = ap.parse_args(argv)
    sig = a.sigmas
    if a.bddl and not os.path.isfile(a.bddl): ap.error(f"--bddl {a.bddl}: no such file")
    gone = [p for p in a.paths if not os.path.exists(p)]
    if gone:                                                             # a mistyped path is not an episode with an error
        print("no such file or directory: " + " ".join(gone), file=sys.stderr); return 2
    eps = episodes(a.paths)                                              # an episode named twice is probed and counted once
    if not eps:
        print("no npz files in " + " ".join(a.paths), file=sys.stderr); return 2
    if a.log:
        try:                                                             # before the first replay: a log that cannot be written
            Path(a.log).parent.mkdir(parents=True, exist_ok=True)        # must not cost the replays of an episode
            with open(a.log, "a"): pass
        except OSError as e:
            print(f"cannot write the log {a.log}: {e}", file=sys.stderr); return 2
    old = read_log(a.log); count = dict(stable=0, fragile=0, not_run=0, error=0); n_log = 0; own = None
    for p in eps:
        try: sha = file_sha256(p)
        except OSError: sha = None
        rec = old.get(str(p)) or old.get(p.stem)
        # a logged verdict counts only for the file it was made from: same sha256 (a record without one is probed again)
        logged = rec is not None and verdict(rec) in ("stable", "fragile") and sha is not None and rec.get("npz_sha256") == sha
        if logged: n_log += 1
        else:
            if rep is None:
                from libero_generator.replay.replayer import Replayer
                try:
                    import freeze_models; fz = freeze_models.freeze_derived      # scripts/: a task not yet frozen on this platform is frozen first
                except ImportError:
                    fz = None                                                    # strict: an unfrozen task raises
                rep = own = Replayer(cache=1, freeze_derived=fz)
            rec = dict(episode_id=p.stem, npz=str(p), npz_sha256=sha, time=time.time())
            try:
                rec.update(probe(rep, p, sig, a.reps, a.bddl))
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:300]
            if a.log: append_log(a.log, rec)
        v = verdict(rec); count[v] += 1
        lv = " ".join(f"sigma {s}: {o}/{t}" for s, (o, t) in rec.get("by_sigma", {}).items())
        head = dict(stable="stable", fragile="FRAGILE", not_run="not_run")
        print(p.stem, ("error " + str(rec.get("error", "no verdict in the record"))) if v == "error" else
              f"{head[v]}  reference {'ok' if rec.get('ref_ok') else 'FAIL'}  {lv if v != 'not_run' else 'no perturbed replay ran'}" + ("  (from the log)" if logged else ""), flush=True)
    if own is not None: own.close()                                      # the environments this call built
    print(f"{len(eps)} episodes: {count['stable']} stable, {count['fragile']} fragile, {count['error']} with an error"
          + (f", {count['not_run']} not_run" if count["not_run"] else "") + (f" ({n_log} read from the log)" if n_log else ""))
    return 0 if count["stable"] == len(eps) else 1


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    sys.exit(main())
