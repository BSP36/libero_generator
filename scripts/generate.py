"""Generate demonstrations for dataset scenes. Runs inside the simulation container.

    docker/run_sim.sh python scripts/generate.py --episodes L-O-01-0001 L-O-05-0000 --tag run1 [--seeds 1 2 3] [--no-render]
    ... --set v_max=0.012 release_lead=4      (any PlanParams or primitive execution-parameter field)

Output: <out>/<tag>/<episode>[_s<seed>]/{result.json, log.npz, frames_*.npy, ref_*.npy}.
--no-place stops after the grasp (grasp-only mode with a verification lift).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def main():
    from libero_generator import primitives
    from libero_generator.common.params import PlanParams
    from libero_generator.runtime.episode import run_episode
    from libero_generator.runtime.sources import WS, ReferenceDataError, scene as source_scene
    from libero_generator.runtime import suite_options
    from libero_generator.tasks import resolve
    from libero_generator.runtime import pace
    ap = argparse.ArgumentParser(description="Generate demonstrations for dataset scenes. Runs inside the simulation container.")
    ap.add_argument("--episodes", nargs="+", required=True, help="episode ids of the scenes to generate (e.g. L-O-01-0001)")
    ap.add_argument("--tag", required=True, help="name of the run set: the runs are written to <out>/<tag>/<episode>")
    ap.add_argument("--out", default=str(WS / "runs"), help="directory that holds the run sets (default: <workspace>/runs)")
    ap.add_argument("--no-render", action="store_true", help="store no camera frames (faster; scripts/viz.py needs a rendered run)")
    ap.add_argument("--no-place", action="store_true", help="stop after the grasp (grasp-only mode with a verification lift)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="variation seeds (default: nominal plan only)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], help="parameter overrides, e.g. v_max=0.010 kp=0.5")
    ap.add_argument("--set-lenient", action="store_true", help="skip --set keys the primitive does not have (sweeps over mixed tasks)")
    ap.add_argument("--set-task", nargs="*", action="extend", default=[], help="per-task overrides applied after --set: TASK:key=value, TASK the episode "
                    "id without its scene number (e.g. L-S-03:rim_tall_lift=0); one key per item, repeat the task for more; repeated flags add up (default: none)")
    ap.add_argument("--candidates", default=DEFAULT_CANDIDATES, help="variants generated per episode, the best kept: 'k=a,b' or "
                    "'k1=a,b;k2=c,d'; 'none' = plain only")
    ap.add_argument("--qc-retries", type=int, default=0, help="quality control: a flagged seeded episode (qc_flags) is regenerated with "
                    "other variation seeds (seed + 1000 i), up to this many times; the attempt with the fewest flags, then the best "
                    "five-metric score, is kept")
    ap.add_argument("--fail-retries", type=int, default=3, help="re-generate a failed episode with up to N other seeds for the same "
                    "initial state; 0 = off")
    ap.add_argument("--no-suite-options", dest="no_suite_options", action="store_true",
                    help="do not apply the suite-scoped defaults or candidates (runtime/suite_options.py, e.g. LIBERO-90's flow, "
                    "lift_out, turn_on_off candidates)")
    ap.add_argument("--spec", default=None, help="override the BDDL resolution: primitive:key=value,key=value (e.g. "
                    "open_close:target=white_cabinet_1_bottom_region,open=False) to exercise one literal of a multi-literal goal")
    ap.add_argument("--pace", default="auto", choices=("auto", "on", "off"), help="re-generate a short but jerky pick episode with a lower "
                    "acceleration limit; auto = per suite, on, off")
    ap.add_argument("--retry-strict", default="auto", choices=("auto", "on", "off"), help="fail-retry / candidate choice also on a "
                    "non-target displacement > 0.5 mm or a clearance < -1 mm (runtime/suite_options.RUN_OPTIONS): auto = per suite (on for "
                    "LIBERO-90 only), on = every suite, off = only on failure or an oracle collision")
    ap.add_argument("--refine", default="auto", choices=("auto", "off"), help="suite-scoped refinement (runtime/suite_options.refine, "
                    "LIBERO-90 only): after the episode, one more run per variant, kept when valid and better on the five-metric score; "
                    "off = never")
    ap.add_argument("--release-tail", default=None, choices=("on", "off"), help="extend an accepted run by the release and a retreat; "
                    "default: LG_RELEASE_TAIL")
    a = ap.parse_args()
    if a.release_tail is not None:
        os.environ["LG_RELEASE_TAIL"] = a.release_tail
    out = Path(a.out) / a.tag; out.mkdir(parents=True, exist_ok=True)
    cand0 = a.candidates
    for eid in a.episodes:
        try:
            scene = source_scene(eid)
        except ReferenceDataError as e:                    # a partial reference dataset: one line, no traceback
            raise SystemExit(f"generate.py: {e}") from None
        spec = None
        if a.spec:
            from libero_generator.tasks.resolve import TaskSpec
            name, _, kv = a.spec.partition(":")
            args = {}
            for item in filter(None, kv.split(",")):
                k, v = item.split("=", 1)
                try:
                    args[k] = ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    args[k] = v
            spec = TaskSpec(name, args, [])
        spec_args = spec.args if spec else resolve(scene.bddl_text).args
        name = spec.primitive if spec else resolve(scene.bddl_text).primitive
        a.strict = a.retry_strict == "on" or (a.retry_strict == "auto" and not a.no_suite_options
                                               and bool(suite_options.run_option(scene.suite, "retry_strict", False)))
        a.krfb = not a.no_suite_options and bool(suite_options.run_option(scene.suite, "rot_kr_fallback", False))
        a.candidates = cand0                                          # suite-scoped candidates replace the default set only
        sc_cand = None if a.no_suite_options else suite_options.candidates(scene.suite, name, spec_args)
        if sc_cand and cand0 == DEFAULT_CANDIDATES and not ({kv.split("=", 1)[0] for kv in a.set} & {kv.split("=", 1)[0] for kv in sc_cand.split(";")}):
            a.candidates = sc_cand
        if name == "sequence":
            from libero_generator.sequences import SequenceParams as ctrl_cls
        else:
            _, ctrl_cls = primitives.get(name)
        prm, ctrl = PlanParams(), ctrl_cls()
        if not a.no_suite_options:
            suite_options.apply(scene.suite, prm, ctrl)              # suite-scoped defaults (runtime/suite_options.py), before --set
            suite_options.apply_task(scene.suite, scene.task_name, prm, ctrl)   # per-task strategy options (runtime/strategy.py)
            suite_options.apply_task_options(scene.suite, scene.task_name, prm, ctrl)   # per-task overrides (TASK_OPTIONS)
        tid = eid.rsplit("-", 1)[0]
        if eid.startswith("R"):                                    # sampled scene R<set>-<task>-<seed>: same keys as the dataset ids (L-<task>)
            tid = "L-" + tid.split("-", 1)[1]
        for kv in a.set + [t.split(":", 1)[1] for t in a.set_task if t.split(":", 1)[0] == tid]:   # --set, then this task's --set-task
            k, v = kv.split("=", 1)
            try:
                val = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                val = v                                               # bare words are strings: --set timing=minjerk
            tgts = [t for t in (prm, ctrl) if hasattr(t, k)]          # a primitive may also carry a planning field (both are set)
            if not tgts and hasattr(ctrl, "child"):                   # a sequence: pass it on to its steps
                ctrl.child[k] = val; continue
            if not tgts and a.set_lenient:
                continue                                              # option sweeps over mixed primitives: skip where absent
            if not tgts:
                raise SystemExit(f"--set {k}: no such PlanParams or {ctrl_cls.__name__} field")
            for tgt in tgts:
                cur = getattr(tgt, k)
                setattr(tgt, k, val if (val is None or isinstance(val, (str, tuple)) or cur is None) else (type(cur)(val) if not isinstance(cur, bool) else bool(val)))
        for seed in (a.seeds if a.seeds else [None]):
            if a.qc_retries and seed is not None:
                r = run_qc(scene, out, prm, ctrl, a, seed, spec)
            else:
                r, c_used = generate_kr(scene, out, prm, ctrl, a, seed, spec)
                if a.fail_retries and _failed(r, _strict(a)):
                    r, c_used = run_fail_retries(scene, out, prm, ctrl, a, seed, spec, r, c_used)
                ctrl_used = c_used
                variants = [] if (a.no_suite_options or a.refine == "off") else suite_options.refine(scene.suite, name)
                if variants and not _failed(r, _strict(a)):     # suite-scoped refinement (LIBERO-90 only): kept when better
                    r, ctrl_used = run_refine(scene, out, prm, c_used, a, seed, spec, r, variants, spec_args)
                if pace.applies(ctrl_used, r.get("primitive") or name, a.pace) and not _failed(r, _strict(a)):
                    r = run_pace(scene, out, prm, ctrl_used, a, seed, spec, r)
                r["qc"] = dict(flags=qc_flags(r))
                _patch(out / _name(scene, seed), qc=r["qc"])
            print(json.dumps({k: r.get(k) for k in ("episode_id", "seed", "primitive", "target", "steps", "success", "done", "slip_mm", "drop_lag",
                                                     "oracle_collided", "max_disp_mm", "min_clearance_mm", "replay_dev_mm", "five_ratio", "literals", "qc", "retry", "accepted", "pace")}
                             | ({"allowance_verdict": r["allowance_verdict"]} if r.get("allowance_verdict") else {}), default=float))


DEFAULT_CANDIDATES = "carry_path=arc,profile;place_path=corner,profile"   # per key: the arc / corner planner, then the profile-shaped path
FIVE = ("n_steps", "cartesian_path_length", "avg_cartesian_jerk", "orientation_path_length", "sparc")
QC_WAIT = 20                      # steps from the release to the goal beyond which the drop is flagged (an object left hanging on a pad)


def _name(scene, seed):
    return scene.episode_id + (f"_s{seed}" if seed is not None else "")


def _patch(d, **kv):
    jp = d / "result.json"; doc = json.loads(jp.read_text()); doc.update(kv); jp.write_text(json.dumps(doc, default=float))


def qc_flags(r: dict) -> list:
    """Quality rules: failure / collision; vs the reference dataset any of the five metrics >= 1.2, two or more >= 1.1,
    three or more >= 1.0; an object released but the goal only after QC_WAIT steps; a target toppled (`toppled`)."""
    out = []
    if not r.get("done", r.get("success")):
        out.append("fail")
    if r.get("oracle_collided") and _allow_valid(r):
        out.append("allowed contact")                       # the oracle's verdict explained by the run's contact allowance
    elif r.get("oracle_collided"):
        out.append("collision" if (r.get("collision") or {}).get("cause", "robot") == "robot" else "scene collision")
    f = r.get("five_ratio") or {}
    if f:
        if any(f.get(k, 0) >= 1.2 for k in FIVE): out.append("ratio>=1.2")
        if sum(f.get(k, 0) >= 1.1 for k in FIVE) >= 2: out.append("2x ratio>=1.1")
        if sum(f.get(k, 0) >= 1.0 for k in FIVE) >= 3: out.append("3x ratio>=1.0")
    st = r.get("steps") or {}
    if st.get("released") and st.get("done") and st["done"] - st["released"] > QC_WAIT:
        out.append("release wait")
    if not _upright_ok(r):
        out.append("toppled")                               # a target that started upright ends >= TOPPLE_DEG (45 deg) tilted (runtime/upright.py;
    return out                                              # not accepted)


def _strict(a) -> bool:
    return bool(getattr(a, "strict", False))


def _failed(r: dict, strict: bool = False) -> bool:
    """Not an acceptable demonstration: goal not reached, or the collision rule tripped by the run itself (runtime/collision.py;
    a collision attributed to the scene, e.g. an object dropping in after the settle, is not retried). strict (--retry-strict,
    LIBERO-90): also a non-target object moved more than 0.5 mm or a clearance below -1 mm (_strict_bad)."""
    av = _allow_valid(r)
    if av is not None:                                     # a contact allowance (runtime/allowance.py; LIBERO-90): its own rule
        return not av or not _clear_ok(r) or not _upright_ok(r)
    return not r.get("accepted", r.get("success") and not r.get("oracle_collided")) or not _clear_ok(r) or (strict and _strict_bad(r))


def _allow_valid(r: dict):
    """Validity under the run's contact_allowance (runtime/allowance.verdict), None when the run has none (every four-suite run)."""
    if not r.get("contact_allowance"):
        return None
    from libero_generator.runtime.allowance import verdict
    v = r.get("allowance_verdict") or verdict(r)
    return bool(v["valid"])


def _with_verdict(r: dict, d) -> dict:
    """Record the allowance verdict in the run's result.json (allowance_verdict) when it has a contact_allowance."""
    if r.get("contact_allowance"):
        from libero_generator.runtime.allowance import verdict
        r["allowance_verdict"] = verdict(r); _patch(d, allowance_verdict=r["allowance_verdict"])
    return r


def _good(r: dict, strict: bool, oracle_only: bool = False) -> bool:
    """Candidate choice: success without collision (and, strict, the stricter rule); a run with a contact allowance by its verdict."""
    av = _allow_valid(r)
    if av is not None:
        return av and _clear_ok(r) and _upright_ok(r)
    return bool(r.get("success") and not r.get("oracle_collided") and _clear_ok(r) and _upright_ok(r) and not (strict and not oracle_only and _strict_bad(r)))


def _strict_bad(r: dict) -> bool:
    """The strict validity rule, beyond the oracle's rule: max non-target displacement > STRICT_DISP_MM or min clearance <
    STRICT_CLEARANCE_MM (runtime/suite_options)."""
    from libero_generator.runtime.suite_options import STRICT_CLEARANCE_MM, STRICT_DISP_MM
    return (r.get("max_disp_mm") or 0.0) > STRICT_DISP_MM or (r.get("min_clearance_mm") or 0.0) < STRICT_CLEARANCE_MM


def _upright_ok(r: dict) -> bool:
    """No target toppled (runtime/upright.py); True for a result without the check and whenever
    the gate is off (runtime.upright.gate_enabled: LG_UPRIGHT_GATE=on, off by default)."""
    from libero_generator.runtime.upright import gate_enabled
    return (not gate_enabled()) or bool((r.get("upright") or {}).get("ok", True))


def _clear_ok(r: dict) -> bool:
    """A hanging rim-held object (G-06's plate) that came closer than rim_hang_clear_min to a neighbour after the lift is not
    an acceptable demonstration; absent for every other run."""
    return bool((r.get("hang_clear") or {}).get("ok", True))


def run_fail_retries(scene, out, prm, ctrl, a, seed, spec, first, c_first=None):
    """A failed episode keeps its initial state; only the generator's own randomness (the variation seed)
    changes, up to --fail-retries times, into <out>_retry/. The first success replaces the stored episode (its directory
    name stays that of the requested seed; result.json `retry.used_seed` says which seed produced it); if every attempt
    fails, the original stays. Redrawing the scene instead would keep only the easy initial states."""
    import shutil
    st = _strict(a)
    attempts = [dict(seed=seed, success=bool(first.get("success")), collided=bool(first.get("oracle_collided")),
                     cause=(first.get("collision") or {}).get("cause"), **_strict_rec(first, st), **_krfb_rec(first))]
    best = None
    dst = out / _name(scene, seed)
    if _infeasible_for(first):                                  # proven from the geometry: another variation seed repeats it
        info = dict(used_seed=seed, attempts=attempts, rescued=False)
        _patch(dst, retry=info, skipped_retries=a.fail_retries); first["retry"] = info; first["skipped_retries"] = a.fail_retries
        return first, (c_first if c_first is not None else ctrl)
    for i in range(1, a.fail_retries + 1):
        s_i = (seed or 0) + 1000 * i
        oq = out.parent / f"{out.name}_retry"; oq.mkdir(parents=True, exist_ok=True)
        r, c_i = generate_kr(scene, oq, prm, ctrl, a, s_i, spec)
        attempts.append(dict(seed=s_i, success=bool(r.get("success")), collided=bool(r.get("oracle_collided")),
                             cause=(r.get("collision") or {}).get("cause"), **_strict_rec(r, st), **_krfb_rec(r)))
        if not _failed(r, st):
            best = (s_i, oq / _name(scene, s_i), r, c_i); break
    dst = out / _name(scene, seed)
    if best is None:
        _patch(dst, retry=dict(used_seed=seed, attempts=attempts, rescued=False)); first["retry"] = dict(used_seed=seed, attempts=attempts, rescued=False)
        return first, (c_first if c_first is not None else ctrl)
    shutil.rmtree(dst, ignore_errors=True); shutil.copytree(best[1], dst)
    info = dict(used_seed=best[0], attempts=attempts, rescued=True)
    _patch(dst, retry=info); r = best[2]; r["retry"] = info
    return r, best[3]


def _krfb_rec(r: dict) -> dict:
    """The rot_kr fallback's decision in a fail-retry attempt record (absent when it did not
    run)."""
    fb = r.get("rot_kr_fallback")
    return dict(rot_kr_fallback=dict(kept=fb["kept"])) if fb else {}


def _rank(r: dict) -> int:
    """2 = valid by the stricter rule, 1 = acceptable to the oracle's rule only (displacement / clearance over the stricter limits), 0 = failed."""
    av = _allow_valid(r)
    if av is not None:                                         # a contact allowance (LIBERO-90 open_close): its verdict decides
        return 2 if (av and _clear_ok(r)) else 0
    return 0 if _failed(r) else (1 if _strict_bad(r) else 2)


def _short(r: dict) -> dict:
    return dict(success=r.get("success"), oracle_collided=r.get("oracle_collided"), max_disp_mm=r.get("max_disp_mm"),
                min_clearance_mm=r.get("min_clearance_mm"), slip_mm=r.get("slip_mm"), geo=(r.get("five_ratio") or {}).get("geo_mean"))


def generate_kr(scene, out, prm, ctrl, a, seed, spec):
    """generate_one, and the rot_kr fallback (runtime/suite_options.RUN_OPTIONS, LIBERO-90 only): an attempt with the raised
    rotation feedback that is not valid by the stricter rule (_rank < 2: goal missed, oracle collision, non-target displacement >
    0.5 mm or clearance < -1 mm) is generated again with the SAME variation seed and the plain gain kr into <out>_krfb/; the kr
    run replaces it when it ranks higher. result.json `rot_kr_fallback` records both. Returns (result, ctrl used)."""
    import shutil
    from libero_generator.runtime import suite_options
    r = generate_one(scene, out, prm, ctrl, a, seed, spec)
    if not getattr(a, "krfb", False) or not suite_options.rot_kr_active(ctrl) or _rank(r) == 2:
        return r, ctrl
    if a.candidates and a.candidates != "none" and "rot_kr" in {kv.partition("=")[0] for kv in a.candidates.split(";")}:
        return r, ctrl                                         # the candidates already include the plain gain (open_close)
    c2 = suite_options.plain_kr(ctrl)
    oq = out.parent / f"{out.name}_krfb"; oq.mkdir(parents=True, exist_ok=True)
    r2 = generate_one(scene, oq, prm, c2, a, seed, spec)
    keep = _rank(r2) > _rank(r)
    info = dict(seed=seed, kept=keep, rot_kr=_short(r), kr=_short(r2))
    dst = out / _name(scene, seed)
    if keep:
        shutil.rmtree(dst, ignore_errors=True); shutil.copytree(oq / _name(scene, seed), dst)
        _patch(dst, rot_kr_fallback=info); r2["rot_kr_fallback"] = info
        return r2, c2
    _patch(dst, rot_kr_fallback=info); r["rot_kr_fallback"] = info
    return r, ctrl


def _strict_rec(r: dict, strict: bool) -> dict:
    """Extra attempt fields under --retry-strict (absent otherwise)."""
    extra = {"allowance_valid": _allow_valid(r)} if r.get("contact_allowance") else {}
    return dict(max_disp_mm=r.get("max_disp_mm"), min_clearance_mm=r.get("min_clearance_mm"), strict_bad=_strict_bad(r), **extra) if strict else extra


def _valid_as(r2: dict, r: dict) -> bool:
    """A paced run replaces the nominal one only when it is acceptable and not worse on the safety numbers (clearance at
    least min(-1 mm, nominal), non-target displacement at most max(0.5 mm, nominal))."""
    return (not _failed(r2) and bool(r2.get("success")) and not r2.get("oracle_collided")
            and (r2.get("min_clearance_mm") or 0.0) >= min(-1.0, r.get("min_clearance_mm") or 0.0)
            and (r2.get("max_disp_mm") or 0.0) <= max(0.5, r.get("max_disp_mm") or 0.0))


def _with(ctrl, ov: dict, steps=None):
    """A copy of ctrl with the overrides set where it has the field (a sequence: in its child dict, when one of its steps' execution
    parameters has the field); None when none applies."""
    import copy
    from libero_generator import primitives
    c2 = copy.deepcopy(ctrl); used = False
    for k, v in ov.items():
        if hasattr(c2, k):
            setattr(c2, k, v); used = True
        elif hasattr(c2, "child"):
            cls = [primitives.get(st["primitive"])[1] for st in (steps or []) if st.get("primitive")]
            if any(hasattr(cl(), k) for cl in cls):
                c2.child[k] = v; used = True
    return c2 if used else None


def _refine_over_steps(r2: dict, best: dict, cap: float) -> bool:
    """Does the refinement variant r2 break the task's steps cap: its steps ratio (five_ratio on a reference scene, else against the
    task's frozen pacing reference) above `cap` while it is longer than the current best?"""
    from libero_generator.runtime.pace import task_ratios
    n2, nb = (r2.get("five") or {}).get("n_steps"), (best.get("five") or {}).get("n_steps")
    if n2 is None or nb is None or n2 <= nb:
        return False
    rat = (r2.get("five_ratio") or {}).get("n_steps")
    if rat is None:
        rat = (task_ratios(r2.get("five"), r2.get("suite"), r2.get("task")) or {}).get("n_steps")
    return rat is not None and rat > cap


def run_refine(scene, out, prm, ctrl, a, seed, spec, r, variants, spec_args=None):
    """runtime/suite_options.refine: generate the episode once more per variant (the overrides added; same variation seed, same
    selected candidate) into <out>_refine<i>/; a variant replaces the episode when it is valid, no worse on the safety numbers
    (_valid_as) and its five-metric score relative to the current best is below 1 (the five metrics, no reference). Returns
    (result, execution parameters of the kept run); result.json `refine` records the attempts."""
    import copy, shutil
    from libero_generator.runtime import suite_options
    jerk_guard = suite_options.refine_jerk_guard(scene.suite)
    steps_max = suite_options.refine_steps_max(scene.suite, scene.task_name)
    used = (r.get("retry") or {}).get("used_seed", seed)
    a2 = copy.copy(a); a2.fail_retries = 0
    sel = r.get("selected")
    if sel:                                                    # the candidate mode chosen for the nominal run only
        a2.candidates = ";".join(f"{k}={v}" for k, v in zip(sel["key"].split("+"), sel["value"].split("+")))
    best, best_c, best_dir, tried = r, ctrl, None, []
    for i, ov in enumerate(variants):
        c2 = _with(ctrl, ov, (spec_args or {}).get("steps"))
        if c2 is None:
            continue
        oq = out.parent / f"{out.name}_refine{i}"; oq.mkdir(parents=True, exist_ok=True)
        r2 = generate_one(scene, oq, prm, c2, a2, used, spec)
        sc = candidate_score(r2, best)
        ok = _valid_as(r2, r) and sc < 1.0 - 1e-9
        if jerk_guard and ok:                                  # never keep a variant whose mean jerk is higher
            ok = (r2.get("five") or {}).get("avg_cartesian_jerk", float("inf")) <= (best.get("five") or {}).get("avg_cartesian_jerk", 0.0)
        capped = None
        if steps_max is not None and ok:                       # per-task steps cap (suite_options.TASK_REFINE_STEPS_MAX)
            capped = _refine_over_steps(r2, best, steps_max)
            ok = not capped
        tried.append(dict(set=ov, score=round(candidate_score(r2, r), 4), valid=_valid_as(r2, r), kept=bool(ok),
                          **({"steps_capped": True} if capped else {})))
        if ok:
            best, best_c, best_dir = r2, c2, oq / _name(scene, used)
    info = dict(tried=tried, kept=best_dir is not None)
    dst = out / _name(scene, seed)
    if best_dir is None:
        _patch(dst, refine=info); r["refine"] = info
        return r, ctrl
    shutil.rmtree(dst, ignore_errors=True); shutil.copytree(best_dir, dst)
    extra = {k: r[k] for k in ("retry",) if k in r}
    if sel:
        extra["selected"] = sel
    _patch(dst, refine=info, **extra); best.update(extra); best["refine"] = info
    return best, best_c


def run_pace(scene, out, prm, ctrl, a, seed, spec, r):
    """runtime/pace.py: when the rule fires, regenerate the episode (same variation seed, same selected candidate) with the
    acceleration limit scaled into <out>_pace/ and keep it in out/ when valid; result.json `pace` records the decision."""
    import copy, shutil
    from libero_generator.runtime.pace import pace_factor, pace_ratios
    mode = getattr(ctrl, "pace_ref", "scene")
    rat, pp = pace_ratios(r, mode)
    f = pace_factor(rat, pp)
    if f is None:
        return r
    used = (r.get("retry") or {}).get("used_seed", seed)
    p2, c2 = copy.deepcopy(prm), copy.deepcopy(ctrl)
    p2.a_max = prm.a_max * f
    if getattr(c2, "lower_a_max", None) is not None:
        c2.lower_a_max = c2.lower_a_max * f                    # pick_and_drop into a lowered compartment plans with this one
    if getattr(c2, "lower_a_max_shallow", None) is not None:
        c2.lower_a_max_shallow = c2.lower_a_max_shallow * f    # (or this one, a shallow compartment)
    a2 = copy.copy(a)
    sel = r.get("selected")
    if sel:                                                    # the candidate mode chosen for the nominal run only
        a2.candidates = ";".join(f"{k}={v}" for k, v in zip(sel["key"].split("+"), sel["value"].split("+")))
    a2.fail_retries = 0
    oq = out.parent / f"{out.name}_pace"; oq.mkdir(parents=True, exist_ok=True)
    r2 = generate_one(scene, oq, p2, c2, a2, used, spec)
    keep = _valid_as(r2, r)
    fr, fr2 = r.get("five_ratio") or {}, r2.get("five_ratio") or {}
    info = dict(factor=round(f, 4), a_max=p2.a_max, kept=keep, seed=used, ref=mode,
                **({"ref_ratios": rat} if mode == "task" else {}),
                nominal={k: fr.get(k) for k in FIVE + ("geo_mean",)}, paced={k: fr2.get(k) for k in FIVE + ("geo_mean",)},
                paced_valid=dict(success=r2.get("success"), oracle_collided=r2.get("oracle_collided"), max_disp_mm=r2.get("max_disp_mm"),
                                 min_clearance_mm=r2.get("min_clearance_mm")))
    dst = out / _name(scene, seed)
    if keep:
        shutil.rmtree(dst, ignore_errors=True); shutil.copytree(oq / _name(scene, used), dst)
        extra = {k: r[k] for k in ("retry",) if k in r}
        if sel:
            extra["selected"] = sel; r2["selected"] = sel
        _patch(dst, pace=info, **extra); r2.update(extra); r2["pace"] = info
        return r2
    _patch(dst, pace=info); r["pace"] = info
    return r


def generate_one(scene, out, prm, ctrl, a, seed, spec):
    from libero_generator.runtime.episode import run_episode
    if a.candidates and a.candidates != "none":
        return run_candidates(scene, out, prm, ctrl, a, seed, spec)
    return _with_verdict(_run_episode(scene, out, prm, ctrl, not a.no_render, place=not a.no_place, seed=seed, spec=spec), out / _name(scene, seed))


def _run_episode(scene, out, prm, ctrl, render, place=True, seed=None, spec=None):
    """runtime.episode.run_episode; a planning rejection proven from the geometry before any motion (common.infeasible.
    PlanningInfeasible, e.g. insert's height-window pre-check) is a failed attempt: a minimal result.json (success False,
    `infeasible` = the proof's numbers, no log.npz) instead of the process aborting."""
    from libero_generator.common.infeasible import PlanningInfeasible
    from libero_generator.runtime.episode import run_episode
    from libero_generator.tasks import resolve
    try:
        return run_episode(scene, out, prm, ctrl, render, place=place, seed=seed, spec=spec)
    except PlanningInfeasible as ex:
        sp = spec or resolve(scene.bddl_text)
        r = dict(episode_id=scene.episode_id, suite=scene.suite, task=scene.task_name, primitive=sp.primitive, seed=seed,
                 success=False, done=False, oracle_collided=False, accepted=False, max_disp_mm=None, min_clearance_mm=None, five=None,
                 five_ratio=None, steps=None, infeasible=ex.info)
        d = out / _name(scene, seed); d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(r, indent=1, default=float))
        return r


def _infeasible_for(r: dict, keys=()) -> bool:
    """r failed on a deterministic planning rejection that a run changing only `keys` (candidate override keys; none = a
    fail-retry, which changes the variation seed only) would repeat exactly."""
    inf = r.get("infeasible")
    return bool(inf) and not (set(keys) & set(inf.get("depends_on") or {}))


def run_qc(scene, out, prm, ctrl, a, seed, spec):
    """Generate; while flagged, regenerate with variation seed + 1000 i into <out>_qc/, keep the best attempt in out/."""
    import shutil
    rows = []
    for i in range(a.qc_retries + 1):
        s_i = seed + 1000 * i
        oq = out if i == 0 else out.parent / f"{out.name}_qc"; oq.mkdir(parents=True, exist_ok=True)
        r = generate_one(scene, oq, prm, ctrl, a, s_i, spec); rows.append((s_i, oq / _name(scene, s_i), r, qc_flags(r)))
        if not rows[-1][3]:
            break
    ref = rows[0][2]
    best = min(rows, key=lambda x: (len(x[3]), candidate_score(x[2], ref)))
    dst = out / _name(scene, seed)
    if best[1] != dst:
        shutil.rmtree(dst, ignore_errors=True); shutil.copytree(best[1], dst)
    qc = dict(flags=best[3], used_seed=best[0], attempts=[dict(seed=s_i, flags=f, score=round(candidate_score(r, ref), 4)) for s_i, _, r, f in rows])
    _patch(dst, qc=qc); r = best[2]; r["qc"] = qc
    return r


def candidate_score(r: dict, ref: dict) -> float:
    """Geometric mean of the five metrics relative to a reference candidate (|SPARC|; smaller is better)."""
    import math
    f, g = r.get("five") or {}, ref.get("five") or {}
    vals = [abs(f[k]) / max(abs(g[k]), 1e-12) for k in FIVE if k in f and k in g]
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals)) if vals else float("inf")


PLUNGE_BLIND = {"carry_path", "place_path"}   # carry_path is ignored by the plunge transport, place_path is pick_and_place's


def _lowered(r: dict) -> bool:
    """Did the run release into a compartment through the lowered (plunge) transport (skills.lift_arc_drop)?"""
    lw = ((r.get("transport") or {}).get("checks") or {}).get("lower") or {}
    return bool(lw.get("lowered")) and (r.get("transport") or {}).get("mode") == "plunge"


def run_candidates(scene, out, prm, ctrl, a, seed, spec):
    """Generate the episode once per candidate value into <out>_cand/<value>/ and keep the best in out/."""
    import copy, shutil
    from libero_generator.runtime import strategy, suite_options
    from libero_generator.runtime.episode import run_episode
    specs = [kv.partition("=") for kv in a.candidates.split(";")]
    keys = [k for k, _, _ in specs]; cols = [vs.split(",") for _, _, vs in specs]
    assert len({len(c) for c in cols}) == 1, "--candidates: every key needs the same number of values"
    key = "+".join(keys)
    rows = []; skipped = []
    for vals in zip(*cols):
        p2, c2 = copy.deepcopy(prm), copy.deepcopy(ctrl)
        for k, v in zip(keys, vals):
            try:
                val = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                val = v
            tgts = [t for t in (p2, c2) if hasattr(t, k)]
            if not tgts and hasattr(c2, "child"):
                c2.child[k] = val
            for t in tgts:
                setattr(t, k, val)
        v = "+".join(vals)
        oc = out.parent / f"{out.name}_cand" / v; oc.mkdir(parents=True, exist_ok=True)   # beside the tag (keeps its listing clean)
        if rows and _infeasible_for(rows[0][2], keys):
            skipped.append(v); continue  # the first candidate's rejection is proven from the geometry, these keys do not enter it
        rows.append((v, oc, _with_verdict(_run_episode(scene, oc, p2, c2, not a.no_render, place=not a.no_place, seed=seed, spec=spec),
                                          oc / _name(scene, seed))))
        early = os.environ.get("LG_CAND_EARLY", "off").lower()        # attempt budget for the candidate loop:
        if early in ("valid", "first") and _good(rows[-1][2], _strict(a)):   # 'valid': stop at the first valid candidate;
            skipped += [v_ for v_ in ("+".join(vs) for vs in zip(*cols)) if v_ not in [x[0] for x in rows]]; break   # 'first':
        if early == "first" and len(rows) == 1 and not _good(rows[0][2], _strict(a)):   # also no other candidate once the
            skipped += [v_ for v_ in ("+".join(vs) for vs in zip(*cols)) if v_ not in [x[0] for x in rows]]; break   # first failed
        if len(rows) == 1 and (_lowered(rows[0][2]) or rows[0][2].get("primitive") == "insert") and set(keys) <= PLUNGE_BLIND:
            break                       # a lowered release plans the plunge transport, which these keys do not change: the next
                                        # candidates would repeat the first one exactly (LIBERO-90 caddy); insert alone
                                        # (LIBERO-90 shelf; L-10 runs it inside a sequence) reads neither key
    strict = _strict(a)
    valid = [x for x in rows if _good(x[2], strict)]
    if strict and not valid:                                            # nothing strictly valid: the oracle-valid ones, as without strict
        valid = [x for x in rows if _good(x[2], strict, oracle_only=True)]
    ok = valid or rows
    ref = rows[0][2]
    scores = {str(v): round(candidate_score(r, ref), 4) for v, _, r in rows}
    best = min(ok, key=lambda x: candidate_score(x[2], ref))
    prefer = None
    st = {} if a.no_suite_options else suite_options.strategy(scene.suite)
    if st.get("cand_prefer") and len(rows) > 1:                 # one candidate family per task (runtime/strategy.py; LIBERO-90)
        pref = strategy.preferred(scene.suite, scene.task_name, key)
        best, why = strategy.prefer(valid, best, pref, lambda x: candidate_score(x[2], ref), st.get("cand_prefer_tol"),
                                    box=not strategy.strict(scene.suite, scene.task_name, key))
        if pref is not None:
            prefer = dict(value=pref, reason=why)
    name = _name(scene, seed)
    dst = out / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(best[1] / name, dst)
    r = best[2]; r["selected"] = dict(key=key, value=str(best[0]), scores=scores,
                                    ok={str(v): (bool(x.get("success") and not x.get("oracle_collided") and _clear_ok(x)) if _allow_valid(x) is None
                                                 else _allow_valid(x) and _clear_ok(x)) for v, _, x in rows},
                                    **({"prefer": prefer} if prefer is not None else {}),
                                    **({"skipped_candidates": skipped} if skipped else {}))
    _patch(dst, selected=r["selected"])
    return r


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    main()
