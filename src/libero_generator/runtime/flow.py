"""One generation for one scene, as scripts/generate.py runs it: the option files, the argument namespace, the per-episode set-up
and the per-seed flow (candidates, fail-retries, refinement / pacing where the suite has them, quality flags).

Used by scripts/make_demos.py. The scene's suite may be an absolute BDDL directory; `suite` and `task_name` are passed explicitly
so that suite-scoped options resolve for the real suite when there is one.
"""
from __future__ import annotations

import ast
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CONFIG = ("ops/recipe/options.txt", "ops/recipe/task_options.txt")      # the four-suite configuration (scripts/recipe.sh)


def options(config=CONFIG) -> tuple[list, list]:
    """(--set items, --set-task items) of the configuration files (options.txt: key=value tokens; task_options.txt: `--set-task` then TASK:key=value)."""
    sets, set_task = [], []
    for f in config:
        toks = (REPO / f).read_text().split()
        if toks and toks[0] == "--set-task":
            set_task += toks[1:]
        else:
            sets += toks
    return sets, set_task


def run_args(**kw) -> Namespace:
    """scripts/generate.py's argument namespace with its defaults (+ the recipe's --no-render --set-lenient)."""
    import generate as GEN
    a = Namespace(no_render=True, no_place=False, seeds=None, set=[], set_lenient=True, set_task=[], candidates=GEN.DEFAULT_CANDIDATES,
                  qc_retries=0, fail_retries=3, no_suite_options=False, spec=None, pace="auto", retry_strict="auto", refine="auto")
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def configure(suite: str, task_name: str, tid: str, spec, a: Namespace):
    """scripts/generate.py main()'s per-episode set-up (strict / rot_kr fallback / candidates / PlanParams + execution parameters, suite and task
    options, --set and --set-task), with the REAL suite and task name (the scene's suite is the BDDL dir). Returns (prm, ctrl)."""
    import generate as GEN
    from libero_generator import primitives
    from libero_generator.common.params import PlanParams
    from libero_generator.runtime import suite_options
    name, spec_args = spec.primitive, spec.args
    a.strict = a.retry_strict == "on" or (a.retry_strict == "auto" and not a.no_suite_options
                                           and bool(suite_options.run_option(suite, "retry_strict", False)))
    a.krfb = not a.no_suite_options and bool(suite_options.run_option(suite, "rot_kr_fallback", False))
    cand0 = getattr(a, "cand0", a.candidates); a.cand0 = cand0; a.candidates = cand0
    sc_cand = None if a.no_suite_options else suite_options.candidates(suite, name, spec_args)
    if sc_cand and cand0 == GEN.DEFAULT_CANDIDATES and not ({kv.split("=", 1)[0] for kv in a.set} & {kv.split("=", 1)[0] for kv in sc_cand.split(";")}):
        a.candidates = sc_cand
    if name == "sequence":
        from libero_generator.sequences import SequenceParams as ctrl_cls
    else:
        _, ctrl_cls = primitives.get(name)
    prm, ctrl = PlanParams(), ctrl_cls()
    if not a.no_suite_options:
        suite_options.apply(suite, prm, ctrl)
        suite_options.apply_task(suite, task_name, prm, ctrl)
        suite_options.apply_task_options(suite, task_name, prm, ctrl)
    for kv in a.set + [t.split(":", 1)[1] for t in a.set_task if t.split(":", 1)[0] == tid]:
        k, v = kv.split("=", 1)
        try:
            val = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            val = v
        tgts = [t for t in (prm, ctrl) if hasattr(t, k)]
        if not tgts and hasattr(ctrl, "child"):
            ctrl.child[k] = val; continue
        if not tgts and a.set_lenient:
            continue
        if not tgts:
            raise SystemExit(f"--set {k}: no such PlanParams or {ctrl_cls.__name__} field")
        for tgt in tgts:
            cur = getattr(tgt, k)
            setattr(tgt, k, val if (val is None or isinstance(val, (str, tuple)) or cur is None) else (type(cur)(val) if not isinstance(cur, bool) else bool(val)))
    return prm, ctrl


def generate_scene(scene, suite: str, task_name: str, tid: str, runs: Path, a: Namespace, seed=None, spec=None) -> dict:
    """scripts/generate.py's per-seed flow for one scene (candidates, fail-retries, refinement / pacing when the suite has
    them, qc flags). `spec` overrides the TaskSpec resolved from the BDDL (an alternative chain for the same goal).
    Returns the result dict (result.json of runs/<episode_id>[_s<seed>])."""
    import generate as GEN
    from libero_generator.runtime import pace, suite_options
    from libero_generator.tasks import resolve
    used = spec if spec is not None else resolve(scene.bddl_text)
    prm, ctrl = configure(suite, task_name, tid, used, a)
    runs.mkdir(parents=True, exist_ok=True)
    r, c_used = GEN.generate_kr(scene, runs, prm, ctrl, a, seed, spec)
    if a.fail_retries and GEN._failed(r, GEN._strict(a)):
        r, c_used = GEN.run_fail_retries(scene, runs, prm, ctrl, a, seed, spec, r, c_used)
    variants = [] if (a.no_suite_options or a.refine == "off") else suite_options.refine(suite, used.primitive)
    if variants and not GEN._failed(r, GEN._strict(a)):
        r, c_used = GEN.run_refine(scene, runs, prm, c_used, a, seed, spec, r, variants, used.args)
    if pace.applies(c_used, r.get("primitive") or used.primitive, a.pace) and not GEN._failed(r, GEN._strict(a)):
        r = GEN.run_pace(scene, runs, prm, c_used, a, seed, spec, r)
    r["qc"] = dict(flags=GEN.qc_flags(r))
    GEN._patch(runs / GEN._name(scene, seed), qc=r["qc"])
    return r


SUMMARY_KEYS = ("primitive", "release", "success", "done", "oracle_collided", "max_disp_mm", "min_clearance_mm", "replay_dev_mm", "accepted", "five", "five_ratio",
                "reference_success", "reference_steps", "selected", "retry", "qc", "pace", "refine", "collision", "infeasible", "skipped_retries")
