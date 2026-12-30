"""Make demonstrations for one task: a BDDL file and initial states in, accepted demonstrations (npz) out. Runs inside the
simulation environment.

    python scripts/make_demos.py --example examples/<task> --camera 256 --out DIR
    python scripts/make_demos.py --bddl TASK.bddl --inits INIT_0.npz INIT_1.npz ... --out DIR --n 5 [--options OPTIONS.json]

The inputs are checked before the first attempt (BDDL, initial states, options, the acceptance oracle, the model signature).
One attempt is one (initial state, variation seed): the generation, then an open-loop replay of the float32 actions in a
fresh environment, which must reach the goal at the same step without a collision. Accepted episodes are written to
DIR/npz/<episode>.npz, every decision to DIR/records/<name>.jsonl; calling again with the same DIR continues the task.
Formats, flags, reject reasons, budgets and resuming: docs/custom_tasks.md; exit statuses: --help.
"""
from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import difflib
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402,F401  (src/ and vendor/ on sys.path)

for _k, _v in (("LG_RELEASE_TAIL", "on"), ("LG_UPRIGHT_GATE", "on"), ("LG_POSED_PRUNE", "on")):
    os.environ.setdefault(_k, _v)          # before the package is imported: several modules read these at import time

ATTEMPT_TIMEOUT_S = 600
ZERO_ACC_WALL_S = 3600        # a task with 0 accepted after this much attempt wall time stops (excluded_time)
TASK_WALL_S = 3 * 3600        # one call stops after this much attempt wall time of its own (wall_cap; --wall-cap)
REPEAT_ERROR_N = 2            # consecutive attempts ending with the same exception: the cause is not the (state, seed)
SALVAGE_EXPORT_S = 300        # wall time left for the export / acceptance of a salvaged run
GOAL_AT_START_STEPS = 1       # a run whose goal holds after this many actions: the goal held in the initial state (goal_at_start)
HELD_REST_DEG = 10.0          # a held target that body-z cannot judge must end within this of its rest pose
HELD_TILT_EXEMPT = ("plate",)  # objects carried on their edge by design: a held plate tilted at the end is not toppled
REFERENCE_CONTROL_FREQ = 20   # the control rate the planner and the shipped records are made for; another rate is a warning
RECORDED_MAX_STEPS = 300      # the episode step budget of records that do not name one (`max_steps` absent)
INTERRUPT_RETRY_S = 1         # an interrupt whose exception was swallowed is raised again after this many seconds


class Timeout(BaseException):
    """The attempt wall cap. Not an Exception: a broad `except Exception` in the planner, the oracle or the simulator must not
    swallow it, or the attempt would go on without a limit."""


class TaskInputError(ValueError):
    """The inputs of a task cannot be used: an invalid BDDL or initial-state file, options that cannot be applied, or records
    of another task under the same name. Raised before any attempt; main() answers it with exit status 2."""


class Interrupted(BaseException):
    """SIGINT / SIGTERM during an attempt. Not an Exception, for the reason given for Timeout."""


# The interrupt state of this process. `sig`: the signal received (None: none). `live`: an attempt is running and may be
# aborted by raising Interrupted; outside an attempt, and while a demonstration is written, the signal only sets `sig`.
_INT = dict(sig=None, live=False)


def _on_signal(signum, _frame):
    """SIGINT / SIGTERM handler (installed by main). An exception raised while a destructor runs is ignored by Python, so one
    raise is not reliable: the signal is remembered, the task loop reads it between attempts, and while an attempt is running
    the alarm raises Interrupted again every INTERRUPT_RETRY_S seconds until the attempt has ended."""
    _INT["sig"] = signum
    if _INT["live"]:
        signal.alarm(INTERRUPT_RETRY_S)
        raise Interrupted(signum)


def _alarm(*_):
    if _INT["sig"] is not None:                          # the alarm of a pending interrupt, not the attempt's wall cap
        if _INT["live"]:
            signal.alarm(INTERRUPT_RETRY_S)
            raise Interrupted(_INT["sig"])
        return
    raise Timeout("attempt timeout")


def step_budget() -> int:
    """The episode step budget of this process (LG_MAX_STEPS, default 300). The oracle module parses the variable when it is
    imported and raises a ValueError that names it and the allowed range: that is a refusal (TaskInputError), and it must be
    asked here before anything else imports the oracle, or the same error would surface inside an unrelated check."""
    try:
        from libero_cleaner.oracle import episode_oracle
    except ValueError as e:
        raise TaskInputError(str(e)) from None
    return int(episode_oracle.MAX_STEPS)


def environment_settings(camera=None, env_seed=None, control_freq=None) -> dict:
    """The camera size, seed and control rate of the environments of this process (LG_CAMERA, LG_ENV_SEED, LG_CONTROL_FREQ),
    after the given values (--camera, --env-seed, --control-freq) replaced the variables' (docs/configuration.md). A bad
    value is a refusal (TaskInputError)."""
    try:
        from libero_cleaner.oracle import episode_oracle
        for attr, name, value in (("CAMERA", "LG_CAMERA", camera), ("ENV_SEED", "LG_ENV_SEED", env_seed), ("CONTROL_FREQ", "LG_CONTROL_FREQ", control_freq)):
            if value is not None:
                setattr(episode_oracle, attr, episode_oracle.int_setting(name, value)); os.environ[name] = str(int(value))
    except ValueError as e:
        raise TaskInputError(str(e)) from None
    return dict(camera=int(episode_oracle.CAMERA), env_seed=int(episode_oracle.ENV_SEED), control_freq=int(episode_oracle.CONTROL_FREQ))


def check_oracle() -> None:
    """The frozen-oracle check (libero_cleaner.oracle.assert_frozen) as a refusal: no record for this platform, or a live
    fingerprint that differs from the frozen one (an image built from other revisions, an edited file). Called before the
    first environment is built, so that no model signature is frozen from an environment that fails it."""
    from libero_cleaner.oracle import assert_frozen
    try:
        assert_frozen()
    except RuntimeError as e:
        raise TaskInputError(f"the acceptance oracle check failed: {e}") from None


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def append_record(path, rec):
    """One JSON line per decision. When the file ends in a partial line (a process killed during a write), the record starts
    on a new line, so it is not lost together with the partial one."""
    from libero_generator.export.npz import json_default
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lead = ""
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END); lead = "" if f.read(1) == b"\n" else "\n"
    with open(path, "a") as f:
        f.write(lead + json.dumps(rec, default=json_default, ensure_ascii=False) + "\n")


INIT_KEYS = ("init_state", "fixture_names", "fixture_pos", "fixture_quat")


def load_init(path):
    """(init_state float64, {fixture: (pos, quat)}) of one initial-state file; TaskInputError names what is wrong with it."""
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        raise TaskInputError(f"{path}: not a readable npz file ({type(e).__name__}: {e})") from None
    files = getattr(z, "files", None)
    if files is None:
        raise TaskInputError(f"{path}: not an npz archive")
    missing = [k for k in INIT_KEYS if k not in files]
    if missing:
        raise TaskInputError(f"{path}: missing {missing}; an initial-state file holds {list(INIT_KEYS)}")
    try:
        st, names, pos, quat = (z[k] for k in INIT_KEYS)
    except Exception as e:  # noqa: BLE001
        raise TaskInputError(f"{path}: cannot read the arrays ({type(e).__name__}: {e})") from None
    if st.ndim != 1 or st.size < 2 or st.dtype.kind != "f" or not np.isfinite(st).all():
        raise TaskInputError(f"{path}: init_state must be a non-empty one-dimensional float array of finite numbers "
                             f"(time, joint positions, joint velocities); got shape {st.shape}, dtype {st.dtype}")
    k = len(names)
    if names.ndim != 1 or pos.shape != (k, 3) or quat.shape != (k, 4):
        raise TaskInputError(f"{path}: fixture_names ({names.shape}), fixture_pos ({pos.shape}) and fixture_quat ({quat.shape}) "
                             f"must be (k,), (k, 3) and (k, 4)")
    if k and not (pos.dtype.kind == "f" and quat.dtype.kind == "f" and np.isfinite(pos).all() and np.isfinite(quat).all()):
        raise TaskInputError(f"{path}: fixture_pos and fixture_quat must be float arrays of finite numbers")
    fx = {str(n): (np.asarray(p, float), np.asarray(q, float)) for n, p, q in zip(names, pos, quat)}
    return np.asarray(st, np.float64), fx


def load_inits(states) -> dict:
    """{state index: (init_state, fixtures)} of [(state index, file)], every file checked (load_init) and all of them describing
    the same scene: one state length and one set of fixtures."""
    if not states:
        raise TaskInputError("no initial-state file given")
    inits = {s: load_init(p) for s, p in states}
    (s0, p0) = states[0]; n0 = len(inits[s0][0]); f0 = sorted(inits[s0][1])
    for s, p in states[1:]:
        if len(inits[s][0]) != n0:
            raise TaskInputError(f"{p}: init_state has {len(inits[s][0])} values, {p0} has {n0}; the initial states of one task "
                                 f"belong to one scene")
        if sorted(inits[s][1]) != f0:
            raise TaskInputError(f"{p}: fixtures {sorted(inits[s][1])} differ from those of {p0} {f0}")
    return inits


def check_bddl(bddl) -> None:
    """Refuse a BDDL whose defect no (state, seed) can change, before any attempt: unbalanced parentheses, no problem / goal,
    or a name in the goal or in :obj_of_interest that the problem does not define. The environment would otherwise raise the same
    KeyError inside every attempt. Names a goal may use: the objects, the fixtures and the regions as `<target>_<region>`."""
    from libero_generator.tasks import bddl as B
    name = Path(bddl).name
    try:
        text = B.read(bddl)
    except (OSError, UnicodeDecodeError) as e:
        raise TaskInputError(f"{bddl}: the BDDL file cannot be read ({type(e).__name__}: {e})") from None
    depth = 0
    for t in re.findall(r"\(|\)|[^\s()]+", re.sub(r";[^\n]*", "", text)):
        depth += (t == "(") - (t == ")")
        if depth < 0:
            raise TaskInputError(f"{name}: not a BDDL problem: a ')' closes nothing")
    if depth:
        raise TaskInputError(f"{name}: not a BDDL problem: {depth} '(' are never closed (a truncated file?)")
    tree = B.parse_sexp(text)
    if not tree or not isinstance(tree[0], list) or not tree[0] or str(tree[0][0]).lower() != "define" or B._find(tree, "problem") is None:
        raise TaskInputError(f"{name}: not a BDDL problem: `(define (problem ...) ...)` expected")

    def typed(head):                                     # `a b - type c - type` -> [a, b, c]
        node = B._find(tree, head) or [head]; out = []; skip = False
        for t in node[1:]:
            if skip or t == "-" or isinstance(t, list):
                skip = (t == "-")
            else:
                out.append(str(t))
        return out
    objects, fixtures = typed(":objects"), typed(":fixtures")
    regions = []
    for r in (B._find(tree, ":regions") or [":regions"])[1:]:
        tgt = B._find(r, ":target") if isinstance(r, list) and r else None
        if tgt is not None and len(tgt) > 1:
            regions.append(f"{tgt[1]}_{r[0]}")
    known = set(objects) | set(fixtures) | set(regions)

    def unknown(what, x):
        near = difflib.get_close_matches(x, sorted(known), n=1)
        return TaskInputError(f"{name}: {what} names `{x}`, which the problem does not define" + (f" (did you mean `{near[0]}`?)" if near else "")
                              + f". Defined: objects {objects}, fixtures {fixtures}, regions {regions}")
    lits = B.goal_literals(text)
    if not lits:
        raise TaskInputError(f"{name}: the problem has no goal: `(:goal (And (<Predicate> <object> ...) ...))` expected")
    for lit in lits:
        shown = "(" + " ".join(lit) + ")"
        if len(lit) < 2 or any(x.startswith("[") for x in lit):
            raise TaskInputError(f"{name}: the goal literal {shown} is not `(<Predicate> <name> ...)`; a goal is one literal or a "
                                 f"conjunction `(And ...)` of literals")
        for x in lit[1:]:
            if x not in known:
                raise unknown(f"the goal literal {shown}", x)
    interest = [str(x) for x in (B._find(tree, ":obj_of_interest") or [":obj_of_interest"])[1:]]
    for x in interest:
        if x not in known:
            raise unknown(":obj_of_interest", x)
    # The oracle reads the block with this pattern (EpisodeOracle.__init__): anywhere else it finds no name, no object is exempt
    # from the collision rule and every attempt ends as a `collision`.
    m = re.search(r"\(:obj_of_interest(.*?)\)\s*\(:init", re.sub(r";[^\n]*", "", text), re.S)
    if interest and (m is None or set(m.group(1).split()) != set(interest)):
        raise TaskInputError(f"{name}: the `(:obj_of_interest ...)` block must stand directly before `(:init ...)`, as in the LIBERO "
                             f"files: the acceptance oracle reads it only there, and without it no object may move")
    for lit in lits:                                     # the object an On / In literal moves must be allowed to move
        if lit[0].lower() in ("on", "in") and lit[1] in objects and lit[1] not in interest:
            raise TaskInputError(f"{name}: the goal literal ({' '.join(lit)}) moves `{lit[1]}`, which `:obj_of_interest` does not "
                                 f"list (it lists {interest}). Only the listed objects may move more than 1 mm, so every attempt "
                                 f"would end as a `collision`: add `{lit[1]}` to `:obj_of_interest` (docs/custom_tasks.md)")


def option_classes() -> list:
    """One instance of every parameter class an option can reach: the planner's PlanParams, the execution parameters of every
    registered primitive and the sequence layer's SequenceParams."""
    from libero_generator import primitives
    from libero_generator.common.params import PlanParams
    from libero_generator.sequences import SequenceParams
    return [PlanParams(), SequenceParams()] + [ctrl_cls() for _, ctrl_cls in primitives.REGISTRY.values()]


def check_item(kv: str, flag: str, prm=None, ctrl=None, classes=None) -> None:
    """One key=value item against the parameters, the way runtime/flow.configure resolves it: the key is looked up on the
    task's PlanParams and execution parameters (`prm`, `ctrl`); a sequence passes any other key on to its steps; every other
    key is skipped without a word (the base configuration carries the options of all primitives). Refused here:
    - a key that no parameter class has at all (it could never have an effect: a typing error);
    - a value of the wrong kind for a parameter it reaches (the task's own, or a step's for a sequence): a word, None, a
      tuple or a truth value in a numeric field, and None in a field that is neither optional nor None by default.
      configure would store such a value as it is and the planner would fail on it in every attempt."""
    k, v = kv.split("=", 1)
    classes = option_classes() if classes is None else classes
    if not any(hasattr(c, k) for c in classes):
        names = sorted({f.name for c in classes for f in dataclasses.fields(c)})
        near = difflib.get_close_matches(k.strip(), names, n=1)
        raise TaskInputError(f"{flag} item `{kv}`: no parameter is named `{k}`" + (f" (did you mean `{near[0]}`?)" if near else "")
                             + "; the parameters are the fields of PlanParams, of the primitives' CtrlParams and of SequenceParams")
    try:
        val = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        val = v
    reached = [t for t in (prm, ctrl) if t is not None and hasattr(t, k)]
    if not reached and ctrl is not None and hasattr(ctrl, "child"):          # a sequence: the key goes to the steps that have it
        reached = [c for c in classes if hasattr(c, k)]
    for tgt in reached:
        fld = {f.name: f for f in dataclasses.fields(tgt)}.get(k) if dataclasses.is_dataclass(tgt) else None
        if fld is None:
            continue
        cur = fld.default if fld.default is not dataclasses.MISSING else fld.default_factory()   # (tgt may hold the item already)
        num = isinstance(cur, (int, float)) and not isinstance(cur, bool)
        if val is None:
            if cur is not None and "None" not in str(fld.type) and "Optional" not in str(fld.type):
                raise TaskInputError(f"{flag} item `{kv}` cannot be applied: `{k}` (default {cur!r}) does not take None")
        elif num and (isinstance(val, (str, tuple, list, dict, set, bool)) or not isinstance(val, (int, float))):
            # (a switch may take a word: some name a mode)
            raise TaskInputError(f"{flag} item `{kv}` cannot be applied: `{k}` is a number (default {cur!r}), `{v}` is not")


def check_options(bddl: Path, tid: str, a_gen, spec=None):
    """Refuse, before any attempt, a goal no primitive covers and options that cannot be applied: the resolution of the goal
    (tasks/resolve.py) and the per-episode set-up of the generator (runtime/flow.configure) are run once on a copy of the
    argument namespace, and every item of this task is checked against the parameters (check_item). All of it depends only
    on the BDDL and the options, so a failure would repeat in every attempt."""
    from libero_generator.runtime import flow as RG
    from libero_generator.tasks import resolve
    items = [(kv, "--set") for kv in a_gen.set] + [(t.split(":", 1)[1], "--set-task") for t in a_gen.set_task
                                                    if ":" in t and t.split(":", 1)[0] == tid]
    for kv, flag in items:
        if "=" not in kv or not kv.split("=", 1)[0].strip():
            raise TaskInputError(f"{flag} item `{kv}` is not key=value")
    if spec is None:
        try:
            spec = resolve(Path(bddl).read_text())
        except Exception as e:  # noqa: BLE001  (NotImplementedError: no rule; anything else: a goal the rules cannot read)
            raise TaskInputError(f"{Path(bddl).name}: the goal is not supported ({type(e).__name__}: {e})") from None

    def configure(a):
        return RG.configure(str(Path(bddl).parent), Path(bddl).stem, tid, spec, a)
    try:
        prm, ctrl = configure(copy.copy(a_gen))
    except (Exception, SystemExit) as e:  # noqa: BLE001
        bare = copy.copy(a_gen); bare.set = []; bare.set_task = []
        configure(bare)                                  # fails without any item: not an option's fault, it propagates as it is
        for kv, flag in items:                           # name the item: each one alone on the defaults
            one = copy.copy(a_gen); one.set = [kv]; one.set_task = []
            try:
                configure(one)
            except (Exception, SystemExit) as e1:  # noqa: BLE001
                raise TaskInputError(f"{flag} item `{kv}` cannot be applied ({type(e1).__name__}: {e1}): the value must have the "
                                     f"type of the parameter's default") from None
        raise TaskInputError(f"the options cannot be applied to this task ({type(e).__name__}: {e}); check --config, --options, "
                             f"--set and --set-task") from None
    classes = option_classes()
    for kv, flag in items:
        check_item(kv, flag, prm, ctrl, classes)


def options_sha16(a_gen) -> str:
    """A digest of the option items of a call (configuration, --options, --set, --set-task), written into the header and
    resume records: a later call into the same output says when its options are other ones."""
    items = [list(map(str, getattr(a_gen, k, None) or [])) for k in ("set", "set_task")]
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def default_name(bddl) -> str:
    """`RU-T-<dddd>`: four decimal digits from the sha256 of the BDDL file name (without the extension)."""
    return f"RU-T-{int(hashlib.sha256(Path(bddl).stem.encode()).hexdigest(), 16) % 10000:04d}"


def read_records(log) -> list:
    """The records of a records file; a line that is not JSON (the last line of a killed process) is skipped with a message."""
    out = []
    if not os.path.exists(log):
        return out
    for i, line in enumerate(open(log), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"{log}: line {i} is not complete JSON (an interrupted write?); skipped", flush=True)
    return out


def check_resume(log, prev, name, bddl, bsha, state_sha) -> dict:
    """Compare the task of this call with the records of an earlier call under the same name. `state_sha` = {state index:
    (file, sha256)}. Returns the states to add to the header ({} when it already covers them); raises TaskInputError when the
    BDDL, or the initial-state file of a recorded state index, is not the recorded one."""
    hint = f"Records of another task are in {log}: use another --out or --name, or remove the old output."
    heads = [r for r in prev if r.get("kind") == "header"]
    known = {}
    for h in heads:
        known.update({int(k): v for k, v in (h.get("inits") or {}).items()})
    shas = {r.get("bddl_sha256") for r in heads + [r for r in prev if r.get("kind") == "attempt"]} - {None}
    if shas and shas != {bsha}:
        raise TaskInputError(f"{name}: the BDDL {bddl} (sha256 {bsha[:12]}) is not the one the earlier attempts were made with "
                             f"(sha256 {', '.join(sorted(x[:12] for x in shas))}). {hint}")
    if heads:
        for si, (f, sh) in state_sha.items():
            if si in known and known[si]["sha256"] != sh:
                raise TaskInputError(f"{name}: initial state {si} is {f} (sha256 {sh[:12]}), the earlier attempts used "
                                     f"{known[si]['file']} (sha256 {known[si]['sha256'][:12]}). {hint}")
        gone = sorted(set(known) - set(state_sha))
        if gone:
            raise TaskInputError(f"{name}: the earlier call had initial states {sorted(known)}, this one lacks {gone}; "
                                 f"give the same list (more files may be added at its end). {hint}")
    else:                                                # records without a header: the attempt records name the files
        for r in prev:
            if r.get("kind") == "attempt" and r.get("state") in state_sha:
                f = state_sha[r["state"]][0]
                if r.get("init_file") and Path(r["init_file"]).name != Path(f).name:
                    raise TaskInputError(f"{name}: initial state {r['state']} is {f}, the earlier attempts used {r['init_file']}. {hint}")
    return {si: dict(file=f, sha256=sh) for si, (f, sh) in state_sha.items() if si not in known}


def check_budget(log, prev, name, budget: int) -> None:
    """Refuse a call whose episode step budget is not the one the recorded attempts of this task were made with: an episode
    made under another budget is another episode (a generation that needs more steps fails, or is replaced by a retry), so
    the records of one name stand for one budget. A record without `max_steps` counts as RECORDED_MAX_STEPS."""
    seen = sorted({int(r.get("max_steps", RECORDED_MAX_STEPS)) for r in prev if r.get("kind") in ("header", "attempt")})
    if seen and seen != [int(budget)]:
        raise TaskInputError(f"{name}: this output was made with LG_MAX_STEPS={', '.join(map(str, seen))} (this call: {int(budget)}); "
                             f"call again with that value or use another --out.")


def check_environment(prev, name, env: dict) -> None:
    """Refuse a call whose camera size, seed or control rate is not the one the recorded attempts of this task were made
    with: the demonstrations of one name are one data set. A record that does not name a setting is not compared."""
    for k, flag in (("camera", "--camera"), ("env_seed", "--env-seed"), ("control_freq", "--control-freq")):
        seen = sorted({int(r[k]) for r in prev if r.get("kind") in ("header", "attempt") and r.get(k) is not None})
        if seen and seen != [int(env[k])]:
            raise TaskInputError(f"{name}: this output was made with {flag} {', '.join(map(str, seen))} (this call: {int(env[k])}); "
                                 f"call again with that value or use another --out.")


def budget_reached(run_dir, budget: int) -> bool:
    """Was the kept run of a failed generation still acting when the episode step budget ended (as opposed to a policy that
    finished its plan without reaching the goal)? Read from the run's log: one `phase` entry per executed step, 'done' once
    the policy has finished. False when the log cannot tell."""
    try:
        with np.load(Path(run_dir) / "log.npz") as z:
            phase = z["phase"]
        return len(phase) >= int(budget) and str(phase[-1]) != "done"
    except Exception:  # noqa: BLE001  (no log: a planning rejection; a report must never end the task)
        return False


def git_head() -> str:
    """Short commit id of the checkout; LG_COMMIT (set by docker/run_sim.sh) when git cannot tell (a worktree whose .git lies
    outside the mount, a source archive); '' when neither is known."""
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20)
        head = r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        head = ""
    return head or os.environ.get("LG_COMMIT", "").strip()


def write_npz_atomic(res, fn: Path, meta) -> None:
    """export/npz.write_npz through a temporary file in a sibling directory and os.replace: DIR/npz never holds a partial file."""
    from libero_generator.export.npz import write_npz
    tmp = fn.parent.parent / ".npz_tmp" / f"{fn.stem}.{os.getpid()}.npz"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_npz(res, str(tmp), meta); os.replace(tmp, fn)
    finally:
        if tmp.exists():
            tmp.unlink()


def held_at_end(actions) -> bool:
    """The gripper closed at some step and was never opened again up to the last action (the object was never released).
    Action-level proxy of PrimitivePolicy.upright_exempt's grasped_at / released_at (gripper command > 0 = close)."""
    g = np.asarray(actions)[:, 6] > 0
    if not g.any():
        return False
    return bool(g[int(np.argmax(g)):].all())


def held_tilted(tp, limit=None):
    """Targets that runtime/upright exempted only because they were still in the gripper, yet end tilted: a lying end state is
    not a demonstration whatever the gripper does. The tilt is that of the axis that was vertical at step 0 (rest_end_deg): the
    body-z tilt is ~90 deg for meshes modelled lying in their own frame whatever they do. A held target the body-z rule cannot
    judge (start_deg > upright_deg) must stand within HELD_REST_DEG of its rest pose."""
    lim = limit or (tp.get("limits") or {}).get("topple_deg", 45.0)
    up = (tp.get("limits") or {}).get("upright_deg", 10.0)

    def bad(d):
        r = float(d.get("rest_end_deg", d.get("end_deg", 0.0)))
        return r >= lim or ("rest_end_deg" in d and float(d.get("start_deg", 0.0)) > up and r >= HELD_REST_DEG)
    return [o for o, d in (tp.get("objects") or {}).items() if d.get("exempt") and bad(d) and not o.startswith(HELD_TILT_EXEMPT)]


def prefix_view(res, n):
    """The export replay of an extended episode seen up to done (its first n frames = the cut episode's, bit-identical)."""
    return dict(res, obs={k: (v[:n] if hasattr(v, "__len__") and len(v) > n else v) for k, v in res["obs"].items()}, actions=res["actions"][:n])


def topple_check(res, targets, actions=None):
    """Information only (the verdict is the generator's own runtime/upright rule): runtime.upright.check on the export replay's
    recorded object_quat (frame 0 = settled scene, last frame = one step before the end) over the targets, with the held-at-end
    exemption from the actions."""
    from libero_generator.runtime import upright as U
    names = list(res["object_names"]); Q = res["obs"]["object_quat"]
    ts = [t for t in targets if t in names]
    ex = {ts[0]: "held in the gripper at the end (never released; action-level)"} if (ts and actions is not None and held_at_end(actions)) else None
    tp = U.check(ts, [Q[0, names.index(t)] for t in ts], [Q[-1, names.index(t)] for t in ts], order="wxyz", exempt=ex)
    for t in ts:                                         # rest-axis tilt (runtime/upright.rest_tilt_deg), used by held_tilted()
        tp["objects"][t]["rest_end_deg"] = round(U.rest_tilt_deg(Q[0, names.index(t)], Q[-1, names.index(t)]), 2)
    return tp


def salvage(out, GEN, scene, seed, a_gen, t0):
    """After a timeout: the first valid finished run of this attempt (candidate runs of the requested seed, then fail-retry runs)
    copied to out/runs/<name> as the candidate selection would have; its result dict (+ _salvaged_from) or None."""
    name = GEN._name(scene, seed); st = GEN._strict(a_gen)
    pats = [f"runs/{name}", f"runs_cand/*/{name}"] + [f"{p}/{GEN._name(scene, (seed or 0) + 1000 * i)}" for i in (1, 2, 3)
                                                     for p in ("runs_retry", "runs_retry_cand/*")]
    for pat in pats:
        for d in sorted(Path(out).glob(pat)):
            try:
                r = json.loads((d / "result.json").read_text())
            except Exception:  # noqa: BLE001
                continue
            if (d / "result.json").stat().st_mtime < t0 or not (d / "log.npz").exists() or GEN._failed(r, st) or not r.get("success") or r.get("oracle_collided"):
                continue
            dst = Path(out) / "runs" / name
            if d.resolve() != dst.resolve():
                shutil.rmtree(dst, ignore_errors=True); shutil.copytree(d, dst)
            r["_salvaged_from"] = str(d.relative_to(out))
            return r
    return None


def _load_fallback() -> dict:
    """The fallback record of the LIBERO tasks (ops/evaluator_models.json)."""
    from libero_generator.runtime.fidelity import FROZEN
    return json.loads(FROZEN.read_text()) if FROZEN.exists() else {}


def freeze_one(bddl: Path, init_len=None, fixtures=None, init_file=None) -> str:
    """Build the environment of the BDDL once and (1) compare the inputs with its compiled model, in EVERY call: the state
    length `init_len` with 1 + nq + nv (set_state slices the vector without a length check, so a state of another
    scene would be read as this one's; `init_file` names a file of that length in the message), the fixture names `fixtures`
    with the model's joint-less bodies, and the model with
    the frozen signature when a record of this BDDL file name exists; (2) freeze the signature for this platform when it is in
    none of the platform record, the shipped derived record and the workspace record (scripts/freeze_models.freeze_derived,
    with its class-mass check; an existing entry is never re-written; the new entry goes to the workspace record).
    Returns 'present' / 'frozen'. Raises TaskInputError when an input does not fit the model or the environment cannot be
    built, and whatever freeze_derived raises when its checks fail."""
    import freeze_models
    from libero_cleaner.oracle import EpisodeOracle
    from libero_generator.runtime.fidelity import _raw, derived_file, model_signature, platform_file, workspace_file
    from libero_generator.runtime.platform import platform_key
    key = platform_key(); stem = bddl.stem
    try:
        o = EpisodeOracle(str(bddl.parent.resolve()), stem)
    except Exception as e:  # noqa: BLE001
        raise TaskInputError(f"{bddl.name}: the environment of this BDDL cannot be built "
                             f"({type(e).__name__}: {str(e)[:300]})") from e
    try:
        if init_len is not None:
            m = _raw(o.env); want = 1 + int(m.nq) + int(m.nv)
            if int(init_len) != want:
                raise TaskInputError(f"{bddl.name}: the initial states{f' ({init_file})' if init_file else ''} have {init_len} values, "
                                     f"the scene of this BDDL needs {want} (time + {int(m.nq)} joint positions + {int(m.nv)} joint "
                                     f"velocities): they are states of another scene")
        if fixtures is not None:
            have = set(EpisodeOracle.fixture_poses_of(o.env)); gone = sorted(set(fixtures) - have)
            if gone:
                raise TaskInputError(f"{bddl.name}: the initial states name the fixtures {gone}, which are not fixed bodies of the "
                                     f"scene of this BDDL ({sorted(have)}): they are states of another scene")
        sig = model_signature(o.env)
        for f in (platform_file(key), derived_file(key), workspace_file(key)):
            ref = json.loads(f.read_text()).get(stem) if f.exists() else None
            if ref is None:
                continue
            if ref.get("sha256") != sig["sha256"]:      # every attempt would fail on it (runtime/fidelity.check)
                if f == workspace_file(key):
                    raise TaskInputError(f"{bddl.name}: the scene of this BDDL is not the one recorded for this file name at its "
                                         f"first use (its objects or fixtures were edited since, or another BDDL has the same "
                                         f"file name): rename the BDDL, or delete the entry `{stem}` in {f}")
                raise TaskInputError(f"{bddl.name}: a {'LIBERO task' if f == platform_file(key) else 'shipped example'} has this "
                                     f"file name, with another scene: rename the BDDL (model signatures are kept by file name)")
            return "present"
        ref = _load_fallback().get(stem)                 # a platform without a record of its own: the scene, not the hash
        if ref is not None and (ref.get("nbody"), ref.get("ngeom"), ref.get("masses_kg")) != (sig["nbody"], sig["ngeom"], sig["masses_kg"]):
            raise TaskInputError(f"{bddl.name}: a LIBERO task has this file name, with another scene: rename the BDDL (model "
                                 f"signatures are kept by file name)")
        return freeze_models.freeze_derived(o, str(bddl), sig)
    finally:
        o.close()


NO_TAIL_HINTS = {   # release reason (runtime/release.py REASONS) -> what happened, in the words of the attempt line; the first that applies is printed
    "goal_lost": "the goal no longer held after the hand let go",
    "topple_final": "the target ended toppled",
    "collision": "an object outside :obj_of_interest moved more than 1 mm when the hand let go; if it is the object the target is put on, list it there to get the tail",
    "displacement": "an object outside :obj_of_interest moved more than 0.5 mm when the hand let go; if it is the object the target is put on, list it there to get the tail",
}


def no_tail_note(rel) -> str:
    """What to tell the user about an accepted episode without a release tail (meta['release']['extended'] false): the npz ends
    at the step the goal is reached, the letting go and the retreat are not in it. '' when the episode has its tail or no tail
    was tried."""
    if not rel or rel.get("extended"):
        return ""
    reasons = [str(r) for r in rel.get("reasons") or []]
    why = "; ".join(reasons) or str(rel.get("reason") or "its checks did not pass")
    cats = [r.split(":", 1)[0] for r in reasons]
    hint = next((": " + h for c, h in NO_TAIL_HINTS.items() if c in cats), "")
    return f"no release tail, the episode ends at the step the goal is reached; the tail was run and not kept ({why}){hint}"


def primitives_of(g, steps) -> list:
    """Names of the primitives an episode ran, in order: the steps of a sequence that were not skipped, else the one primitive."""
    b = [x.get("primitive") for x in ((steps or {}).get("bounds") or []) if not x.get("skipped") and x.get("primitive")]
    return b or ([g["primitive"]] if (g or {}).get("primitive") else [])


def reason_detail(rec) -> str:
    """What the one-line report of a rejected attempt adds to its reason, from the attempt record: for a collision the object,
    its displacement and the step it crossed 1 mm (collision_info: the generated run; worst_obj / max_disp_mm: the export
    replay); for generation_failed the step or milestone the run stopped at, and whether the episode step budget ended it; ''
    when the record has nothing to add. For an accepted attempt: why the episode has no release tail, when it has none."""
    try:
        if rec.get("accepted"):
            return no_tail_note(rec.get("release"))
        reason = str(rec.get("reason") or ""); g = rec.get("generation") or {}; steps = rec.get("steps") or {}
        if reason == "collision":
            if "done_step" in rec:                       # rejected by the export replay
                if rec.get("worst_obj") is not None:
                    return f"export replay: {rec['worst_obj']} moved {float(rec.get('max_disp_mm') or 0):.2f} mm (limit 1 mm)"
                return "export replay: the oracle reported a collision"
            objs = (rec.get("collision_info") or {}).get("objects") or {}
            parts = []
            for o, d in sorted(objs.items(), key=lambda kv: -float(kv[1].get("max_mm") or 0))[:3]:
                by = ", ".join(sorted(d.get("touched_by") or {}))
                parts.append(f"{o} moved {float(d.get('max_mm') or 0):.1f} mm, over 1 mm from step {d.get('first_over_mm_step')}"
                             + (f", touched by {by}" if by else ""))
            if parts:
                return "; ".join(parts) + f" (cause: {(rec.get('collision_info') or {}).get('cause')})"
            return f"the oracle reported a collision, largest non-target displacement {g.get('max_disp_mm')} mm"
        if reason == "generation_failed":
            runs = len((g.get("retry") or {}).get("attempts") or []) or 1
            if g.get("done") or g.get("success"):
                why = (f"the goal was reached but the run is not valid: min clearance {rec.get('min_clearance_mm')} mm, "
                       f"non-target displacement {g.get('max_disp_mm')} mm")
            else:
                why = "the goal was not reached"
                open_ = [b for b in steps.get("bounds") or [] if b.get("finish") is None and not b.get("skipped")]
                if open_:                                # a sequence: the first step that did not finish
                    b = open_[0]
                    why += f": step {b.get('step')} {b.get('primitive')} ({' '.join(map(str, b.get('literal') or []))}) did not finish"
                elif steps.get("bounds"):
                    why += ": every step finished, the goal does not hold at the end"
                else:                                    # one primitive: the last milestone it reached
                    ms = [(k, v) for k, v in steps.items() if isinstance(v, int) and not isinstance(v, bool) and k not in ("interest", "done")]
                    if ms:
                        k, v = max(ms, key=lambda kv: kv[1]); why += f": last milestone `{k}` at step {v}"
            if rec.get("reject_reason"):
                why += f"; {rec['reject_reason']}"
            if rec.get("step_budget_reached"):
                why += f" (step budget {rec.get('max_steps')} reached; LG_MAX_STEPS)"
            return (f"{g['primitive']}: " if g.get("primitive") else "") + f"{why}; {runs} run(s) of this state"
        if reason == "toppled":
            return f"{', '.join((rec.get('upright') or {}).get('toppled') or [])} {(rec.get('upright') or {}).get('reason') or ''}".strip()
        if reason == "toppled_held":
            return ", ".join(rec.get("held_tilted") or [])
        if reason == "goal_at_start":
            return "the goal already holds in this initial state, before the robot moves: the state is not used"
        if reason == "infeasible":
            pr = rec.get("planner_reject") or {}
            return (f"needs_skill {rec['needs_skill']}: " if rec.get("needs_skill") else "") + str(pr.get("reason") or "")[:200]
        if reason == "replay_mismatch":
            return f"the export replay reached the goal at step {rec.get('done_step')} (None: never), not at the last action of the generated run"
        if reason == "action_range":
            return f"largest |action| {rec.get('action_absmax')}"
    except Exception:  # noqa: BLE001  (a report line must never end the task)
        pass
    return ""


def task_info(bddl: Path, targets=None) -> dict:
    """Instruction, goal literals and targets (the first argument of every goal literal that names an object of interest, in
    goal order) of a BDDL file."""
    from libero_generator.tasks import bddl as B
    text = B.read(bddl); lits = B.goal_literals(text)
    node = B._find(B.parse_sexp(text), ":obj_of_interest")
    ooi = [str(x) for x in node[1:]] if node else []
    if targets is None:
        targets = []
        for lit in lits:
            if len(lit) > 1 and str(lit[1]) in ooi and str(lit[1]) not in targets:
                targets.append(str(lit[1]))
    return dict(instruction=B.language(text), goal=["(" + " ".join(map(str, lit)) + ")" for lit in lits], obj_of_interest=ooi, targets=list(targets))


def run_task(bddl: Path, init_files: list, out: Path, name: str, n: int, a_gen, attempt_timeout=ATTEMPT_TIMEOUT_S,
             zero_acc_wall=ZERO_ACC_WALL_S, salvage_timeout=False, targets=None, config=(), max_attempts=None, spec=None,
             extra=None, instruction=None, state_ids=None, wall_cap=TASK_WALL_S) -> dict:
    """Attempts for one task until `n` are accepted or a budget ends it (module docstring). `max_attempts` caps the attempts of
    this call; `spec` overrides the TaskSpec resolved from the BDDL; `extra` is added to every attempt record and npz meta;
    `instruction` replaces the BDDL's text in records and meta (a chain that reorders the steps); `state_ids` gives the state
    index of every initial-state file (default: its position in the list); `wall_cap` is the attempt wall time of THIS call
    after which it stops (seconds; 0 or None = no cap); `attempt_timeout` 0 = no cap on one attempt; `zero_acc_wall` 0 = no cap.
    Returns the task_end record plus `made` (attempts of this call) and `accepted_made` (acceptances of this call), which are
    not written. Raises TaskInputError before any attempt when the BDDL, an initial-state file or the options cannot be used,
    or the records under this name belong to another BDDL / other initial states / another step budget, or the oracle check
    fails. An interrupt (SIGINT / SIGTERM with main's handlers) ends the task with `end: interrupted`."""
    budget = step_budget()                               # before any import that reads it
    env_set = environment_settings()
    import generate as GEN
    from libero_generator.runtime import flow as RG
    from libero_generator.replay.replayer import Replayer
    from libero_generator.runtime.release import export_replay
    from libero_generator.runtime.sources import DatasetScene
    out = Path(out); head = git_head(); N = int(n)
    if N < 1:
        raise TaskInputError(f"{name}: n = {N}: at least one demonstration must be requested")
    wid = name.split("-", 1)[1]; tid = "L-" + wid
    check_bddl(bddl)                                     # before anything is run or written
    info = task_info(bddl, targets); targets = info["targets"]; bsha = sha256(bddl)
    if instruction is not None:
        info = dict(info, instruction=instruction)
    extra = dict(extra or {}); made = 0; acc_made = 0
    log = str(out / "records" / f"{name}.jsonl")
    base = dict(name=name, bddl_stem=bddl.stem, instruction=info["instruction"])
    states = list(zip((int(s) for s in state_ids) if state_ids is not None else range(len(init_files)), (str(p) for p in init_files)))
    if len({s for s, _ in states}) != len(states):
        raise TaskInputError(f"{name}: two initial-state files have the same state index {[s for s, _ in states]}")
    inits = load_inits(states)                           # every file is checked before anything is run or written
    state_sha = {s: (p, sha256(p)) for s, p in states}; first = {}
    for s, (p, sh) in state_sha.items():                 # the same state twice can only give duplicates that use up the budget
        if sh in first:
            raise TaskInputError(f"{name}: {p} has the same content as {first[sh]} (sha256 {sh[:12]}): give every initial state once")
        first[sh] = p
    prev = read_records(log)
    new_states = check_resume(log, prev, name, bddl, bsha, state_sha)
    check_budget(log, prev, name, budget)
    check_environment(prev, name, env_set)
    check_options(bddl, tid, a_gen, spec)
    check_oracle()                                       # before the first environment is built or a signature is frozen
    t_job = time.time()
    try:                                                 # the inputs against the compiled model, in every call
        fz = freeze_one(bddl, len(inits[states[0][0]][0]), sorted(inits[states[0][0]][1]), states[0][1])
    except TaskInputError:
        raise
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(); fz = f"error:{type(e).__name__}:{str(e)[:200]}"
    if fz not in ("present", "frozen"):
        end = dict(base, kind="task_end", requested=N, accepted=0, attempts=0, end="no_model_signature", freeze=fz, max_steps=budget)
        append_record(log, end); return dict(end, made=0, accepted_made=0)
    opt_sha = options_sha16(a_gen)
    opt_before = [r["options_sha16"] for r in prev if r.get("kind") in ("header", "resume") and r.get("options_sha16")]
    if opt_before and opt_before[-1] != opt_sha and any(r.get("kind") == "attempt" for r in prev):
        print(f"[{name}] note: the options of this call differ from those of the earlier call into this output. The recorded "
              f"attempts are not made again with the new options, and the task's attempt budget goes on from them: use a new "
              f"--out to start the task again with these options.", flush=True)
    if new_states:                                       # header: what this name stands for (compared at every later call)
        append_record(log, dict(base, kind="header", bddl=str(bddl), bddl_sha256=bsha, inits={str(k): v for k, v in sorted(new_states.items())},
                                max_steps=budget, **env_set, options_sha16=opt_sha, time=time.time()))
    if prev:
        append_record(log, dict(base, kind="resume", attempts_before=sum(r.get("kind") == "attempt" for r in prev), max_steps=budget,
                                options_sha16=opt_sha, time=time.time()))
    acc, attempts = 0, 0; infeasible_states = set(); goal_start = set(); needs_skill = {}; acc_sha = {}; wall = 0.0; done_ids = set(); failed = 0
    wall_call = 0.0; err_last = None; err_run = 0       # this call only: attempt wall time, consecutive equal exceptions
    last = {}                                            # a (state, seed) attempted again: its latest record decides
    for r in prev:
        if r.get("kind") == "attempt":
            last[r["episode_id"]] = r
    crashed = [e for e, r in last.items() if str(r.get("reason") or "").startswith("error:")]
    lost = [e for e, r in last.items() if r.get("accepted") and not (out / "npz" / f"{e}.npz").is_file()]
    if crashed:                                          # an exception is no verdict on the (state, seed): not counted, made again
        print(f"[{name}] {len(crashed)} recorded attempt(s) ended with an exception and are made again: {', '.join(crashed)}", flush=True)
    if lost:                                             # an accepted record without its file is not a demonstration
        print(f"[{name}] {len(lost)} accepted demonstration(s) have no file in {out / 'npz'} and are made again (same state and seed: "
              f"the same episode): {', '.join(lost)}", flush=True)
    for r in last.values():                              # resume: counts, duplicates, infeasible states, wall time
        if r["episode_id"] in crashed or r["episode_id"] in lost:
            continue
        attempts += 1; wall += float(r.get("elapsed_s") or 0); done_ids.add(r["episode_id"])
        if r.get("accepted"):
            acc += 1; acc_sha[r.get("actions_sha16")] = r["episode_id"]
        failed += (not r.get("accepted") and r.get("reason") != "infeasible")
        if r.get("reason") == "goal_at_start":
            infeasible_states.add(r["state"]); goal_start.add(r["state"])
        if r.get("reason") == "infeasible":
            infeasible_states.add(r["state"])
            if r.get("needs_skill"):
                needs_skill[r["state"]] = r["needs_skill"]

    def attempt(si, seed):
        nonlocal acc, attempts, wall, wall_call, failed, made, acc_made, err_last, err_run
        attempts += 1; made += 1; t0 = time.time(); init, fx = inits[si]
        epid = f"{name}-{si:04d}"; eid = epid + (f"_s{seed}" if seed is not None else "")
        rec = dict(base, kind="attempt", episode_id=eid, state=si, seed=seed, init_file=dict(states)[si], bddl=str(bddl), bddl_sha256=bsha,
                   accepted=False, npz=None, reason=None, max_steps=budget, **env_set,
                   gen_set=list(a_gen.set), gen_set_task=[t for t in a_gen.set_task if t.split(":", 1)[0] == tid], **extra)
        signal.signal(signal.SIGALRM, _alarm); signal.alarm(max(0, int(attempt_timeout or 0)))   # 0: no cap on the attempt
        ex = None; interrupted = False
        try:                                             # the outer try takes a timeout that arrives inside a handler below
            try:
                _INT["live"] = _INT["sig"] is None       # from here an interrupt aborts the attempt
                if _INT["sig"] is not None:
                    raise Interrupted(_INT["sig"])
                scene = DatasetScene(epid, str(bddl.parent), bddl.stem, f"init:{Path(dict(states)[si]).name}", np.asarray(init, np.float64), fx, bddl, None)
                try:
                    r = RG.generate_scene(scene, str(bddl.parent), bddl.stem, tid, out / "runs", a_gen, seed, spec)
                except Timeout:                              # --salvage-timeout: a valid run the attempt finished before the wall
                    r = salvage(out, GEN, scene, seed, a_gen, t0) if salvage_timeout else None   # cap is taken
                    if r is None:
                        raise
                    rec["salvaged"] = r.pop("_salvaged_from"); signal.alarm(int(SALVAGE_EXPORT_S))
                if _INT["sig"] is not None:                 # an interrupt the generation swallowed: stop before the export
                    raise Interrupted(_INT["sig"])
                g = {k: r.get(k) for k in RG.SUMMARY_KEYS}; rec["generation"] = g
                rec["steps"] = r.get("steps"); rec["min_clearance_mm"] = r.get("min_clearance_mm")
                rec["jerk"] = (r.get("five") or {}).get("avg_cartesian_jerk"); rec["replay_dev_mm"] = r.get("replay_dev_mm")
                rec["planner_reject"] = r.get("infeasible"); rec["collision_info"] = r.get("collision")
                rec["upright"] = r.get("upright"); rec["reject_reason"] = r.get("reject_reason")
                run_dir = out / "runs" / GEN._name(scene, seed); rec["run_dir"] = str(run_dir)
                valid = not GEN._failed(r, GEN._strict(a_gen)) and bool(r.get("success")) and not r.get("oracle_collided")
                if not valid:
                    if r.get("infeasible") and GEN._infeasible_for(r):
                        rec["reason"] = "infeasible"; infeasible_states.add(si)
                        ns = (r.get("infeasible") or {}).get("needs_skill")
                        if ns:                                           # the planner proved its skills cannot do it
                            rec["needs_skill"] = ns; needs_skill[si] = ns
                    elif r.get("oracle_collided"):
                        rec["reason"] = "collision"
                    elif (r.get("upright") or {}).get("ok") is False:
                        rec["reason"] = "toppled"                    # the generator's rule (runtime/upright.py)
                    else:
                        rec["reason"] = "generation_failed"
                        if not (g.get("done") or g.get("success")) and budget_reached(run_dir, budget):
                            rec["step_budget_reached"] = True    # the run was still acting when the budget ended
                else:
                    log_ = np.load(run_dir / "log.npz")
                    acts = log_["actions"].astype(np.float32); n_prefix = len(acts)        # the cut-at-done run decides acceptance
                    ash = hashlib.sha256(acts.tobytes()).hexdigest()[:16]; rec["actions_sha16"] = ash
                    rec["action_absmax"] = float(np.abs(acts).max())
                    ex = Replayer(cache=1)
                    res, _ok, _why, rel = export_replay(ex, bddl, init, fx, log_, r)       # extended iff its release tail passed
                    ext = bool((rel or {}).get("extended"))
                    view = prefix_view(res, n_prefix) if ext else res
                    rec.update(done_step=res["done_step"], oracle_collided=res["oracle_collided"], max_disp_mm=round(res["max_disp_mm"], 4),
                               n_actions=(len(res["actions"]) if ext else len(acts)), worst_obj=res["worst_obj"])
                    rec["actions_export_sha256"] = hashlib.sha256(np.ascontiguousarray(res["actions"], np.float32).tobytes()).hexdigest()
                    if rel is not None:
                        rec["release"] = rel
                    tp = topple_check(view, targets, acts); rec["topple"] = tp
                    if n_prefix <= GOAL_AT_START_STEPS:      # nothing to demonstrate: no seed is tried on this state
                        rec["reason"] = "goal_at_start"; infeasible_states.add(si); goal_start.add(si)
                    elif res["done_step"] is None or res["done_step"] != len(acts):
                        rec["reason"] = "replay_mismatch"
                    elif res["oracle_collided"] or res["max_disp_mm"] > 1.0:
                        rec["reason"] = "collision"
                    elif held_tilted(tp):
                        rec["reason"] = "toppled_held"; rec["held_tilted"] = held_tilted(tp)
                    elif rec["action_absmax"] > 1.0:
                        rec["reason"] = "action_range"
                    elif ash in acc_sha:
                        rec["reason"] = f"duplicate_of:{acc_sha[ash]}"
                    else:
                        (out / "npz").mkdir(parents=True, exist_ok=True)
                        fn = out / "npz" / f"{eid}.npz"
                        meta = dict(generator_commit=head, name=name, state=si, seed=seed,
                                    instruction=info["instruction"], goal=info["goal"], targets=targets, obj_of_interest=info["obj_of_interest"],
                                    bddl=str(bddl), bddl_stem=bddl.stem, bddl_sha256=bsha, init_file=dict(states)[si],
                                    config=list(config), generation=g, primitives=primitives_of(g, rec.get("steps")), topple=tp, max_steps=budget, **env_set, **extra,
                                    **({"release": rec["release"]} if rec.get("release") else {}))
                        _INT["live"] = False                 # the decision is made: the write and the acceptance are not interrupted
                        signal.alarm(0)                      # (an interrupt that arrives now ends the task after this record)
                        write_npz_atomic(res, fn, meta); rec["npz"] = str(fn); rec["accepted"] = True; acc += 1; acc_made += 1; acc_sha[ash] = eid
            except Timeout:
                rec["reason"] = "timeout"
            except Interrupted:
                _INT["live"] = False; interrupted = True
            except Exception as e:  # noqa: BLE001
                rec["reason"] = f"error:{type(e).__name__}:{str(e)[:300]}"
                traceback.print_exc()
            finally:
                if _INT["sig"] is not None and not rec["accepted"]:   # also an interrupt whose exception something swallowed
                    _INT["live"] = False; interrupted = True
                signal.alarm(0)
                if ex is not None:
                    try:
                        ex.close()
                    except Exception:  # noqa: BLE001
                        pass
        except Timeout:
            rec["reason"] = "timeout"
        except Interrupted:                              # raised again while the handlers above were running
            interrupted = True
        finally:
            _INT["live"] = False; signal.alarm(0)
        if interrupted or (_INT["sig"] is not None and not rec["accepted"]):
            attempts -= 1; made -= 1                     # no verdict on this (state, seed): no record, the next call makes it again
            print(f"[{name}] interrupted during {eid} after {time.time() - t0:.1f}s: this attempt is not recorded", flush=True)
            return
        rec["elapsed_s"] = round(time.time() - t0, 1); wall += rec["elapsed_s"]; wall_call += rec["elapsed_s"]
        failed += (not rec["accepted"] and rec["reason"] != "infeasible")
        is_err = str(rec["reason"] or "").startswith("error:")
        err_run = (err_run + 1 if rec["reason"] == err_last else 1) if is_err else 0
        err_last = rec["reason"] if is_err else None
        append_record(log, rec)
        detail = reason_detail(rec)
        print(f"[{name}] accepted {acc}/{N} attempts {attempts - len(goal_start)}/{4 * N} {eid} {rec.get('reason') or 'accepted'} {rec['elapsed_s']}s"
              + (f" ({detail})" if detail else ""), flush=True)

    def stop():
        if acc >= N:
            return "at_target"
        if max_attempts is not None and made >= max_attempts:
            return "attempt_cap"
        if err_run >= REPEAT_ERROR_N:                    # the same exception again: not a matter of the state or the seed
            return "repeated_error"
        if all(si in infeasible_states for si, _ in states):         # nothing is left to try: before the budgets
            if needs_skill:
                return "needs_skill"
            return "goal_at_start" if all(si in goal_start for si, _ in states) else "infeasible_deterministic"
        tried = attempts - len(goal_start)               # a goal_at_start attempt (one short one per state) uses no budget
        if tried >= 4 * N:
            return "cap_4N"
        if acc == 0 and tried >= 2 * N:
            return "excluded_budget"
        if acc == 0 and zero_acc_wall and wall >= zero_acc_wall:
            return "excluded_time"
        if wall_cap and wall_call >= wall_cap:           # of this call: the next call starts from zero
            return "wall_cap"
        return None

    k = 0; end_reason = None; idle = 0
    idle_cap = len(states) * (len(done_ids) + 4 * N + 2)   # more consecutive skipped slots than any resume can need
    while True:
        end_reason = stop()
        if end_reason:
            break
        if _INT["sig"] is not None:                      # SIGINT / SIGTERM: the records stay consistent, the next call continues
            end_reason = "interrupted"; break
        if idle > idle_cap:                              # no (state, seed) left that can be attempted: end, never spin
            end_reason = "no_attempt_left"; break
        rnd, j = divmod(k, len(states)); si = states[j][0]; k += 1; idle += 1
        if si in infeasible_states:
            continue
        seed = None if rnd == 0 else rnd
        if f"{name}-{si:04d}" + (f"_s{seed}" if seed is not None else "") in done_ids:
            continue                                     # made before a restart
        attempt(si, seed); idle = 0
    end = dict(base, kind="task_end", requested=N, accepted=acc, attempts=attempts, valid_inits=len(states), infeasible_states=sorted(infeasible_states),
               end=end_reason, attempt_wall_s=round(wall, 1), call_attempt_wall_s=round(wall_call, 1), elapsed_s=round(time.time() - t_job, 1),
               max_steps=budget)
    if end_reason == "repeated_error":
        end["error"] = err_last
    if end_reason == "needs_skill":                      # the skill-development queue: one row per task the skills cannot do
        end["needs_skill"] = sorted(set(needs_skill.values()))
        req = dict(time=time.time(), name=name, bddl=str(bddl), instruction=info["instruction"], skills=end["needs_skill"], states=sorted(needs_skill),
                   evidence=[r.get("planner_reject") for r in read_records(log)
                             if r.get("kind") == "attempt" and r.get("needs_skill")][:2])
        with open(out / "skill_requests.jsonl", "a") as f:
            f.write(json.dumps(req, default=str) + "\n")
    append_record(log, end)
    return dict(end, made=made, accepted_made=acc_made)


def workspace_root() -> Path:
    """The workspace: $LG_WORKSPACE (/work inside docker/run_sim.sh), else <checkout>/workspace."""
    return Path(os.environ.get("LG_WORKSPACE") or Path(__file__).resolve().parents[1] / "workspace")


def expected_file(ex: Path, key: str | None = None) -> Path:
    """The expected result of an example on this platform: expected.<platform key>.json when the example has one, else
    expected.json (the record of aarch64, the platform the examples were first made on)."""
    if key is None:
        from libero_generator.runtime.platform import platform_key
        key = platform_key()
    own = Path(ex) / f"expected.{key}.json"
    return own if own.exists() else Path(ex) / "expected.json"


def compare_expected(expected, records, hashes: bool = True) -> list:
    """The attempts of expected.json against the attempt records (the last record of an episode counts): one line per attempt
    that is not identical (not made, another verdict, another action hash); [] when all are identical. hashes=False compares
    the verdicts only (a record of another platform: the actions differ in the last bits)."""
    got = {r["episode_id"]: r for r in records if r.get("kind") == "attempt"}
    diff = []
    for e in expected["attempts"]:
        r = got.get(e["episode"])
        if r is None:
            diff.append(f"{e['episode']}: not attempted (expected accepted={e['accepted']})")
        elif bool(r.get("accepted")) != e["accepted"]:
            diff.append(f"{e['episode']}: verdict differs: accepted={bool(r.get('accepted'))} (reason {r.get('reason')}), "
                        f"expected accepted={e['accepted']} (reason {e.get('reason')})")
        elif hashes and r.get("actions_sha16") != e["actions_sha16"]:
            diff.append(f"{e['episode']}: actions differ: actions_sha16 {r.get('actions_sha16')}, expected {e['actions_sha16']}")
    return diff


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=" ".join(__doc__.split("\n\n")[0].split()),
                                 epilog="Exit status: 0 accepted, 1 nothing accepted or differs from expected.json, 2 refused, "
                                 "3 wall cap, 130/143 interrupted.")
    ap.add_argument("--example", default=None, help="an example directory (examples/<task>/: <task>.bddl, inits/*.npz, options.json, "
                    "expected.json): gives --bddl, --inits, --name, --n and the options, which must not be given with it; the result "
                    "is compared with expected.json")
    ap.add_argument("--bddl", default=None, help="the task: a BDDL problem file, in any directory (a container path; relative: to "
                    "the checkout)")
    ap.add_argument("--inits", nargs="+", default=None, help="initial-state files (npz with init_state, fixture_names, fixture_pos, "
                    "fixture_quat); the state index is the position in the list")
    ap.add_argument("--out", required=True, help="output directory (npz/, records/, runs/); the same directory continues an earlier "
                    "call. A relative path is taken under the workspace ($LG_WORKSPACE, /work in the container), not the checkout")
    ap.add_argument("--n", type=int, default=None, help="demonstrations to accept, at least 1 (default 5)")
    ap.add_argument("--name", default=None, help="episode id prefix R<set>-<a>-<b> (default: RU-T-<four digits from a hash of the "
                    "BDDL file name>)")
    ap.add_argument("--options", default=None, help='JSON file {"set": [...], "set_task": [...]} added before --set / --set-task')
    ap.add_argument("--config", nargs="*", default=None, help="option files relative to the repository (default: the four-suite "
                    "configuration ops/recipe/options.txt ops/recipe/task_options.txt)")
    ap.add_argument("--set", nargs="*", action="extend", default=[], help="extra option items KEY=VALUE, applied after the configuration's")
    ap.add_argument("--set-task", nargs="*", action="extend", default=[], help="key=value items for this task only, applied after --set")
    ap.add_argument("--camera", type=int, default=None, metavar="PIXELS", help="side of the square camera images of the "
                    "demonstrations (default: LG_CAMERA, else 256); it does not change the motion")
    ap.add_argument("--env-seed", type=int, default=None, help="seed of the environment (default: LG_ENV_SEED, else 42)")
    ap.add_argument("--control-freq", type=int, default=None, metavar="HZ", help="control steps per second (default: "
                    "LG_CONTROL_FREQ, else 20); the planner and the metrics are written for 20: another value runs with a warning "
                    "and is untested")
    ap.add_argument("--targets", nargs="*", default=None, help="objects judged by the upright rules (default: from the goal)")
    ap.add_argument("--attempt-timeout", type=int, default=ATTEMPT_TIMEOUT_S, help="wall-time cap of one attempt in seconds "
                    f"(default {ATTEMPT_TIMEOUT_S}); 0 = no cap")
    ap.add_argument("--zero-acc-wall", type=float, default=ZERO_ACC_WALL_S, help="a task with no accepted demonstration after this "
                    f"many seconds of attempt time, summed over all calls into --out, stops (default {ZERO_ACC_WALL_S}); 0 = no cap")
    ap.add_argument("--wall-cap", type=float, default=TASK_WALL_S / 3600.0, metavar="HOURS", help="this call stops after this many "
                    f"hours of its own attempt time (default {TASK_WALL_S / 3600.0:g}); 0 = no cap. Stopped below --n, the exit "
                    "status is 3 and the next call into the same --out continues")
    ap.add_argument("--salvage-timeout", action="store_true", help="on the attempt wall cap, take a valid run the attempt already "
                    "finished (candidate / fail-retry) instead of discarding it as 'timeout'")
    a = ap.parse_args(argv)
    expected = None
    if a.example:
        given = [f for f, v in (("--bddl", a.bddl), ("--inits", a.inits), ("--name", a.name), ("--n", a.n), ("--options", a.options)) if v is not None]
        if given:
            ap.error(f"--example sets the BDDL, the initial states, the name, n and the options itself; do not give {', '.join(given)} "
                     f"with it (to change them, copy the example directory and call with --bddl / --inits)")
        ex = Path(a.example); bddls = sorted(ex.glob("*.bddl"))
        if len(bddls) != 1 or not (ex / "expected.json").exists():
            ap.error(f"{ex}: not an example directory (one <task>.bddl, inits/*.npz, options.json, expected.json)")
        expected = json.loads(expected_file(ex).read_text())
        a.bddl = str(bddls[0]); a.inits = [str(p) for p in sorted((ex / "inits").glob("*.npz"))]
        a.name = expected["name"]; a.n = int(expected["n"]); a.options = str(ex / "options.json") if (ex / "options.json").exists() else None
    if not a.bddl or not a.inits:
        ap.error("give --example DIR, or --bddl and --inits")
    if not Path(a.bddl).is_file():
        ap.error(f"--bddl {a.bddl}: no such file (inside docker/run_sim.sh give container paths: /work/<x> is <workspace>/<x>)")
    a.n = 5 if a.n is None else a.n
    if a.n < 1:
        ap.error(f"--n {a.n}: at least one demonstration must be requested")
    if a.attempt_timeout < 0 or a.wall_cap < 0 or a.zero_acc_wall < 0:
        ap.error("--attempt-timeout, --wall-cap and --zero-acc-wall must not be negative (0 = no cap)")
    a.name = a.name or default_name(a.bddl)
    if a.options:
        try:
            o = json.loads(Path(a.options).read_text())
            if not isinstance(o, dict) or not all(isinstance(o.get(k) or [], list) and all(isinstance(x, str) for x in o.get(k) or [])
                                                  for k in ("set", "set_task")):
                raise ValueError('expected {"set": ["key=value", ...], "set_task": ["key=value", ...]}')
        except (OSError, ValueError) as e:
            ap.error(f"--options {a.options}: {type(e).__name__}: {e}")
        a.set = list(o.get("set") or []) + list(a.set); a.set_task = list(o.get("set_task") or []) + list(a.set_task)
    if a.name.count("-") != 2 or not a.name.startswith("R"):
        ap.error("--name must look like R<set>-<a>-<b>")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        step_budget()                                    # LG_MAX_STEPS, before the first import that reads it
        env_set = environment_settings(a.camera, a.env_seed, a.control_freq)
    except TaskInputError as e:
        print(f"refused: {e}", file=sys.stderr, flush=True)
        return 2
    if env_set["control_freq"] != REFERENCE_CONTROL_FREQ:
        print(f"[{a.name}] warning: the control rate is {env_set['control_freq']} Hz. The planner, the step budget and the metrics "
              f"are written for {REFERENCE_CONTROL_FREQ} Hz and other rates are untested: attempts may fail or be of lower quality."
              + (" The example is not compared with its expected result at this rate." if expected is not None else ""),
              file=sys.stderr, flush=True)
    from libero_generator.runtime import flow as RG
    config = tuple(a.config) if a.config is not None else RG.CONFIG
    try:
        sets, set_task = RG.options(config)
    except OSError as e:
        ap.error(f"--config: {type(e).__name__}: {e} (option files are relative to the repository)")
    tid = "L-" + a.name.split("-", 1)[1]
    inherited = [t for t in set_task if t.split(":", 1)[0] == tid]
    if inherited:                                        # the name's <a>-<b> is the id of a task of the base configuration
        print(f"[{a.name}] note: the base configuration has {len(inherited)} per-task option(s) for {tid}; with this --name they apply "
              f"to this task. Choose another --name unless the BDDL is that task.", flush=True)
    out = Path(a.out)
    if not out.is_absolute():                            # never into the checkout (the working directory in the container)
        out = workspace_root() / out
        print(f"[{a.name}] --out {a.out} is relative: writing to {out}", flush=True)
    else:
        try:
            kept = _repo.output_path(out)
        except _repo.OutputPathError as e:
            print(f"refused: {e}", file=sys.stderr, flush=True)
            return 2
        if kept != out:
            print(f"[{a.name}] --out {a.out} is a host path: writing to {kept} in the container, which is the same directory", flush=True)
            out = kept
    a_gen = RG.run_args(set=sets + list(a.set), set_task=set_task + [f"{tid}:{kv}" for kv in a.set_task], no_render=True)
    _INT.update(sig=None, live=False)
    old = {sg: signal.signal(sg, _on_signal) for sg in (signal.SIGINT, signal.SIGTERM)}
    try:
        end = run_task(Path(a.bddl).resolve(), a.inits, out, a.name, a.n, a_gen, a.attempt_timeout, a.zero_acc_wall,
                       a.salvage_timeout, a.targets, config, wall_cap=a.wall_cap * 3600.0)
    except TaskInputError as e:
        print(f"refused: {e}", file=sys.stderr, flush=True)
        return 2
    finally:
        sig = _INT["sig"]
        for sg, h in old.items():
            signal.signal(sg, h)
        _INT.update(sig=None, live=False)
    if end["end"] == "interrupted":
        print(f"[{a.name}] interrupted ({signal.Signals(sig).name}) with {end['accepted']} / {a.n} demonstrations accepted; the attempt "
              f"that was running is not recorded. Call again with the same --out to continue.", flush=True)
        print(json.dumps({k: end[k] for k in ("accepted", "attempts", "end")}))
        return 128 + int(sig)
    short = f"{end['accepted']} / {a.n} demonstrations accepted"
    if not end["made"] and end["end"] == "at_target":
        print(f"[{a.name}] nothing left to do: {end['accepted']} / {a.n} demonstrations were accepted by earlier calls "
              f"({out / 'npz'}); no attempt was made", flush=True)
    elif end["end"] == "no_model_signature":
        print(f"[{a.name}] no attempt was made: the model signature of the BDDL could not be frozen ({end.get('freeze')})", flush=True)
    elif not end["made"]:
        print(f"[{a.name}] no attempt was made in this call: the task ended earlier ({end['end']}), {short}", flush=True)
    elif end["end"] == "wall_cap":
        print(f"[{a.name}] stopped by the wall cap of this call (--wall-cap {a.wall_cap:g} h of attempt time) with {short}; call again "
              f"with the same --out to continue, or raise --wall-cap (0 = no cap)", flush=True)
    elif end["end"] == "repeated_error":
        print(f"[{a.name}] stopped: {REPEAT_ERROR_N} consecutive attempts ended with the same exception ({end.get('error')}); {short}. "
              f"The attempts that ended with an exception are made again by the next call into the same --out.", flush=True)
    elif end["end"] != "at_target":
        print(f"[{a.name}] the task ended with {end['end']}: {short}", flush=True)
        if end["end"] == "goal_at_start":
            print(f"[{a.name}] the goal of the BDDL already holds in every initial state given: change the goal, or give initial "
                  f"states in which it does not hold yet", flush=True)
        if end["end"] in ("excluded_budget", "excluded_time"):         # every attempt failed: where to go on
            print(f"[{a.name}] what to do: docs/custom_tasks.md, 'When a task fails'; a failure packet of a failed attempt: "
                  f"docker/run_sim.sh python scripts/failure_packet.py --runs {out / 'runs'}/<episode> --out <dir>/failure_packet "
                  f"(docs/failure_feedback.md)", flush=True)
    if end["accepted"]:
        host = _repo.host_path(out / "npz")
        print(f"[{a.name}] demonstrations: {out / 'npz'}" + (f" (on the host: {host})" if host else ""), flush=True)
    print(json.dumps({k: end[k] for k in ("accepted", "attempts", "end")}))
    diff = None
    if expected is not None and env_set["control_freq"] == REFERENCE_CONTROL_FREQ:
        from libero_generator.runtime.platform import platform_key
        own = expected["platform"] == platform_key()     # a record of another platform: the verdicts are compared, not the hashes
        diff = compare_expected(expected, read_records(out / "records" / f"{a.name}.jsonl"), hashes=own)
        for line in diff:
            print(f"expected.json: {line}")
        n_exp = len(expected["attempts"])
        if own:
            print(f"expected.json ({expected['platform']}): {n_exp - len(diff)} / {n_exp} attempts identical")
        else:
            print(f"expected.json ({expected['platform']}; this platform is {platform_key()} and has no record of its own, so the "
                  f"verdicts are compared and the action hashes are not): {n_exp - len(diff)} / {n_exp} attempts with the same verdict")
    if end["end"] == "wall_cap" and end["accepted"] < a.n:
        return 3
    if end["end"] in ("no_model_signature", "repeated_error") or not end["accepted"] or diff:
        return 1
    return 0


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    sys.exit(main())
