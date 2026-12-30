"""Apply one remedy per judged failure (docs/failure_feedback.md). Runs inside the simulation environment.

    docker/run_sim.sh python scripts/apply_remedies.py --verdicts JUDGE_DIR [JUDGE_DIR ...] --out DIR [--ledger-dir DIR] [--dry-run]

Reads the judge directories written by scripts/judge_failures.py. Depending on the verdict class a remedy is a ledger row
(infeasible, needs a skill), no action (cannot be judged), or one more attempt through scripts/make_demos.run_task into
DIR/<kind>/<packet>/: the same initial state with a tighter margin or another chain, or the next initial state at lower
speed. Every decision is one line of DIR/remedy_log.jsonl; a packet whose verdict has a decision is skipped at the next call.
The classes, the records and the duplicate rules: docs/failure_feedback.md, "What happens per class".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402,F401  (src/ and vendor/ on sys.path)


def _jsonl(path):
    """The JSON objects of a .jsonl file; a line that is not complete JSON (an interrupted write) is passed over."""
    path = Path(path)
    if not path.exists():
        return
    for line in open(path):
        try:
            r = json.loads(line) if line.strip() else None
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict):
            yield r


def verdicts(dirs):
    """(items, problems). items: one dict per verdict.json under the judge directories (judge_dir, packet, verdict,
    verdict_sha256, pk = the packet.json, problem); `problem` is None for a usable verdict, else the reason it cannot be used
    (verdict and / or pk are then None). problems: one message per judge directory that gave no verdict at all."""
    from libero_generator.runtime.failure_judge import parse_verdict, validate, verdict_sha256
    items, problems, seen = [], [], set()
    for d in dirs:
        d = Path(d)
        if d.resolve() in seen:
            print(f"judge directory {d} is given twice: read once", flush=True); continue
        seen.add(d.resolve())
        if not d.is_dir():
            problems.append(f"{d}: no such judge directory"); continue
        try:
            idx = {r["packet"]: r for r in json.loads((d / "judge_index.json").read_text())}
        except (OSError, ValueError, KeyError, TypeError) as e:
            problems.append(f"{d}: judge_index.json cannot be read ({type(e).__name__}: {e}); is this the --out of "
                            f"`judge_failures.py prepare`?"); continue
        files = sorted(d.glob("*/verdict.json"))
        if not files:
            problems.append(f"{d}: 0 verdicts found (no */verdict.json)"); continue
        for vp in files:
            it = dict(judge_dir=d, packet=vp.parent.name, verdict=None, verdict_sha256=None, pk=None, problem=None); items.append(it)
            try:
                v = parse_verdict(vp.read_text())
            except (OSError, ValueError) as e:
                it["problem"] = f"verdict.json cannot be parsed ({type(e).__name__}: {e})"; continue
            err = validate(v)
            if err:
                it["problem"] = f"invalid verdict: {'; '.join(map(str, err))}"; continue
            it["verdict"] = v; it["verdict_sha256"] = verdict_sha256(v)
            try:
                pk = json.loads((Path(idx[it["packet"]]["packet_dir"]) / "packet.json").read_text())
                if not isinstance(pk, dict):
                    raise ValueError("not a JSON object")
            except KeyError:
                it["problem"] = "the packet is not in judge_index.json"; continue
            except (OSError, ValueError, TypeError) as e:
                it["problem"] = (f"packet.json cannot be read at {idx[it['packet']].get('packet_dir')} ({type(e).__name__}: {e}); "
                                 f"packets, judge directories and this script must see the same paths (docker/run_sim.sh)"); continue
            it["pk"] = pk
    return items, problems


def failed_attempt(packet: dict) -> tuple[dict, Path]:
    """(the make_demos attempt record of the packet's run, its records file); run_dir = <demos out>/runs/<episode>[_s<seed>].
    An attempt that was made again has several records under one episode id: the last one counts, as in make_demos."""
    run = Path(packet["run_dir"]); eid = run.name; found = None
    for f in sorted((run.parents[1] / "records").glob("*.jsonl")):
        for r in _jsonl(f):
            if r.get("kind") == "attempt" and r.get("episode_id") == eid:
                found = (r, f)
    if found is None:
        raise FileNotFoundError(f"{run}: no make_demos attempt record for {eid} under {run.parents[1] / 'records'}")
    return found


def task_states(records, name: str) -> dict:
    """{state index: {file, sha256}} = the task's own list of initial states, from the header record(s) of its records file
    (make_demos writes `inits` there for every state it was given). Records without a header: the states its attempt records
    name (sha256 None). Only rows of the task `name` count."""
    heads, atts = {}, {}
    for r in _jsonl(records):
        if r.get("name") != name:
            continue
        if r.get("kind") == "header":
            for k, v in (r.get("inits") or {}).items():
                heads[int(k)] = dict(file=v["file"], sha256=v.get("sha256"))
        elif r.get("kind") == "attempt" and r.get("state") is not None and r.get("init_file"):
            atts.setdefault(int(r["state"]), dict(file=r["init_file"], sha256=None))
    return heads or atts


def next_state(states: dict, cur: int):
    """(state index, file) of the state after `cur` in the task's list, by state index (numeric), wrapping round after the last;
    None when the list holds no other state. The file must still be the recorded one."""
    order = sorted(states)
    if cur not in states:
        raise ValueError(f"state {cur} of the failed attempt is not in the task's list of initial states {order}")
    if len(order) < 2:
        return None
    nxt = order[(order.index(cur) + 1) % len(order)]; f = states[nxt]["file"]; want = states[nxt].get("sha256")
    if want:
        got = hashlib.sha256(Path(f).read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"initial state {nxt} ({f}) is not the file the task was run with (sha256 {got[:12]}, recorded {want[:12]})")
    return nxt, f


def packet_attempts(out_dir: Path, name: str) -> list:
    """The attempt records of one packet's remedy directory."""
    return [r for r in _jsonl(Path(out_dir) / "records" / f"{name}.jsonl") if r.get("kind") == "attempt"]


_ASIDE = re.compile(r"\.failed[0-9]+$")                # <packet>.failed<k>: the directory of a try that raised


def _crashed(rec: dict) -> bool:
    """An attempt that ended with an exception: no verdict on the remedy."""
    return str(rec.get("reason") or "").startswith("error:")


def remedy_attempts(out: Path, name: str):
    """(remedy directory, attempt record) of every attempt that counts in the remedy directories OUT/<kind>/<packet>/ of the
    task `name`: per directory the last record of each episode id. Directories kept aside after an exception are not read."""
    for f in sorted(Path(out).glob(f"*/*/records/{name}.jsonl")):
        d = f.parents[1]
        if _ASIDE.search(d.name):
            continue
        last = {}
        for r in _jsonl(f):
            if r.get("kind") == "attempt" and r.get("episode_id"):
                last[r["episode_id"]] = r
        for r in last.values():
            yield d, r


def run_key(name: str, bddl: Path, state: int, init, set_items, set_task_items, chain) -> str:
    """What makes two remedy runs the same run: the task, its BDDL, the initial state (index and content) and the effective
    options (the --set and --set-task items in their order, the chain). A remedy run is one attempt at seed None, so equal
    keys give equal episodes."""
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    key = [name, sha(bddl), int(state), sha(init), list(set_items), list(set_task_items), chain]
    return hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()[:16]


def demote_duplicate(rdir: Path, name: str, rec: dict, other_dir: Path, other: dict) -> dict:
    """The accepted remedy attempt `rec` of `rdir` has the actions of the accepted attempt `other` of another remedy directory:
    it is no demonstration. Its npz is removed first (an accepted record without its file is never a demonstration), then a
    record of the same episode id is appended, which is the one that counts. Returns that record."""
    src = (other.get("remedy") or {}).get("from_packet") or other_dir.name
    npz = rec.get("npz")
    if npz and Path(npz).is_file():
        Path(npz).unlink()
    new = dict(rec, accepted=False, npz=None, reason=f"duplicate_of:{src}", time=time.time(),
               duplicate_of=dict(packet=src, out=str(other_dir), remedy_episode=other.get("episode_id"), actions_sha16=other.get("actions_sha16")))
    with open(Path(rdir) / "records" / f"{name}.jsonl", "a") as f:
        f.write(json.dumps(new, default=str) + "\n")
    return new


def decided(log: Path) -> dict:
    """{(packet id, verdict_sha256): row} of the decisions in the remedy log (rows with an `error` field are not decisions).
    A decision belongs to one content of the verdict: a verdict changed afterwards has another hash and is not decided."""
    done = {}
    for r in _jsonl(log):
        if r.get("packet") and r.get("verdict_sha256") and not r.get("error"):
            done[(r["packet"], r["verdict_sha256"])] = r
    return done


def attempt_environment(att: dict, MD) -> None:
    """Make the remedy run in the environment of the failed attempt: its camera size, environment seed and control rate are
    set for this process (a remedy demonstration must look like the task's other demonstrations). The step budget cannot be
    changed after start-up: another one raises, with the variable to set."""
    budget = int(att.get("max_steps", MD.RECORDED_MAX_STEPS))
    if budget != MD.step_budget():
        raise RuntimeError(f"the attempt {att.get('episode_id')} was made with LG_MAX_STEPS={budget}, this call runs with "
                           f"{MD.step_budget()}: call apply_remedies.py with LG_MAX_STEPS={budget}")
    MD.environment_settings(att.get("camera"), att.get("env_seed"), att.get("control_freq"))


def apply_one(it, a, out: Path, led: Path, MD, flow, RM, resolve, TaskSpec):
    """The remedy of one verdict; returns the log row, or None in --dry-run (the plan is printed, nothing is written). Raises on
    anything that cannot be done."""
    jd, pid, v, pk = it["judge_dir"], it["packet"], it["verdict"], it["pk"]
    row = dict(packet=pid, judge_dir=str(jd), verdict_sha256=it["verdict_sha256"], episode=pk.get("episode_id"), verdict_class=v["class"],
               judge_remedy=v.get("remedy"), plan=None, time=time.time())

    def finish(r):                                       # --dry-run: the plan only
        if a.dry_run:
            print(json.dumps(r, default=str), flush=True); return None
        return r
    if not pk.get("run_dir"):
        return finish(dict(row, skipped="record-only packet (no run directory): the remedies start from the run directory of a "
                                        "make_demos attempt"))
    att, records = failed_attempt(pk); bddl = Path(att["bddl"]); name = att["name"]
    if att.get("accepted"):
        return finish(dict(row, name=name, skipped=f"the attempt {att['episode_id']} was made again after the packet was built and is "
                                                   f"accepted: no remedy applies"))
    s0 = resolve(bddl.read_text()); chain, chain_args = RM.alt_chain(s0)
    prev = att.get("remedy") if isinstance(att.get("remedy"), dict) else {}
    if chain is not None and prev.get("chain") == chain:   # the failed attempt was itself a run of this chain: it is not tried twice
        chain = chain_args = None
    pl = RM.plan(v["class"], v.get("remedy"), chain is not None)
    row.update(episode=att["episode_id"], name=name, bddl=str(bddl), plan=pl["kind"])
    if not pl["run"]:
        if pl["kind"] in ("ledger_infeasible", "ledger_needs_skill"):
            row["ledger"] = "infeasible.csv" if pl["kind"] == "ledger_infeasible" else "needs_skill.csv"
            if not a.dry_run:
                lrow = dict(task_id=name, bddl_stem=bddl.stem, episode=att["episode_id"], remedy=v.get("remedy") or "", source="apply_remedies",
                            reason=str(v.get("notes") or "")[:2000], evidence="; ".join(map(str, v.get("evidence") or []))[:400])
                lrow["class"] = v["class"]
                row["ledger_written"] = RM.ledger_append(led / row["ledger"], lrow)
        return finish(row)
    # the task's own list of initial states: for the packet of a failed remedy run, the list of the original task
    task_records = prev.get("task_records") or str(records)
    if pl.get("init") == "same":
        sid, init = int(att["state"]), att["init_file"]
    else:
        nxt = next_state(task_states(task_records, name), int(att["state"]))
        if nxt is None:
            return finish(dict(row, skipped="no other initial state beside the failed one in the task's list"))
        sid, init = nxt
    row.update(state=sid, init_file=init)
    extra_set = list(pl.get("set") or []) + (RM.speed_tokens(pl["speed"]) if pl.get("speed") else [])
    a_gen = flow.run_args(set=list(att["gen_set"]) + extra_set, set_task=list(att["gen_set_task"]), no_render=True, fail_retries=0)
    spec = TaskSpec(s0.primitive, chain_args, list(s0.goal)) if pl["kind"] == "alt_chain" else None
    instruction, instr_extra = RM.chain_instruction(chain if pl["kind"] == "alt_chain" else None, att["instruction"])
    rdir = out / pl["kind"] / pid                        # one directory per packet: its own records, runs and npz
    key = run_key(name, bddl, sid, init, a_gen.set, a_gen.set_task, chain if spec is not None else None)
    crashed = _crashed                                   # an attempt that raised is no verdict on the remedy
    atts = packet_attempts(rdir, name)
    if not [r for r in atts if not crashed(r)]:          # no attempt of its own yet: was this very run made for another packet?
        same = next(((d, r) for d, r in remedy_attempts(out, name)
                     if d != rdir and (r.get("remedy") or {}).get("run_key") == key and not crashed(r)), None)
        if same is not None:
            d, r = same; src = (r.get("remedy") or {}).get("from_packet") or d.name
            was = "accepted" if r.get("accepted") else f"rejected ({r.get('reason')})"
            return finish(dict(row, run_key=key, accepted=0, reason=f"same_run_as:{src}", remedy_episode=r.get("episode_id"),
                               same_run_as=dict(packet=src, out=str(d), remedy_episode=r.get("episode_id"), accepted=int(bool(r.get("accepted"))),
                                                reason=r.get("reason"), npz=r.get("npz")),
                               skipped=f"same remedy run as packet {src} ({d}): the task, the initial state and the options are equal; "
                                       f"not run again (that attempt, {r.get('episode_id')}, was {was})"))
    if a.dry_run:
        return finish(row)
    remedy = dict(kind=pl["kind"], set=extra_set, chain=(chain if spec is not None else None), from_packet=pid,
                  judge_variant=pl.get("judge_variant"), init_file=init, state=sid, task_records=task_records,
                  verdict_sha256=it["verdict_sha256"], run_key=key)
    row["out"] = str(rdir)
    if atts and all(crashed(r) for r in atts):           # an earlier try crashed: keep it aside and start from clean records
        k = 1
        while (rdir.parent / f"{pid}.failed{k}").exists():
            k += 1
        rdir.rename(rdir.parent / f"{pid}.failed{k}"); atts = []
    if atts:                                             # an earlier call made the attempt (interrupted before the log row, or the
        row["attempt_from_earlier_call"] = True; end = {}    # verdict was changed to one of the same plan): it is not repeated
    else:
        attempt_environment(att, MD)                     # the camera size, seed, control rate and step budget of the failed attempt
        end = MD.run_task(bddl, [init], rdir, name, 1, a_gen, attempt_timeout=a.attempt_timeout, max_attempts=1, spec=spec,
                          state_ids=[sid], extra=dict(remedy=remedy, **instr_extra), instruction=(instruction if instr_extra else None))
        atts = packet_attempts(rdir, name)
    if not atts:                                         # e.g. no model signature: nothing ran, so nothing is decided
        raise RuntimeError(f"the remedy made no attempt (task end: {end.get('end')}, {end.get('freeze') or ''})")
    last = atts[-1]
    if crashed(last):                                    # the attempt raised: not a decision about the remedy
        raise RuntimeError(f"the remedy attempt {last.get('episode_id')} crashed ({last['reason']})")
    if last.get("accepted") and last.get("actions_sha16"):   # no action sequence twice among the remedy episodes of the task
        dup = next(((d, r) for d, r in remedy_attempts(out, name)
                    if d != rdir and r.get("accepted") and r.get("actions_sha16") == last["actions_sha16"]), None)
        if dup is not None:
            last = demote_duplicate(rdir, name, last, *dup); row["duplicate_of"] = last["duplicate_of"]
    if row.get("attempt_from_earlier_call") and isinstance(last.get("remedy"), dict):
        remedy = last["remedy"]                          # the attempt's own block: the verdict it was made for
    row.update(remedy=remedy, accepted=int(bool(last.get("accepted"))), reason=last.get("reason"), remedy_episode=last.get("episode_id"),
               npz=last.get("npz"), end=end.get("end"))
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verdicts", nargs="+", required=True, help="judge directories written by scripts/judge_failures.py "
                    "(judge_index.json and one verdict.json per packet)")
    ap.add_argument("--out", required=True, help="output directory of the remedy attempts and of the log of applied verdicts")
    ap.add_argument("--ledger-dir", default=None, help="directory of infeasible.csv and needs_skill.csv (default: --out)")
    ap.add_argument("--attempt-timeout", type=int, default=900, help="wall-time cap of one remedy attempt in seconds (default 900)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan of every verdict; run nothing and write nothing")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_demos as MD
    from libero_generator.runtime import flow, remedies as RM
    from libero_generator.tasks import resolve
    from libero_generator.tasks.resolve import TaskSpec
    out = Path(a.out); led = Path(a.ledger_dir) if a.ledger_dir else out; log = out / "remedy_log.jsonl"
    items, problems = verdicts(a.verdicts)
    for m in problems:
        print(f"error: {m}", flush=True)
    done = decided(log); errors = 0; skipped = 0; seen = {}
    for it in items:
        pid, v, vh, jd = it["packet"], it["verdict"], it["verdict_sha256"], it["judge_dir"]
        problem = it["problem"]
        if problem is None:
            ident = (vh, it["pk"].get("run_dir"), it["pk"].get("episode_id"))
            if pid not in seen:
                seen[pid] = (ident, jd)
            elif seen[pid][0] == ident:                  # the same packet and verdict through another judge directory: once
                print(f"skip {pid} in {jd}: the same verdict of this packet was read from {seen[pid][1]}", flush=True); skipped += 1; continue
            elif seen[pid][0][1:] == ident[1:]:
                problem = (f"conflicting verdicts for this packet: {seen[pid][1]} and {jd} disagree; the one of {seen[pid][1]} was "
                           f"used. Remove one of the two verdict.json files")
            else:
                problem = (f"two different packets have the id {pid} ({seen[pid][1]} and {jd}); the one of {seen[pid][1]} was used. "
                           f"Apply them into different --out directories")
        if problem is None and (pid, vh) in done:
            print(f"skip {pid}: this verdict is already decided (plan {done[(pid, vh)].get('plan')})", flush=True); skipped += 1; continue
        prior = [r for (p, h), r in done.items() if p == pid and h != vh] if problem is None else []
        try:
            if problem:
                raise ValueError(problem)
            if prior:
                print(f"CHANGED {pid}: the verdict differs from the one applied before (was class "
                      f"{', '.join(str(r.get('verdict_class')) for r in prior)}, now {v['class']}); the new verdict is applied"
                      + "".join(f"; the row in {r['ledger']} of the earlier verdict stays, remove it by hand if it no longer holds"
                                for r in prior if r.get("ledger"))
                      + "".join(f"; the remedy directory {r['out']} of the earlier verdict stays" for r in prior if r.get("out")), flush=True)
            row = apply_one(it, a, out, led, MD, flow, RM, resolve, TaskSpec)
            if row is not None and prior:
                row["supersedes"] = [dict(verdict_sha256=r.get("verdict_sha256"), verdict_class=r.get("verdict_class"), plan=r.get("plan"))
                                     for r in prior]
        except Exception as e:  # noqa: BLE001  (one unusable verdict or failed remedy must not stop the batch)
            if not problem:                              # an unusable verdict is explained by its row; anything else: the trace
                traceback.print_exc()
            row = dict(packet=pid, judge_dir=str(jd), verdict_sha256=vh, verdict_class=(v or {}).get("class"),
                       judge_remedy=(v or {}).get("remedy"), time=time.time(), error=f"{type(e).__name__}: {str(e)[:400]}")
            errors += 1
            if a.dry_run:
                print(json.dumps(row, default=str), flush=True); continue
        if row is None:
            continue
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(json.dumps({k: row.get(k) for k in ("packet", "verdict_class", "plan", "accepted", "reason", "ledger", "skipped", "error")}), flush=True)
    if items and skipped == len(items):
        print(f"nothing left to do: {skipped} verdict(s) already decided", flush=True)
    if errors:
        print(f"{errors} verdict(s) could not be applied (rows with `error` in {log}); they are tried again at the next call", flush=True)
    if problems:
        print(f"{len(problems)} judge director{'y' if len(problems) == 1 else 'ies'} could not be used (lines starting with `error:` above)", flush=True)
    return 1 if (errors or problems) else 0


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    sys.exit(main())
