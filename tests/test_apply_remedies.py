"""scripts/apply_remedies.py without the simulator: make_demos.run_task is a stub that writes the attempt record a real run
would; the batch logic (one directory per packet, guards, the remedy log) is the real code."""
import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
BDDL = REPO / "examples" / "moka_pot_between" / "moka_pot_between.bddl"
NAME = "RU-T-0001"


def _verdict(cls, remedy):
    return {"class": cls, "remedy": remedy, "confidence": 0.7, "evidence": ["seen"], "notes": "n"}


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """A demos directory with failed attempts of one task (header record + attempt records, as make_demos writes them), their
    packets and a judge directory; `loop.add(...)` adds a packet. `loop.inits` are the task's initial-state files in the order
    of their state index; the directory also holds a file of another task, which no remedy may use."""
    import apply_remedies as AR
    import make_demos as MD
    from libero_generator.runtime import flow
    from libero_generator.runtime.failure_judge import REMEDIES  # noqa: F401  (the tables the verdicts must fit)
    real_sig = inspect.signature(MD.run_task)             # the stub below is called exactly as the real run_task would be
    demos = tmp_path / "demos"; (demos / "records").mkdir(parents=True); (demos / "inits").mkdir()
    files = [demos / "inits" / f"init_{i}.npz" for i in range(1, 13)]             # init_1 ... init_12: sorted by name, init_10
    for i, f in enumerate(files):                                                 # comes before init_2
        f.write_bytes(b"state %d" % i)
    (demos / "inits" / "init_1b_other_task.npz").write_bytes(b"another task")      # sorts between init_1 and init_2
    (demos / "inits" / "other_task_0.npz").write_bytes(b"another task")
    with open(demos / "records" / f"{NAME}.jsonl", "w") as f:
        f.write(json.dumps(dict(kind="header", name=NAME, bddl=str(BDDL), inits={
            str(i): dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for i, p in enumerate(files)})) + "\n")
    fp = tmp_path / "fp"; jd = tmp_path / "judge"; jd.mkdir(); index = []

    class L:
        out = tmp_path / "remedies"; judge = jd; calls = []; behaviour = {}; inits = files; packets = fp; demos_dir = demos
        AR_ = AR; actions = {}                           # packet id -> actions_sha16 of its remedy episode (default: one per packet)

        @staticmethod
        def add(state, verdict, run_dir=True, record=True, indexed=True, instruction="take the moka pot off the stove", seed=None, **fields):
            eid = f"{NAME}-{state:04d}" + (f"_s{seed}" if seed is not None else ""); pid = f"runs__{eid}" if run_dir else f"record__{eid}"
            if record:
                rec = dict(kind="attempt", name=NAME, episode_id=eid, state=state, seed=seed, accepted=False, reason="generation_failed",
                           bddl=str(BDDL), init_file=str(files[state]), instruction=instruction,
                           gen_set=["a=1"], gen_set_task=["L-T-0001:b=2"])
                rec.update(fields)
                with open(demos / "records" / f"{NAME}.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
            (fp / pid).mkdir(parents=True)
            (fp / pid / "packet.json").write_text(json.dumps(dict(episode_id=eid, run_dir=(str(demos / "runs" / eid) if run_dir else None))))
            if indexed:
                index.append(dict(packet=pid, packet_dir=str(fp / pid)))
            (jd / "judge_index.json").write_text(json.dumps(index))
            (jd / pid).mkdir()
            L.verdict(pid, verdict)
            return pid

        @staticmethod
        def verdict(pid, verdict, judge_dir=None):
            """(Re)write the verdict of a packet."""
            (Path(judge_dir or jd) / pid / "verdict.json").write_text(verdict if isinstance(verdict, str) else json.dumps(verdict))

        @staticmethod
        def second_judge_dir(name="judge2"):
            """Another judge directory with the same index and no verdict yet."""
            d = tmp_path / name; d.mkdir()
            (d / "judge_index.json").write_text(json.dumps(index))
            for r in index:
                (d / r["packet"]).mkdir()
            return d

        @staticmethod
        def run(*extra, verdicts=None):
            return AR.main(["--verdicts", *map(str, verdicts or [jd]), "--out", str(L.out), *extra])

        @staticmethod
        def log():
            f = L.out / "remedy_log.jsonl"
            return [json.loads(l) for l in open(f)] if f.exists() else []

    def run_task(*args, **kw):
        b = real_sig.bind(*args, **kw)                   # TypeError when apply_remedies passes what run_task does not take
        given = dict(b.arguments); b.apply_defaults(); p = b.arguments
        out, name, extra, state_ids, init_files, a_gen = p["out"], p["name"], p["extra"], p["state_ids"], p["init_files"], p["a_gen"]
        pid = extra["remedy"]["from_packet"]
        L.calls.append(dict(packet=pid, out=Path(out), init=init_files[0], inits=list(init_files), set=list(a_gen.set), state=state_ids[0],
                            states=list(state_ids), set_task=list(a_gen.set_task), a_gen=a_gen, n=p["n"], bddl=p["bddl"], name=name,
                            max_attempts=p["max_attempts"], attempt_timeout=p["attempt_timeout"], spec=p["spec"], extra=extra,
                            instruction=p["instruction"], given=sorted(given)))
        how = L.behaviour.get(pid, "accept")
        if how == "raise":
            raise RuntimeError("simulator crashed")
        if how == "no_attempt":
            return dict(accepted=0, attempts=0, end="no_model_signature", made=0, accepted_made=0)
        eid = f"{name}-{state_ids[0]:04d}"
        rec = dict(kind="attempt", name=name, episode_id=eid, state=state_ids[0], accepted=(how == "accept"), bddl=str(p["bddl"]),
                   init_file=str(init_files[0]), instruction=p["instruction"] or "take the moka pot off the stove",
                   gen_set=list(a_gen.set), gen_set_task=list(a_gen.set_task),
                   reason={"accept": None, "reject": "collision", "error": "error:RuntimeError:boom"}[how],
                   npz=(f"{out}/npz/{eid}.npz" if how == "accept" else None), **extra)
        if how == "accept":                              # an accepted attempt has its action hash and its file
            rec["actions_sha16"] = L.actions.get(pid, hashlib.sha256(pid.encode()).hexdigest()[:16])
            (Path(out) / "npz").mkdir(parents=True, exist_ok=True); Path(rec["npz"]).write_bytes(b"episode")
        (Path(out) / "records").mkdir(parents=True, exist_ok=True)
        with open(Path(out) / "records" / f"{name}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return dict(accepted=int(how == "accept"), attempts=1, end="at_target" if how == "accept" else "attempt_cap", made=1)
    monkeypatch.setattr(MD, "run_task", run_task)
    L.flow = flow
    return L


def _tree(root):
    """Every file under `root` with its content (to show that a call wrote nothing)."""
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file()}


def test_every_packet_of_a_task_gets_its_own_attempt(loop):
    """Two failures of the same task and kind: both remedies run, each in its own directory, and each row reports its own attempt."""
    p0 = loop.add(0, _verdict("B", "retry_margin_tight")); p1 = loop.add(1, _verdict("B", "retry_margin_tight"))
    loop.behaviour[p1] = "reject"
    assert loop.run() == 0
    assert [c["packet"] for c in loop.calls] == [p0, p1]
    assert loop.calls[0]["out"] == loop.out / "margin_tight" / p0 and loop.calls[1]["out"] == loop.out / "margin_tight" / p1
    assert loop.calls[0]["init"] == str(loop.inits[0]) and loop.calls[0]["set"][0] == "a=1" and len(loop.calls[0]["set"]) > 1
    rows = {r["packet"]: r for r in loop.log()}
    assert rows[p0]["accepted"] == 1 and rows[p0]["npz"] and rows[p1]["accepted"] == 0 and rows[p1]["reason"] == "collision"
    assert loop.run() == 0 and len(loop.calls) == 2 and len(loop.log()) == 2         # decided packets are not run again


def test_class_d_takes_the_next_initial_state(loop):
    p = loop.add(11, _verdict("D", "retry_speed_0.7"))                               # the last state: wraps round to the first
    assert loop.run() == 0
    c = loop.calls[0]
    assert c["init"] == str(loop.inits[0]) and c["state"] == 0 and c["out"] == loop.out / "other_init_speed_0.7" / p
    assert any(t.startswith("v_max=") for t in c["set"])


def test_record_only_packet_is_skipped_with_a_reason(loop):
    p_rec = loop.add(0, _verdict("D", "retry_speed_0.7"), run_dir=False); p1 = loop.add(1, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 0
    rows = {r["packet"]: r for r in loop.log()}
    assert "record-only packet" in rows[p_rec]["skipped"] and "error" not in rows[p_rec] and rows[p1]["accepted"] == 1
    assert [c["packet"] for c in loop.calls] == [p1]


def test_unusable_verdicts_do_not_stop_the_batch(loop, capsys):
    p_json = loop.add(0, "{not json"); p_cls = loop.add(1, _verdict("Z", "retry_margin_tight"))
    p_idx = loop.add(2, _verdict("B", "retry_margin_tight"), indexed=False)
    p_norec = loop.add(3, _verdict("B", "retry_margin_tight"), record=False)
    p_ok = loop.add(4, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 1                                                          # errors are reported in the exit status
    rows = {r["packet"]: r for r in loop.log()}
    assert "cannot be parsed" in rows[p_json]["error"] and "invalid verdict" in rows[p_cls]["error"]
    assert "not in judge_index.json" in rows[p_idx]["error"] and "no make_demos attempt record" in rows[p_norec]["error"]
    assert rows[p_ok]["accepted"] == 1 and [c["packet"] for c in loop.calls] == [p_ok]
    assert "4 verdict(s) could not be applied" in capsys.readouterr().out


def test_instruction_that_cannot_be_rewritten_is_logged(loop, monkeypatch):
    """Class C with an alternative chain whose instruction rewrite raises ValueError: logged, the next verdict still runs."""
    from libero_generator.runtime import remedies as RM
    monkeypatch.setattr(RM, "alt_chain", lambda spec: ("tray_first", dict(steps=[])))
    p_c = loop.add(0, _verdict("C", "ledger_needs_skill")); p_b = loop.add(1, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 1
    rows = {r["packet"]: r for r in loop.log()}
    assert rows[p_c]["error"].startswith("ValueError") and "cannot rewrite" in rows[p_c]["error"]
    assert rows[p_b]["accepted"] == 1 and [c["packet"] for c in loop.calls] == [p_b]


def test_crashed_remedy_is_not_marked_done(loop):
    p0 = loop.add(0, _verdict("B", "retry_margin_tight")); p1 = loop.add(1, _verdict("B", "retry_margin_tight"))
    p2 = loop.add(2, _verdict("B", "retry_margin_tight"))
    loop.behaviour.update({p0: "raise", p1: "error", p2: "no_attempt"})
    assert loop.run() == 1
    rows = loop.log()
    assert len(rows) == 3 and all(r.get("error") and "accepted" not in r for r in rows)
    assert "simulator crashed" in rows[0]["error"] and "crashed (error:RuntimeError:boom)" in rows[1]["error"] and "made no attempt" in rows[2]["error"]
    loop.behaviour.clear()
    assert loop.run() == 0                                                          # all three are tried again and now decided
    assert [c["packet"] for c in loop.calls] == [p0, p1, p2, p0, p1, p2]
    done = [r for r in loop.log() if not r.get("error")]
    assert {r["packet"] for r in done} == {p0, p1, p2} and all(r["accepted"] == 1 for r in done)
    assert (loop.out / "margin_tight" / f"{p1}.failed1").is_dir()                   # the crashed try is kept aside, the new one started clean
    assert loop.run() == 0 and len(loop.calls) == 6


def test_interrupted_call_does_not_repeat_a_made_attempt(loop):
    """The attempt was recorded but the process died before the log row: the next call takes the recorded attempt."""
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    rdir = loop.out / "margin_tight" / p / "records"; rdir.mkdir(parents=True)
    (rdir / f"{NAME}.jsonl").write_text(json.dumps(dict(kind="attempt", episode_id=f"{NAME}-0000", accepted=True, reason=None, npz="x.npz")) + "\n")
    assert loop.run() == 0 and loop.calls == []
    row = loop.log()[0]
    assert row["accepted"] == 1 and row["attempt_from_earlier_call"] is True


def test_ledger_rows_and_dry_run(loop, capsys):
    p_a = loop.add(0, _verdict("A", "exclude_infeasible")); p_e = loop.add(1, _verdict("E", "human_review"))
    assert loop.run("--dry-run") == 0 and not (loop.out / "remedy_log.jsonl").exists() and loop.calls == []
    assert '"plan": "ledger_infeasible"' in capsys.readouterr().out
    assert loop.run() == 0
    rows = {r["packet"]: r for r in loop.log()}
    assert rows[p_a]["ledger"] == "infeasible.csv" and rows[p_a]["ledger_written"] and (loop.out / "infeasible.csv").exists()
    assert rows[p_e]["plan"] == "human_review" and loop.calls == []


# ------------------------------------------------------------------------------------------------ what the remedy run is called with
def test_remedy_call_arguments_class_b(loop):
    """Class B: ONE attempt (n 1, attempt cap 1, no fail-retries, not rendered) on the SAME state with the failed attempt's
    options followed by the `tight` preset; the task options and the instruction are passed on unchanged."""
    from libero_generator.runtime import remedies as RM
    p = loop.add(3, _verdict("B", "retry_margin_tight"))
    assert loop.run("--attempt-timeout", "123") == 0
    (c,) = loop.calls
    assert c["bddl"] == BDDL and c["name"] == NAME and c["n"] == 1 and c["max_attempts"] == 1 and c["attempt_timeout"] == 123
    assert c["inits"] == [str(loop.inits[3])] and c["states"] == [3]
    assert c["set"] == ["a=1"] + list(RM.PRESETS["tight"]) and c["set_task"] == ["L-T-0001:b=2"]
    assert c["a_gen"].fail_retries == 0 and c["a_gen"].no_render is True
    assert c["spec"] is None and c["instruction"] is None
    assert set(c["extra"]) == {"remedy"}
    rem = c["extra"]["remedy"]
    assert rem["kind"] == "margin_tight" and rem["from_packet"] == p and rem["set"] == list(RM.PRESETS["tight"]) and rem["chain"] is None
    assert rem["init_file"] == str(loop.inits[3]) and rem["state"] == 3 and rem["judge_variant"] is None
    assert rem["task_records"] == str(loop.demos_dir / "records" / f"{NAME}.jsonl") and len(rem["verdict_sha256"]) == 64
    (row,) = loop.log()
    assert row["plan"] == "margin_tight" and row["verdict_class"] == "B" and row["judge_remedy"] == "retry_margin_tight"
    assert row["state"] == 3 and row["init_file"] == str(loop.inits[3]) and row["out"] == str(loop.out / "margin_tight" / p)
    assert row["remedy_episode"] == f"{NAME}-0003" and row["end"] == "at_target" and row["verdict_sha256"] == rem["verdict_sha256"]
    assert row["remedy"] == rem and row["episode"] == f"{NAME}-0003" and row["name"] == NAME


def test_default_attempt_timeout(loop):
    loop.add(0, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 0 and loop.calls[0]["attempt_timeout"] == 900


def test_remedy_call_arguments_class_d(loop):
    """Class D: the next state of the task's list, the hand speed limits at 0.7 times the defaults, the judge's variant recorded."""
    from libero_generator.runtime import remedies as RM
    loop.add(3, _verdict("D", "retry_other_init"))
    assert loop.run() == 0
    (c,) = loop.calls
    assert c["inits"] == [str(loop.inits[4])] and c["states"] == [4] and c["n"] == 1 and c["max_attempts"] == 1
    assert c["set"] == ["a=1", "v_max=0.0091", "v_app=0.0035", "w_max=0.042"] == ["a=1"] + RM.speed_tokens(0.7)
    assert c["set_task"] == ["L-T-0001:b=2"] and c["a_gen"].fail_retries == 0 and c["spec"] is None and c["instruction"] is None
    rem = c["extra"]["remedy"]
    assert rem["kind"] == "other_init_speed_0.7" and rem["judge_variant"] == "retry_other_init" and rem["state"] == 4
    assert rem["init_file"] == str(loop.inits[4])
    (row,) = loop.log()
    assert row["remedy_episode"] == f"{NAME}-0004" and row["episode"] == f"{NAME}-0003" and row["state"] == 4


def test_class_c_alternative_chain_call(loop, monkeypatch):
    """Class C with an alternative chain: the same state, the chain's TaskSpec, and the instruction in the execution order
    (the original sentence kept in the record)."""
    from libero_generator.runtime import remedies as RM
    from libero_generator.tasks import resolve
    args = dict(steps=[dict(primitive="pick_and_place", args=dict(target="x", dest="y"))])
    monkeypatch.setattr(RM, "alt_chain", lambda spec: ("tray_first", args))
    old = "stack the left bowl on the right bowl and place them in the tray"
    p = loop.add(2, _verdict("C", "ledger_needs_skill"), instruction=old)
    assert loop.run() == 0
    (c,) = loop.calls
    s0 = resolve(BDDL.read_text())
    assert c["spec"] is not None and c["spec"].primitive == s0.primitive and c["spec"].args == args and list(c["spec"].goal) == list(s0.goal)
    assert c["instruction"] == "put the right bowl in the tray and stack the left bowl on it"
    assert c["extra"]["instruction_original"] == old and c["extra"]["instruction_note"] == RM.INSTRUCTION_NOTE["tray_first"]
    assert c["extra"]["remedy"]["chain"] == "tray_first" and c["extra"]["remedy"]["kind"] == "alt_chain" and c["extra"]["remedy"]["set"] == []
    assert c["states"] == [2] and c["inits"] == [str(loop.inits[2])] and c["set"] == ["a=1"] and c["out"] == loop.out / "alt_chain" / p
    assert not (loop.out / "needs_skill.csv").exists()


def test_class_c_without_chain_goes_to_the_needs_skill_ledger(loop):
    """No alternative chain applies to the task: no run, one row in needs_skill.csv under --ledger-dir with the judge's words."""
    v = dict(_verdict("C", "ledger_needs_skill"), notes="needs a side grasp of the pot", evidence=["frames/fail.png", "lift_max_m=0.0"])
    p = loop.add(1, v); led = loop.out.parent / "ledgers"
    assert loop.run("--ledger-dir", str(led)) == 0 and loop.calls == []
    rows = list(csv.DictReader(open(led / "needs_skill.csv")))
    assert len(rows) == 1 and not (loop.out / "needs_skill.csv").exists() and not (led / "infeasible.csv").exists()
    r = rows[0]
    assert r["task_id"] == NAME and r["bddl_stem"] == BDDL.stem and r["episode"] == f"{NAME}-0001" and r["class"] == "C"
    assert r["remedy"] == "ledger_needs_skill" and r["reason"] == "needs a side grasp of the pot" and r["source"] == "apply_remedies"
    assert r["evidence"] == "frames/fail.png; lift_max_m=0.0"
    (row,) = loop.log()
    assert row["packet"] == p and row["plan"] == "ledger_needs_skill" and row["ledger"] == "needs_skill.csv" and row["ledger_written"] is True
    assert "accepted" not in row and "out" not in row


def test_class_a_ledger_row_and_default_ledger_dir(loop):
    loop.add(0, dict(_verdict("A", "exclude_infeasible"), notes="taller than the shelf"))
    assert loop.run() == 0 and loop.calls == []
    (r,) = list(csv.DictReader(open(loop.out / "infeasible.csv")))
    assert r["class"] == "A" and r["remedy"] == "exclude_infeasible" and r["reason"] == "taller than the shelf" and r["episode"] == f"{NAME}-0000"
    assert not (loop.out / "needs_skill.csv").exists()


# ------------------------------------------------------------------------------------------------------- verdicts that are not usable
@pytest.mark.parametrize("text, why", [
    ("[]", "one JSON object, got list"), ('"A"', "one JSON object, got str"), ("null", "one JSON object, got NoneType"), ("7", "got int"),
    (json.dumps({"class": ["A"], "remedy": "exclude_infeasible", "confidence": 0.5, "evidence": ["x"]}), "class ['A'] not in A-E"),
    (json.dumps({"remedy": "retry_margin_tight", "confidence": 0.5, "evidence": ["x"]}), "class None not in A-E"),
    (json.dumps({"class": "b", "remedy": "retry_margin_tight", "confidence": 0.5, "evidence": ["x"]}), "class 'b' not in A-E"),
    (json.dumps({"class": "B", "remedy": {"x": 1}, "confidence": 0.5, "evidence": ["x"]}), "remedy {'x': 1} not in the table"),
    ("```", "cannot be parsed"), ("", "cannot be parsed"),
])
def test_verdict_that_is_not_a_usable_object_is_invalid_for_its_packet_only(loop, text, why):
    """Valid JSON that is not an object, or a class / remedy of the wrong type: an error row for THAT packet, the batch goes on,
    the exit status is 1."""
    p_ok0 = loop.add(0, _verdict("B", "retry_margin_tight")); p_bad = loop.add(1, text); p_ok2 = loop.add(2, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 1
    rows = {r["packet"]: r for r in loop.log()}
    assert set(rows) == {p_ok0, p_bad, p_ok2} and why in rows[p_bad]["error"] and "plan" not in rows[p_bad]
    assert rows[p_ok0]["accepted"] == 1 and rows[p_ok2]["accepted"] == 1 and [c["packet"] for c in loop.calls] == [p_ok0, p_ok2]
    assert loop.run() == 1 and len(loop.calls) == 2                                 # still invalid: reported again, the others are decided
    loop.verdict(p_bad, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 0 and [c["packet"] for c in loop.calls] == [p_ok0, p_ok2, p_bad]


def test_packet_json_that_is_not_an_object_is_an_error_row(loop):
    p = loop.add(0, _verdict("B", "retry_margin_tight")); p_ok = loop.add(1, _verdict("B", "retry_margin_tight"))
    (loop.packets / p / "packet.json").write_text("[1, 2]")
    assert loop.run() == 1
    rows = {r["packet"]: r for r in loop.log()}
    assert "packet.json cannot be read" in rows[p]["error"] and rows[p_ok]["accepted"] == 1


# ------------------------------------------------------------------------------------------------- a verdict changed after it was applied
def test_changed_verdict_is_applied_again(loop, capsys):
    """E was logged, then a person corrects the verdict to B: the next call runs B. The decision belongs to the verdict's content."""
    p = loop.add(0, _verdict("E", "human_review"))
    assert loop.run() == 0 and loop.calls == [] and loop.log()[0]["plan"] == "human_review"
    assert loop.run() == 0 and len(loop.log()) == 1
    assert f"skip {p}: this verdict is already decided" in capsys.readouterr().out
    loop.verdict(p, _verdict("B", "retry_margin_tight"))
    assert loop.run() == 0
    assert [c["packet"] for c in loop.calls] == [p]
    out = capsys.readouterr().out
    assert f"CHANGED {p}" in out and "was class E, now B" in out
    rows = loop.log()
    assert len(rows) == 2 and rows[1]["plan"] == "margin_tight" and rows[1]["accepted"] == 1
    assert rows[1]["supersedes"] == [dict(verdict_sha256=rows[0]["verdict_sha256"], verdict_class="E", plan="human_review")]
    assert rows[0]["verdict_sha256"] != rows[1]["verdict_sha256"] and "supersedes" not in rows[0]
    assert loop.run() == 0 and len(loop.calls) == 1 and len(loop.log()) == 2         # the corrected verdict is decided now
    assert "nothing left to do: 1 verdict(s) already decided" in capsys.readouterr().out


def test_needs_skill_verdict_changed_to_d_runs_and_names_the_stale_ledger_row(loop, capsys):
    p = loop.add(0, _verdict("C", "ledger_needs_skill"))
    assert loop.run() == 0 and loop.calls == [] and (loop.out / "needs_skill.csv").exists()
    loop.verdict(p, _verdict("D", "retry_other_init"))
    assert loop.run() == 0 and [(c["packet"], c["state"]) for c in loop.calls] == [(p, 1)]
    out = capsys.readouterr().out
    assert f"CHANGED {p}" in out and "the row in needs_skill.csv of the earlier verdict stays" in out
    assert loop.log()[-1]["plan"] == "other_init_speed_0.7" and loop.log()[-1]["supersedes"][0]["plan"] == "ledger_needs_skill"


def test_rewritten_verdict_with_the_same_content_is_not_a_new_verdict(loop):
    """Key order and whitespace of verdict.json do not make a new verdict."""
    v = _verdict("B", "retry_margin_tight"); p = loop.add(0, v)
    assert loop.run() == 0 and len(loop.calls) == 1
    loop.verdict(p, "```json\n" + json.dumps(dict(reversed(list(v.items()))), indent=3) + "\n```")
    assert loop.run() == 0 and len(loop.calls) == 1 and len(loop.log()) == 1


def test_changed_verdict_of_the_same_plan_takes_the_recorded_attempt(loop):
    """Only the notes changed (same class): the attempt is not made twice; the new row refers to the recorded attempt."""
    p = loop.add(0, _verdict("B", "retry_margin_tight")); loop.behaviour[p] = "reject"
    assert loop.run() == 0 and len(loop.calls) == 1
    loop.verdict(p, dict(_verdict("B", "retry_margin_tight"), notes="corrected notes"))
    assert loop.run() == 0 and len(loop.calls) == 1
    rows = loop.log()
    assert len(rows) == 2 and rows[1]["attempt_from_earlier_call"] is True and rows[1]["accepted"] == 0 and rows[1]["reason"] == "collision"
    assert rows[1]["supersedes"][0]["verdict_sha256"] == rows[0]["verdict_sha256"]
    att = [json.loads(l) for l in open(loop.out / "margin_tight" / p / "records" / f"{NAME}.jsonl")][-1]
    assert rows[1]["remedy"] == att["remedy"] == rows[0]["remedy"]                   # the row points at the attempt as it is recorded:
    assert rows[1]["remedy"]["verdict_sha256"] == rows[0]["verdict_sha256"] != rows[1]["verdict_sha256"]   # made for the first verdict


def test_log_rows_without_a_verdict_hash_are_not_decisions(loop):
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    loop.out.mkdir()
    (loop.out / "remedy_log.jsonl").write_text(json.dumps(dict(packet=p, plan="human_review", verdict_class="E")) + "\n{broken")
    assert loop.run() == 0 and [c["packet"] for c in loop.calls] == [p]


def test_decided_reads_the_log(tmp_path):
    import apply_remedies as AR
    log = tmp_path / "remedy_log.jsonl"
    assert AR.decided(log) == {}
    rows = [dict(packet="p1", verdict_sha256="h1", plan="x"), dict(packet="p1", verdict_sha256="h2", error="boom"),
            dict(packet="p2", verdict_sha256="h1", plan="y"), dict(verdict_sha256="h9"), dict(packet="p3")]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n{partial")
    assert set(AR.decided(log)) == {("p1", "h1"), ("p2", "h1")}


# -------------------------------------------------------------------------------------------- the packet of a failed remedy run
def test_failed_remedy_goes_through_the_loop_again_as_its_own_packet(loop):
    """A rejected remedy attempt: its run directory gets the packet id <packet>__r1-<kind>, which is applied in its own directory and
    is not skipped as decided; a class D second round takes the next state of the ORIGINAL task's list."""
    from libero_generator.runtime import failure_packet as FP
    p = loop.add(5, _verdict("D", "retry_speed_0.7")); loop.behaviour[p] = "reject"
    assert loop.run() == 0
    (row,) = loop.log()
    assert row["accepted"] == 0 and row["remedy_episode"] == f"{NAME}-0006"
    run2 = Path(row["out"]) / "runs" / row["remedy_episode"]; run2.mkdir(parents=True)
    p2, origin = FP.packet_id(run2)
    assert p2 == f"{p}__r1-other_init_speed_0.7" and origin == dict(from_packet=p, round=1, kind="other_init_speed_0.7")
    (loop.packets / p2).mkdir()
    (loop.packets / p2 / "packet.json").write_text(json.dumps(dict(episode_id=row["remedy_episode"], run_dir=str(run2))))
    index = json.loads((loop.judge / "judge_index.json").read_text()) + [dict(packet=p2, packet_dir=str(loop.packets / p2))]
    (loop.judge / "judge_index.json").write_text(json.dumps(index))
    (loop.judge / p2).mkdir(); loop.verdict(p2, _verdict("D", "retry_speed_0.7"))
    assert loop.run() == 0
    assert [(c["packet"], c["state"], c["init"]) for c in loop.calls] == [(p, 6, str(loop.inits[6])), (p2, 7, str(loop.inits[7]))]
    assert loop.calls[1]["out"] == loop.out / "other_init_speed_0.7" / p2 and loop.calls[1]["out"] != loop.calls[0]["out"]
    assert loop.calls[1]["extra"]["remedy"]["task_records"] == str(loop.demos_dir / "records" / f"{NAME}.jsonl")
    rows = loop.log()
    assert [r["packet"] for r in rows] == [p, p2] and rows[1]["accepted"] == 1
    run3 = Path(rows[1]["out"]) / "runs" / rows[1]["remedy_episode"]
    assert FP.packet_id(run3)[0] == f"{p2}__r2-other_init_speed_0.7"                 # the third round keeps counting


# ------------------------------------------------------------------------------------------------- judge directories that give nothing
def test_missing_judge_directory_is_an_error(loop, capsys):
    assert loop.run(verdicts=[loop.out.parent / "typo"]) == 1
    out = capsys.readouterr().out
    assert "no such judge directory" in out and "1 judge directory could not be used" in out
    assert not loop.out.exists()


def test_judge_directory_without_a_verdict_is_an_error(loop, capsys):
    d = loop.second_judge_dir()
    assert loop.run(verdicts=[d]) == 1
    assert "0 verdicts found" in capsys.readouterr().out and not loop.out.exists()


def test_judge_directory_without_an_index_is_an_error(loop, capsys):
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    (loop.judge / "judge_index.json").unlink()
    assert loop.run() == 1 and loop.calls == []
    assert "judge_index.json cannot be read" in capsys.readouterr().out
    (loop.judge / "judge_index.json").write_text(json.dumps({"packet": p}))        # not a list of rows
    assert loop.run() == 1 and loop.calls == []


def test_a_bad_judge_directory_does_not_stop_the_good_one(loop, capsys):
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    assert loop.run(verdicts=[loop.out.parent / "typo", loop.judge]) == 1
    assert [c["packet"] for c in loop.calls] == [p] and loop.log()[0]["accepted"] == 1
    assert loop.run() == 0                                                          # the good directory alone: all decided, exit 0


# ------------------------------------------------------------------------------------------------- class D and the task's own list
@pytest.mark.parametrize("state, want", [(0, 1), (1, 2), (8, 9), (9, 10), (10, 11), (11, 0)])
def test_class_d_follows_the_tasks_list_in_numeric_order(loop, state, want):
    """init_1, init_2, ..., init_12 in the order of the list: after init_1 comes init_2 (not init_10, and never the file of
    another task that stands between them in the directory), after init_9 init_10, after the last the first."""
    loop.add(state, _verdict("D", "retry_other_init"))
    assert loop.run() == 0
    (c,) = loop.calls
    assert c["states"] == [want] and c["inits"] == [str(loop.inits[want])] and Path(c["init"]).name == f"init_{want + 1}.npz"
    assert loop.log()[0]["remedy_episode"] == f"{NAME}-{want:04d}"


def test_next_state_never_leaves_the_task_and_checks_the_file(loop, tmp_path):
    AR = loop.AR_
    rec = loop.demos_dir / "records" / f"{NAME}.jsonl"
    states = AR.task_states(rec, NAME)
    assert sorted(states) == list(range(12)) and [states[i]["file"] for i in range(12)] == [str(f) for f in loop.inits]
    assert AR.task_states(rec, "RU-T-0002") == {}                                   # rows of another name do not count
    assert AR.next_state(states, 1) == (2, str(loop.inits[2]))
    with pytest.raises(ValueError, match="not in the task's list"):
        AR.next_state(states, 99)
    assert AR.next_state({3: states[3]}, 3) is None
    loop.inits[2].write_bytes(b"replaced by another file")
    with pytest.raises(ValueError, match="not the file the task was run with"):
        AR.next_state(states, 1)
    assert AR.next_state({1: states[1], 2: dict(file=str(loop.inits[2]), sha256=None)}, 1) == (2, str(loop.inits[2]))


def test_class_d_with_a_replaced_initial_state_file_is_an_error(loop):
    p = loop.add(1, _verdict("D", "retry_other_init")); loop.inits[2].write_bytes(b"replaced")
    assert loop.run() == 1 and loop.calls == []
    assert "not the file the task was run with" in loop.log()[0]["error"] and loop.log()[0]["packet"] == p


def test_class_d_with_one_state_in_the_list_is_skipped(loop):
    """Records without a header: the list is what the attempt records of the task name. One state -> no other state, although
    the directory holds more files."""
    rec = loop.demos_dir / "records" / f"{NAME}.jsonl"; rec.write_text("")
    p = loop.add(4, _verdict("D", "retry_other_init"))
    assert loop.run() == 0 and loop.calls == []
    (row,) = loop.log()
    assert row["packet"] == p and "no other initial state" in row["skipped"] and row["plan"] == "other_init_speed_0.7" and "accepted" not in row
    assert loop.run() == 0 and len(loop.log()) == 1


def test_class_d_without_a_header_uses_the_states_of_the_attempt_records(loop):
    rec = loop.demos_dir / "records" / f"{NAME}.jsonl"; rec.write_text("")
    loop.add(10, _verdict("E", "human_review")); p2 = loop.add(2, _verdict("D", "retry_other_init")); loop.add(7, _verdict("E", "human_review"))
    assert loop.run() == 0
    assert [(c["packet"], c["states"], c["inits"]) for c in loop.calls] == [(p2, [7], [str(loop.inits[7])])]   # 2 -> 7 -> 10 -> 2


# ------------------------------------------------------------------------------------------------ one packet, two judge directories
def test_same_packet_in_two_judge_directories_is_applied_once(loop, capsys):
    v = _verdict("B", "retry_margin_tight"); p = loop.add(0, v)
    d2 = loop.second_judge_dir(); loop.verdict(p, v, d2)
    assert loop.run(verdicts=[loop.judge, d2]) == 0
    assert len(loop.calls) == 1 and len(loop.log()) == 1
    assert f"skip {p} in {d2}" in capsys.readouterr().out
    assert loop.run(verdicts=[d2, loop.judge]) == 0 and len(loop.calls) == 1 and len(loop.log()) == 1


def test_same_judge_directory_given_twice_is_read_once(loop, capsys):
    loop.add(0, _verdict("E", "human_review"))
    assert loop.run(verdicts=[loop.judge, loop.judge]) == 0 and len(loop.log()) == 1
    assert "given twice" in capsys.readouterr().out


def test_conflicting_verdicts_for_one_packet_apply_the_first_and_report_the_second(loop, capsys):
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    d2 = loop.second_judge_dir(); loop.verdict(p, _verdict("D", "retry_other_init"), d2)
    assert loop.run(verdicts=[loop.judge, d2]) == 1
    assert [(c["packet"], c["out"].parent.name) for c in loop.calls] == [(p, "margin_tight")]      # one run, of the first verdict
    rows = loop.log()
    assert len(rows) == 2 and rows[0]["accepted"] == 1 and "conflicting verdicts" in rows[1]["error"] and rows[1]["judge_dir"] == str(d2)
    assert loop.run(verdicts=[loop.judge, d2]) == 1 and len(loop.calls) == 1        # the conflict stays an error until it is resolved
    (d2 / p / "verdict.json").unlink()
    assert loop.run(verdicts=[loop.judge, d2]) == 1                                 # d2 now holds no verdict at all
    loop.verdict(p, _verdict("B", "retry_margin_tight"), d2)
    assert loop.run(verdicts=[loop.judge, d2]) == 0 and len(loop.calls) == 1


def test_two_packets_with_one_id_are_reported(loop):
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    d2 = loop.second_judge_dir(); loop.verdict(p, _verdict("B", "retry_margin_tight"), d2)
    other = loop.out.parent / "fp_other" / p; other.mkdir(parents=True)
    (other / "packet.json").write_text(json.dumps(dict(episode_id=f"{NAME}-0000", run_dir=str(loop.out.parent / "demos_b" / "runs" / f"{NAME}-0000"))))
    (d2 / "judge_index.json").write_text(json.dumps([dict(packet=p, packet_dir=str(other))]))
    assert loop.run(verdicts=[loop.judge, d2]) == 1 and len(loop.calls) == 1
    assert "two different packets have the id" in loop.log()[1]["error"]


# ------------------------------------------------------------------------------------------------------------------ --dry-run
def test_dry_run_writes_nothing(loop, capsys, tmp_path):
    """Every kind of verdict, also a record-only packet and an invalid one: --dry-run prints the plans and leaves the disk as it
    was (no --out directory, no log, no ledger)."""
    p_a = loop.add(0, _verdict("A", "exclude_infeasible")); p_b = loop.add(1, _verdict("B", "retry_margin_tight"))
    p_c = loop.add(2, _verdict("C", "ledger_needs_skill")); p_d = loop.add(3, _verdict("D", "retry_speed_0.7"))
    p_e = loop.add(4, _verdict("E", "human_review")); p_rec = loop.add(5, _verdict("D", "retry_speed_0.7"), run_dir=False)
    before = _tree(tmp_path); led = tmp_path / "ledgers"
    assert loop.run("--dry-run", "--ledger-dir", str(led)) == 0
    assert _tree(tmp_path) == before and not loop.out.exists() and not led.exists() and loop.calls == []
    plans = {r["packet"]: r for r in map(json.loads, (l for l in capsys.readouterr().out.splitlines() if l.startswith("{")))}
    assert {k: r["plan"] for k, r in plans.items()} == {p_a: "ledger_infeasible", p_b: "margin_tight", p_c: "ledger_needs_skill",
                                                       p_d: "other_init_speed_0.7", p_e: "human_review", p_rec: None}
    assert plans[p_d]["init_file"] == str(loop.inits[4]) and plans[p_d]["state"] == 4 and plans[p_b]["state"] == 1
    assert "record-only packet" in plans[p_rec]["skipped"] and plans[p_a]["ledger"] == "infeasible.csv" and "ledger_written" not in plans[p_a]
    loop.add(6, "[]")
    before = _tree(tmp_path)
    assert loop.run("--dry-run") == 1 and _tree(tmp_path) == before                 # an invalid verdict: reported, still nothing written
    assert loop.run() == 1 and len(loop.log()) == 7 and len(loop.calls) == 2        # the real call does what the dry run printed


def test_record_only_packet_is_decided_once(loop):
    p = loop.add(0, _verdict("D", "retry_speed_0.7"), run_dir=False)
    assert loop.run() == 0 and loop.run() == 0
    assert len(loop.log()) == 1 and loop.log()[0]["packet"] == p and loop.log()[0]["verdict_sha256"]


# ------------------------------------------------------------------------------------------- the record of an attempt that was made again
def test_remedy_starts_from_the_last_record_of_the_attempt(loop):
    """make_demos makes an attempt that raised again under the same episode id: the remedy takes the options of the record that
    counts (the last one), not of the one that raised; a record that is no attempt does not count."""
    p = loop.add(0, _verdict("B", "retry_margin_tight"), reason="error:ValueError:bad option", gen_set=["a=BAD"])
    recs = loop.demos_dir / "records" / f"{NAME}.jsonl"
    with open(recs, "a") as f:
        f.write(json.dumps(dict(kind="attempt", name=NAME, episode_id=f"{NAME}-0000", state=0, seed=None, accepted=False, reason="collision",
                                bddl=str(BDDL), init_file=str(loop.inits[0]), instruction="take the moka pot off the stove",
                                gen_set=["a=2"], gen_set_task=[])) + "\n")
        f.write(json.dumps(dict(kind="note", name=NAME, episode_id=f"{NAME}-0000", gen_set=["a=NOTE"], accepted=True)) + "\n")
    assert loop.run() == 0
    (c,) = loop.calls
    assert c["set"][0] == "a=2" and "a=BAD" not in c["set"] and "a=NOTE" not in c["set"] and c["set_task"] == []
    assert loop.AR_.failed_attempt(dict(run_dir=str(loop.demos_dir / "runs" / f"{NAME}-0000")))[0]["reason"] == "collision"


def test_packet_of_an_attempt_that_was_made_again_and_accepted_is_skipped(loop):
    p = loop.add(0, _verdict("B", "retry_margin_tight"), reason="error:RuntimeError:boom")
    with open(loop.demos_dir / "records" / f"{NAME}.jsonl", "a") as f:
        f.write(json.dumps(dict(kind="attempt", name=NAME, episode_id=f"{NAME}-0000", state=0, accepted=True, bddl=str(BDDL),
                                init_file=str(loop.inits[0]), instruction="x", gen_set=[], gen_set_task=[])) + "\n")
    assert loop.run() == 0 and loop.calls == []
    (row,) = loop.log()
    assert "made again" in row["skipped"] and "accepted" not in row and "error" not in row
    assert loop.run() == 0 and len(loop.log()) == 1                                  # a decision: not tried again


# ----------------------------------------------------------------------------------------------- no demonstration twice
def test_two_packets_with_the_same_remedy_run_give_one_attempt(loop, capsys):
    """State 3 failed at seed None and at seed 1, both judged D: both remedies are state 4 at seed None with the same options.
    The run is made once; the second packet's row names the first."""
    p0 = loop.add(3, _verdict("D", "retry_speed_0.7")); p1 = loop.add(3, _verdict("D", "retry_other_init"), seed=1)
    assert p0 != p1 and loop.run("--dry-run") == 0 and loop.calls == []              # nothing made yet: both are planned
    capsys.readouterr()
    assert loop.run() == 0
    assert [c["packet"] for c in loop.calls] == [p0]
    rows = {r["packet"]: r for r in loop.log()}
    key = loop.calls[0]["extra"]["remedy"]["run_key"]
    assert rows[p0]["accepted"] == 1 and rows[p0]["remedy"]["run_key"] == key and len(key) == 16 and "same_run_as" not in rows[p0]
    r1 = rows[p1]
    assert r1["accepted"] == 0 and r1["reason"] == f"same_run_as:{p0}" and r1["run_key"] == key and r1["plan"] == "other_init_speed_0.7"
    assert r1["same_run_as"] == dict(packet=p0, out=str(loop.out / "other_init_speed_0.7" / p0), remedy_episode=f"{NAME}-0004", accepted=1,
                                     reason=None, npz=rows[p0]["npz"])
    assert f"same remedy run as packet {p0}" in r1["skipped"] and "was accepted" in r1["skipped"] and "out" not in r1 and "npz" not in r1
    assert not (loop.out / "other_init_speed_0.7" / p1).exists()                     # no directory, no episode for the second packet
    assert len(list(loop.out.glob("*/*/npz/*.npz"))) == 1
    out = capsys.readouterr().out
    assert f"same_run_as:{p0}" in out
    assert loop.run() == 0 and len(loop.calls) == 1 and len(loop.log()) == 2         # both decided
    p2 = loop.add(3, _verdict("D", "retry_speed_0.7"), seed=2)
    capsys.readouterr()
    assert loop.run("--dry-run") == 0 and loop.calls[1:] == []                       # the dry run says it as well, and writes nothing
    plan = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith("{")][-1]
    assert plan["packet"] == p2 and plan["reason"] == f"same_run_as:{p0}" and len(loop.log()) == 2


def test_same_remedy_run_that_was_rejected_or_raised(loop):
    """A rejected run is not made a second time either (same state, same options, same seed: the same outcome); a run that
    raised is no outcome, so the second packet makes its own attempt."""
    p0 = loop.add(3, _verdict("D", "retry_speed_0.7")); p1 = loop.add(3, _verdict("D", "retry_speed_0.7"), seed=1)
    loop.behaviour[p0] = "reject"
    assert loop.run() == 0 and [c["packet"] for c in loop.calls] == [p0]
    r1 = loop.log()[1]
    assert r1["reason"] == f"same_run_as:{p0}" and r1["same_run_as"]["accepted"] == 0 and r1["same_run_as"]["reason"] == "collision"
    assert "was rejected (collision)" in r1["skipped"]
    q0 = loop.add(7, _verdict("D", "retry_speed_0.7")); q1 = loop.add(7, _verdict("D", "retry_speed_0.7"), seed=1)
    loop.behaviour[q0] = "error"
    assert loop.run() == 1                                                          # q0 raised: an error row; q1 runs on its own
    assert [c["packet"] for c in loop.calls] == [p0, q0, q1]
    rows = {r["packet"]: r for r in loop.log()}
    assert rows[q1]["accepted"] == 1 and "same_run_as" not in rows[q1] and "crashed" in rows[q0]["error"]
    loop.behaviour.clear()
    assert loop.run() == 0 and [c["packet"] for c in loop.calls][3:] == []           # q0 again: q1 made that run, nothing is run
    assert [r for r in loop.log() if r["packet"] == q0][-1]["reason"] == f"same_run_as:{q1}"


def test_run_key_tells_runs_apart(loop):
    """Another state, another option, another class (other options) or another task: another run."""
    AR = loop.AR_; k = lambda **kw: AR.run_key(**dict(dict(name=NAME, bddl=BDDL, state=4, init=loop.inits[4], set_items=["a=1"], set_task_items=["t:b=2"], chain=None), **kw))
    base = k()
    assert base == k() and len({base, k(state=5), k(init=loop.inits[5]), k(set_items=["a=2"]), k(set_items=["a=1", "c=1"]), k(set_task_items=[]),
                                k(chain="tray_first"), k(name="RU-T-0002")}) == 8
    p_b = loop.add(3, _verdict("B", "retry_margin_tight")); p_d = loop.add(2, _verdict("D", "retry_speed_0.7"))   # both end on state 3
    assert loop.run() == 0 and [(c["packet"], c["state"]) for c in loop.calls] == [(p_d, 3), (p_b, 3)]   # in the order of the packet ids
    assert loop.calls[0]["extra"]["remedy"]["run_key"] != loop.calls[1]["extra"]["remedy"]["run_key"]


def test_identical_actions_in_two_remedy_directories_give_one_demonstration(loop):
    """Two remedy runs with different options and the same actions (an option without an effect on this task): make_demos'
    duplicate rule across the remedy directories. The second episode is no demonstration: file removed, record superseded."""
    p0 = loop.add(2, _verdict("D", "retry_speed_0.7")); p1 = loop.add(3, _verdict("B", "retry_margin_tight"))   # both run state 3, other options
    p2 = loop.add(8, _verdict("B", "retry_margin_tight"))
    loop.actions.update({p0: "aaaaaaaaaaaaaaaa", p1: "aaaaaaaaaaaaaaaa", p2: "bbbbbbbbbbbbbbbb"})
    assert loop.run() == 0 and [c["packet"] for c in loop.calls] == [p0, p1, p2]
    rows = {r["packet"]: r for r in loop.log()}
    assert rows[p0]["accepted"] == 1 and Path(rows[p0]["npz"]).is_file() and rows[p2]["accepted"] == 1 and "duplicate_of" not in rows[p2]
    r1 = rows[p1]; d1 = loop.out / "margin_tight" / p1
    assert r1["accepted"] == 0 and r1["reason"] == f"duplicate_of:{p0}" and r1["npz"] is None
    assert r1["duplicate_of"] == dict(packet=p0, out=str(loop.out / "other_init_speed_0.7" / p0), remedy_episode=f"{NAME}-0003", actions_sha16="aaaaaaaaaaaaaaaa")
    assert not list((d1 / "npz").glob("*.npz"))                                      # the duplicate's file is gone
    recs = [json.loads(l) for l in open(d1 / "records" / f"{NAME}.jsonl")]
    assert [r["accepted"] for r in recs] == [True, False] and recs[1]["episode_id"] == recs[0]["episode_id"] and recs[1]["npz"] is None
    assert recs[1]["reason"] == f"duplicate_of:{p0}" and recs[1]["duplicate_of"] == r1["duplicate_of"] and recs[1]["remedy"] == recs[0]["remedy"]
    accepted = [(d.name, r["episode_id"]) for d, r in loop.AR_.remedy_attempts(loop.out, NAME) if r.get("accepted")]
    assert sorted(accepted) == [(p0, f"{NAME}-0003"), (p2, f"{NAME}-0008")]         # the record that counts: one per action sequence
    assert loop.run() == 0 and len(loop.calls) == 3 and len(loop.log()) == 3         # decided, not made again
    loop.verdict(p1, dict(_verdict("B", "retry_margin_tight"), notes="same plan, new words"))   # the recorded attempt is taken over as it counts
    assert loop.run() == 0 and len(loop.calls) == 3 and loop.log()[-1]["accepted"] == 0 and loop.log()[-1]["reason"] == f"duplicate_of:{p0}"


def test_duplicate_rule_reads_remedy_directories_only(loop):
    """Not counted as an earlier episode: a directory kept aside after an exception, another task, a rejected attempt."""
    p0 = loop.add(3, _verdict("B", "retry_margin_tight")); loop.actions[p0] = "aaaaaaaaaaaaaaaa"
    for d, name, acc in ((loop.out / "margin_tight" / "runs__x.failed1", NAME, True), (loop.out / "margin_tight" / "runs__other", "RU-T-0002", True),
                         (loop.out / "margin_tight" / "runs__rejected", NAME, False)):
        (d / "records").mkdir(parents=True)
        (d / "records" / f"{name}.jsonl").write_text(json.dumps(dict(kind="attempt", name=name, episode_id=f"{name}-0003", accepted=acc,
                                                                     actions_sha16="aaaaaaaaaaaaaaaa", remedy=dict(from_packet=d.name))) + "\n")
    assert loop.run() == 0
    (row,) = loop.log()
    assert row["accepted"] == 1 and "duplicate_of" not in row and Path(row["npz"]).is_file()


def test_remedy_directory_with_a_raised_and_a_made_attempt_is_not_set_aside(loop):
    """Only a directory whose attempts ALL raised is kept aside and started again."""
    p = loop.add(0, _verdict("B", "retry_margin_tight"))
    rdir = loop.out / "margin_tight" / p / "records"; rdir.mkdir(parents=True)
    with open(rdir / f"{NAME}.jsonl", "w") as f:
        f.write(json.dumps(dict(kind="attempt", episode_id=f"{NAME}-0000", accepted=False, reason="error:RuntimeError:boom")) + "\n")
        f.write(json.dumps(dict(kind="attempt", episode_id=f"{NAME}-0000", accepted=False, reason="collision")) + "\n")
    assert loop.run() == 0 and loop.calls == []
    (row,) = loop.log()
    assert row["attempt_from_earlier_call"] is True and row["reason"] == "collision" and not (loop.out / "margin_tight" / f"{p}.failed1").exists()


# ------------------------------------------------------------------------------------------- a second round after an alternative chain
def test_class_c_again_after_the_alternative_chain_goes_to_the_ledger(loop, monkeypatch):
    """The tray_first attempt failed and its packet is judged C again: the chain is not run a second time (its sentence is
    already the rewritten one); the task goes to the needs-skill ledger, without an error."""
    from libero_generator.runtime import failure_packet as FP, remedies as RM
    monkeypatch.setattr(RM, "alt_chain", lambda spec: ("tray_first", dict(steps=[])))
    old = "stack the left bowl on the right bowl and place them in the tray"
    p = loop.add(2, _verdict("C", "ledger_needs_skill"), instruction=old); loop.behaviour[p] = "reject"
    assert loop.run() == 0
    (row,) = loop.log()
    assert row["plan"] == "alt_chain" and row["accepted"] == 0
    run2 = Path(row["out"]) / "runs" / row["remedy_episode"]; run2.mkdir(parents=True)
    p2 = FP.packet_id(run2)[0]
    assert p2 == f"{p}__r1-alt_chain"
    (loop.packets / p2).mkdir(); (loop.packets / p2 / "packet.json").write_text(json.dumps(dict(episode_id=row["remedy_episode"], run_dir=str(run2))))
    index = json.loads((loop.judge / "judge_index.json").read_text()) + [dict(packet=p2, packet_dir=str(loop.packets / p2))]
    (loop.judge / "judge_index.json").write_text(json.dumps(index)); (loop.judge / p2).mkdir()
    loop.verdict(p2, _verdict("C", "ledger_needs_skill"))
    assert loop.run() == 0 and len(loop.calls) == 1                                  # no second run of the chain, no error row
    r2 = loop.log()[-1]
    assert r2["packet"] == p2 and r2["plan"] == "ledger_needs_skill" and r2["ledger_written"] is True and "error" not in r2
    loop.verdict(p2, _verdict("B", "retry_margin_tight"))                            # the verdict corrected to B: the original chain and sentence
    assert loop.run() == 0
    c = loop.calls[-1]
    assert c["packet"] == p2 and c["spec"] is None and c["instruction"] is None and set(c["extra"]) == {"remedy"} and c["extra"]["remedy"]["chain"] is None



def test_a_remedy_runs_in_the_environment_of_the_failed_attempt():
    """The camera size, seed and control rate of the failed attempt are set for the remedy run; another step budget raises."""
    import apply_remedies as AR
    from types import SimpleNamespace
    calls = []
    MD = SimpleNamespace(RECORDED_MAX_STEPS=300, step_budget=lambda: 300, environment_settings=lambda *a: calls.append(a))
    AR.attempt_environment(dict(episode_id="e", max_steps=300, camera=128, env_seed=7, control_freq=20), MD)
    AR.attempt_environment(dict(episode_id="e"), MD)                                # an older record: nothing is changed
    assert calls == [(128, 7, 20), (None, None, None)]
    with pytest.raises(RuntimeError, match="made with LG_MAX_STEPS=520, this call runs with 300: call apply_remedies.py with LG_MAX_STEPS=520"):
        AR.attempt_environment(dict(episode_id="e", max_steps=520, camera=128), MD)
    assert len(calls) == 2
