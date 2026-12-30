"""scripts/make_demos.py without the simulator: the generation, the export replay and the model freeze are stubs; the task
bookkeeping (records, resume, budgets, input checks, acceptance rules, timeout, file writes, exit status) is the real code.

The stubs can be made to misbehave, so that every acceptance rule has a test that fails when the rule is removed:
`md.mode[state]` decides the generated run, `md.replay[state]` overrides fields of the export replay's result, `md.topple`
is what the upright check of the export replay returns."""
import faulthandler
import json
import shutil
import signal
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
EXAMPLE = REPO / "examples" / "moka_pot_between"
BDDL = EXAMPLE / "moka_pot_between.bddl"


def _init(path, n=40, fixtures=("stove_1",), seed=0, **over):
    rng = np.random.default_rng(seed)
    d = dict(init_state=rng.normal(size=n), fixture_names=np.array(list(fixtures), dtype=str),
             fixture_pos=rng.normal(size=(len(fixtures), 3)), fixture_quat=rng.normal(size=(len(fixtures), 4)))
    d.update(over)
    np.savez(path, **{k: v for k, v in d.items() if v is not None})
    return str(path)


@pytest.fixture
def md(monkeypatch, tmp_path):
    """make_demos with stubs. `md.mode` maps a state index to 'accept' / 'fail' / 'infeasible' / a callable(scene, seed);
    `md.good(scene, seed, acts=None, **over)` writes a valid generated run (for a callable mode); `md.replay` maps a state
    index to fields that replace those of the export replay's result; `md.topple` is the upright check's result;
    `md.freeze_calls` lists the (init_len, fixtures) the model check was called with; `md.configured` counts the option
    checks (flow.configure is a stub: `md.real_configure` is the real one); `md.oracle_checks` lists the oracle checks, each
    with the number of model checks made before it (check_oracle is a stub that passes: `md.real_check_oracle` is the real
    one); the episode step budget is the default whatever the caller's environment says."""
    import make_demos as MD
    from libero_generator.replay import replayer
    from libero_generator.runtime import flow, release
    from libero_generator.export import npz as NPZ
    MD.mode = {}; MD.calls = []; MD.replay = {}; MD.topple = dict(objects={}, ok=True); MD.freeze_calls = []; MD.configured = []
    MD.real_configure = flow.configure; MD.runs = None; MD.oracle_checks = []
    if not hasattr(MD, "real_check_oracle"):
        MD.real_check_oracle = MD.check_oracle
    monkeypatch.setattr(MD, "check_oracle", lambda: MD.oracle_checks.append(len(MD.freeze_calls)))
    monkeypatch.setattr(MD, "step_budget", lambda: 300); MD._INT.update(sig=None, live=False)

    def good(scene, seed, acts=None, **over):
        si = int(scene.episode_id.rsplit("-", 1)[1])
        d = Path(MD.runs) / (scene.episode_id + (f"_s{seed}" if seed is not None else "")); d.mkdir(parents=True, exist_ok=True)
        acts = np.full((6, 7), 0.01 * (si + 1) + 0.001 * (seed or 0), np.float32) if acts is None else np.asarray(acts, np.float32)
        np.savez(d / "log.npz", actions=acts)
        return dict(dict(success=True, accepted=True, oracle_collided=False, steps=dict(done=len(acts)), _si=si), **over)
    MD.good = good

    def generate_scene(scene, suite, task, tid, runs, a_gen, seed, spec):
        si = int(scene.episode_id.rsplit("-", 1)[1]); MD.calls.append((scene.episode_id, seed)); MD.runs = runs
        m = MD.mode.get(si, "accept")
        if callable(m):
            return m(scene, seed)
        if m == "infeasible":
            return dict(success=False, accepted=False, infeasible=dict(reason="no grasp"))
        if m == "fail":
            return dict(success=False, accepted=False)
        return good(scene, seed)

    class Replayer:
        def __init__(self, cache=1):
            pass

        def close(self):
            pass

    def export_replay(ex, bddl, init, fx, log_, r):
        acts = np.asarray(log_["actions"], np.float32)
        res = dict(done_step=len(acts), oracle_collided=False, max_disp_mm=0.0, worst_obj=None, actions=acts)
        over = MD.replay.get(r.get("_si"), {})
        res.update({k: (v(acts) if callable(v) else v) for k, v in over.items()})
        return res, True, None, None

    def freeze_one(bddl, init_len=None, fixtures=None, init_file=None):
        MD.freeze_calls.append((init_len, fixtures)); return "present"

    def write_npz(res, path, meta):
        np.savez(path, action=res["actions"], meta=np.array(json.dumps(meta)))
    monkeypatch.setattr(flow, "generate_scene", generate_scene); monkeypatch.setattr(replayer, "Replayer", Replayer)
    monkeypatch.setattr(release, "export_replay", export_replay); monkeypatch.setattr(NPZ, "write_npz", write_npz)
    monkeypatch.setattr(MD, "freeze_one", freeze_one); monkeypatch.setattr(MD, "git_head", lambda: "test")
    monkeypatch.setattr(MD, "topple_check", lambda view, targets, acts=None: MD.topple)
    monkeypatch.setattr(flow, "configure", lambda *a, **k: MD.configured.append(a) or (None, None))
    old = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(60)                                     # a busy loop fails the test instead of hanging the suite
    faulthandler.dump_traceback_later(60, exit=True)     # (also one that runs attempts, which take the alarm for themselves)
    yield MD
    faulthandler.cancel_dump_traceback_later()
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


A_GEN = Namespace(set=["v_max=0.012"], set_task=["L-T-0001:a_max=0.001", "L-O-01:y=2"], strict=False)


def _records(out, name):
    return [json.loads(l) for l in open(Path(out) / "records" / f"{name}.jsonl") if l.strip()]


def _inits(tmp_path, k=3, **kw):
    d = tmp_path / "inits"; d.mkdir(exist_ok=True)
    return [_init(d / f"{i:04d}.npz", seed=i, **kw) for i in range(k)]


def test_default_name_is_per_task():
    import make_demos as MD
    a, b = MD.default_name("x/moka_pot_between.bddl"), MD.default_name("/other/dir/bowl_to_table_back.bddl")
    assert a != b and a == MD.default_name("moka_pot_between.bddl")
    for n in (a, b):
        assert n.startswith("RU-T-") and n.count("-") == 2 and len(n) == 9 and n[5:].isdigit()


def test_normal_run_records_and_files(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    assert (end["accepted"], end["attempts"], end["end"], end["made"], end["accepted_made"]) == (2, 2, "at_target", 2, 2)
    recs = _records(out, "RU-T-0001")
    assert [r["kind"] for r in recs] == ["header", "attempt", "attempt", "task_end"]
    h = recs[0]
    assert h["bddl_sha256"] == md.sha256(BDDL) and set(h["inits"]) == {"0", "1", "2"} and h["inits"]["1"]["sha256"] == md.sha256(inits[1])
    a0 = recs[1]
    assert a0["episode_id"] == "RU-T-0001-0000" and a0["accepted"] and a0["reason"] is None and a0["state"] == 0 and a0["seed"] is None
    assert {"name", "bddl_stem", "instruction", "init_file", "bddl", "bddl_sha256", "npz", "gen_set", "gen_set_task", "generation", "steps",
            "run_dir", "actions_sha16", "action_absmax", "done_step", "oracle_collided", "max_disp_mm", "n_actions", "worst_obj",
            "actions_export_sha256", "topple", "elapsed_s"} <= set(a0)
    assert a0["gen_set_task"] == ["L-T-0001:a_max=0.001"]                           # only this task's items
    assert "made" not in recs[-1] and "accepted_made" not in recs[-1]              # the task_end record keeps its fields
    assert sorted(p.name for p in (out / "npz").iterdir()) == ["RU-T-0001-0000.npz", "RU-T-0001-0001.npz"]
    assert not list((out / ".npz_tmp").iterdir())                                   # nothing left of the temporary files
    assert json.loads(str(np.load(out / "npz" / "RU-T-0001-0000.npz")["meta"]))["generator_commit"] == "test"


def test_resume_complete_task_makes_no_attempt(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN); n_calls = len(md.calls)
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    assert (end["accepted"], end["attempts"], end["end"], end["made"]) == (2, 2, "at_target", 0) and len(md.calls) == n_calls
    assert [r["kind"] for r in _records(out, "RU-T-0001")].count("header") == 1


def test_resume_continues_and_skips_made_attempts(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.mode = {0: "fail", 1: "fail", 2: "fail"}
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN, max_attempts=2)
    assert (end["end"], end["made"]) == ("attempt_cap", 2)
    md.mode = {}
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    assert md.calls[2:] == [("RU-T-0001-0002", None), ("RU-T-0001-0000", 1)]        # the two made attempts are not repeated
    assert (end["accepted"], end["attempts"], end["made"], end["accepted_made"]) == (2, 4, 2, 2)


def test_resume_refuses_another_bddl(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    other = tmp_path / "other_task.bddl"; other.write_text(BDDL.read_text().replace("moka pot", "pot"))
    before = (out / "records" / "RU-T-0001.jsonl").read_text(); n_calls = len(md.calls)
    with pytest.raises(md.TaskInputError, match="is not the one the earlier attempts were made with"):
        md.run_task(other, inits, out, "RU-T-0001", 2, A_GEN)
    assert (out / "records" / "RU-T-0001.jsonl").read_text() == before and len(md.calls) == n_calls


def test_resume_refuses_changed_or_missing_initial_states(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.mode = {0: "fail", 1: "fail", 2: "fail"}
    md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN, max_attempts=1)
    with pytest.raises(md.TaskInputError, match="this one lacks \\[2\\]"):
        md.run_task(BDDL, inits[:2], out, "RU-T-0001", 2, A_GEN)
    with pytest.raises(md.TaskInputError, match="initial state 1 is"):
        md.run_task(BDDL, [inits[0], inits[2], inits[1]], out, "RU-T-0001", 2, A_GEN)      # another order: index 1 is another file
    extra = _init(tmp_path / "inits" / "0003.npz", seed=9)
    md.mode = {}
    end = md.run_task(BDDL, inits + [extra], out, "RU-T-0001", 2, A_GEN)            # more files at the end are accepted
    assert end["accepted"] == 2
    heads = [r for r in _records(out, "RU-T-0001") if r["kind"] == "header"]
    assert len(heads) == 2 and set(heads[1]["inits"]) == {"3"}


def test_records_without_header_are_compared_by_their_attempts(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path); log = out / "records" / "RU-T-0001.jsonl"; log.parent.mkdir(parents=True)
    att = dict(kind="attempt", name="RU-T-0001", episode_id="RU-T-0001-0000", state=0, seed=None, accepted=False, reason="generation_failed",
               init_file="/elsewhere/0000.npz", bddl_sha256="0" * 64, elapsed_s=1.0)
    log.write_text(json.dumps(att) + "\n")
    with pytest.raises(md.TaskInputError, match="another task"):
        md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    log.write_text(json.dumps(dict(att, bddl_sha256=md.sha256(BDDL), init_file="/elsewhere/0007.npz")) + "\n")
    with pytest.raises(md.TaskInputError, match="initial state 0 is"):
        md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    log.write_text(json.dumps(dict(att, bddl_sha256=md.sha256(BDDL))) + "\n" + '{"kind": "attempt", "episode_id": "RU-T-00')   # killed mid-write
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    assert end["accepted"] == 2 and ("RU-T-0001-0000", None) not in md.calls        # the recorded attempt is not repeated


def test_all_states_infeasible_ends_the_task(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.mode = {0: "infeasible", 1: "infeasible", 2: "infeasible"}
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 5, A_GEN)
    assert (end["end"], end["attempts"], end["infeasible_states"]) == ("infeasible_deterministic", 3, [0, 1, 2])


def test_stale_infeasible_states_do_not_spin(md, tmp_path):
    """Records that name infeasible states outside the current list (five earlier, three now): the task ends at once."""
    out = tmp_path / "out"; inits = _inits(tmp_path); log = out / "records" / "RU-T-0001.jsonl"; log.parent.mkdir(parents=True)
    with open(log, "w") as f:
        for si in range(5):
            f.write(json.dumps(dict(kind="attempt", name="RU-T-0001", episode_id=f"RU-T-0001-{si:04d}", state=si, seed=None, accepted=False,
                                    reason="infeasible", init_file=f"/x/{si:04d}.npz", bddl_sha256=md.sha256(BDDL), elapsed_s=1.0)) + "\n")
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 5, A_GEN)
    assert end["end"] == "infeasible_deterministic" and end["made"] == 0 and md.calls == []


def test_no_initial_state_and_duplicate_index(md, tmp_path):
    inits = _inits(tmp_path)
    with pytest.raises(md.TaskInputError, match="no initial-state file"):
        md.run_task(BDDL, [], tmp_path / "o", "RU-T-0001", 1, A_GEN)
    with pytest.raises(md.TaskInputError, match="same state index"):
        md.run_task(BDDL, inits[:2], tmp_path / "o", "RU-T-0001", 1, A_GEN, state_ids=[3, 3])
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("over, msg", [
    (dict(init_state=None), "missing \\['init_state'\\]"),
    (dict(fixture_quat=None), "missing \\['fixture_quat'\\]"),
    (dict(init_state=np.zeros(0)), "non-empty one-dimensional float array"),
    (dict(init_state=np.zeros((4, 4))), "non-empty one-dimensional float array"),
    (dict(init_state=np.arange(40)), "non-empty one-dimensional float array"),
    (dict(init_state=np.r_[np.zeros(39), np.nan]), "finite numbers"),
    (dict(fixture_pos=np.zeros((2, 3))), "must be \\(k,\\), \\(k, 3\\) and \\(k, 4\\)"),
    (dict(fixture_quat=np.zeros((1, 3))), "must be \\(k,\\), \\(k, 3\\) and \\(k, 4\\)"),
    (dict(fixture_pos=np.array([[0.0, np.nan, 0.0]])), "fixture_pos and fixture_quat must be float arrays of finite numbers"),
    (dict(fixture_quat=np.array([[1.0, 0.0, np.inf, 0.0]])), "fixture_pos and fixture_quat must be float arrays of finite numbers"),
    (dict(fixture_pos=np.zeros((1, 3), int)), "fixture_pos and fixture_quat must be float arrays of finite numbers"),
])
def test_invalid_initial_state_file(md, tmp_path, over, msg):
    good = _inits(tmp_path, k=2); bad = _init(tmp_path / "bad.npz", **over)
    with pytest.raises(md.TaskInputError, match=msg):
        md.run_task(BDDL, good + [bad], tmp_path / "out", "RU-T-0001", 1, A_GEN)
    assert md.calls == [] and not (tmp_path / "out").exists()                        # checked before anything runs or is written


def test_initial_states_of_two_scenes_are_refused(md, tmp_path):
    good = _inits(tmp_path, k=2)
    with pytest.raises(md.TaskInputError, match="init_state has 41 values"):
        md.run_task(BDDL, good + [_init(tmp_path / "long.npz", n=41)], tmp_path / "out", "RU-T-0001", 1, A_GEN)
    with pytest.raises(md.TaskInputError, match="fixtures .* differ"):
        md.run_task(BDDL, good + [_init(tmp_path / "fx.npz", fixtures=("microwave_1",))], tmp_path / "out", "RU-T-0001", 1, A_GEN)
    junk = tmp_path / "junk.npz"; junk.write_text("not an archive")
    with pytest.raises(md.TaskInputError, match="not a readable npz file"):
        md.run_task(BDDL, [str(junk)], tmp_path / "out", "RU-T-0001", 1, A_GEN)


def test_shipped_initial_states_pass_the_check():
    import make_demos as MD
    for ex in sorted((REPO / "examples").iterdir()):
        files = sorted((ex / "inits").glob("*.npz")) if ex.is_dir() else []
        if files:
            MD.load_inits(list(enumerate(map(str, files))))


def test_timeout_is_not_swallowed_by_broad_handlers(md, tmp_path):
    assert issubclass(md.Timeout, BaseException) and not issubclass(md.Timeout, Exception)

    def swallowing(scene, seed):
        try:
            md._alarm()                                  # the wall cap arrives inside code that catches Exception
        except Exception:  # noqa: BLE001
            return dict(success=True, accepted=True)
    md.mode = {0: swallowing}
    out = tmp_path / "out"
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)
    recs = [r for r in _records(out, "RU-T-0001") if r["kind"] == "attempt"]
    assert recs[0]["reason"] == "timeout" and not recs[0]["accepted"]
    assert end["accepted"] == 2 and [r["accepted"] for r in recs] == [False, True, True]     # the task goes on after it
    assert signal.alarm(60) == 0                                                    # no alarm is left armed after the task


def test_alarm_is_cleared_after_an_error_and_npz_is_never_partial(md, tmp_path, monkeypatch):
    from libero_generator.export import npz as NPZ

    def broken(res, path, meta):
        Path(path).write_bytes(b"partial"); raise OSError("disk full")
    monkeypatch.setattr(NPZ, "write_npz", broken)
    out = tmp_path / "out"
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 1, A_GEN, max_attempts=1)
    rec = [r for r in _records(out, "RU-T-0001") if r["kind"] == "attempt"][0]
    assert end["accepted"] == 0 and rec["reason"].startswith("error:OSError") and rec["npz"] is None and not rec["accepted"]
    assert not list((out / "npz").iterdir()) and not list((out / ".npz_tmp").iterdir())
    assert signal.alarm(60) == 0                                                    # no alarm is left armed after the task


def test_git_head_never_raises(monkeypatch):
    import subprocess

    import make_demos as MD

    def no_git(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", no_git); monkeypatch.delenv("LG_COMMIT", raising=False)
    assert MD.git_head() == ""
    monkeypatch.setenv("LG_COMMIT", "abc1234")
    assert MD.git_head() == "abc1234"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 128, stdout="", stderr="fatal: not a git repository"))
    monkeypatch.delenv("LG_COMMIT")
    assert MD.git_head() == ""


def test_example_rejects_explicit_arguments(md, tmp_path, capsys):
    for extra in (["--n", "2"], ["--name", "RU-T-0002"], ["--bddl", str(BDDL)], ["--inits", "a.npz"], ["--options", "o.json"]):
        with pytest.raises(SystemExit) as e:
            md.main(["--example", str(EXAMPLE), "--out", str(tmp_path / "out")] + extra)
        assert e.value.code == 2 and f"do not give {extra[0]}" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        md.main(["--example", str(tmp_path), "--out", str(tmp_path / "out")])
    assert e.value.code == 2 and "not an example directory" in capsys.readouterr().err
    assert md.calls == [] and not (tmp_path / "out").exists()


def test_main_messages_and_exit_status(md, tmp_path, capsys):
    """A user task through main(): default name from the BDDL, 'nothing left to do' on the second call, a refusal (exit 2) for
    another BDDL of the same file name in the same output directory."""
    inits = _inits(tmp_path); out = tmp_path / "out"
    argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out), "--n", "2", "--config"]
    assert md.main(argv) == 0
    name = md.default_name(BDDL)
    assert (out / "records" / f"{name}.jsonl").exists() and '"accepted": 2' in capsys.readouterr().out
    n_calls = len(md.calls)
    assert md.main(argv) == 0
    assert "nothing left to do: 2 / 2 demonstrations were accepted by earlier calls" in capsys.readouterr().out and len(md.calls) == n_calls
    twin = tmp_path / "twin" / BDDL.name; twin.parent.mkdir(); twin.write_text(BDDL.read_text() + "\n; edited\n")
    assert md.main(["--bddl", str(twin), "--inits", *inits, "--out", str(out), "--n", "2", "--config"]) == 2
    assert "refused:" in capsys.readouterr().err and len(md.calls) == n_calls
    md.mode = {0: "fail", 1: "fail", 2: "fail"}
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out2"), "--n", "1", "--config"]) == 1    # nothing accepted


# ---------------------------------------------------------------- acceptance rules: one failing input per rule
def _attempts(out, name="RU-T-0001"):
    return [r for r in _records(out, name) if r["kind"] == "attempt"]


def _npz(out):
    return sorted(p.name for p in (Path(out) / "npz").iterdir()) if (Path(out) / "npz").exists() else []


@pytest.mark.parametrize("over, reason", [
    (dict(done_step=lambda a: len(a) - 1), "replay_mismatch"),          # the goal one step early
    (dict(done_step=lambda a: len(a) + 1), "replay_mismatch"),
    (dict(done_step=None), "replay_mismatch"),                          # the goal never
    (dict(oracle_collided=True), "collision"),                             # the oracle's own flag
    (dict(max_disp_mm=1.01, worst_obj="plate_1"), "collision"),         # a non-target object moved more than 1 mm
])
def test_export_replay_rejections(md, tmp_path, over, reason):
    out = tmp_path / "out"; md.replay = {0: over}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)
    a0 = _attempts(out)[0]
    assert a0["state"] == 0 and a0["reason"] == reason and not a0["accepted"] and a0["npz"] is None
    assert _npz(out) == ["RU-T-0001-0001.npz", "RU-T-0001-0002.npz"]                # nothing is written for the rejected one
    assert (end["accepted"], end["attempts"]) == (2, 3)


def test_displacement_of_exactly_one_millimetre_is_accepted(md, tmp_path):
    out = tmp_path / "out"; md.replay = {0: dict(max_disp_mm=1.0)}
    md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 1, A_GEN)
    assert _attempts(out)[0]["accepted"] and _npz(out) == ["RU-T-0001-0000.npz"]


def test_action_out_of_range_is_rejected(md, tmp_path):
    out = tmp_path / "out"
    edge = np.full((6, 7), 0.5, np.float32); edge[2, 3] = -1.0                      # the bound itself is inside
    over = edge.copy(); over[4, 1] = 1.0001
    md.mode = {0: lambda sc, seed: md.good(sc, seed, over), 1: lambda sc, seed: md.good(sc, seed, edge)}
    md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 1, A_GEN)
    a0, a1 = _attempts(out)
    assert a0["reason"] == "action_range" and not a0["accepted"] and a0["action_absmax"] > 1.0
    assert a1["accepted"] and _npz(out) == ["RU-T-0001-0001.npz"]


def test_duplicate_actions_are_rejected_also_after_a_resume(md, tmp_path):
    out = tmp_path / "out"; same = np.full((6, 7), 0.25, np.float32)
    md.mode = {i: (lambda sc, seed: md.good(sc, seed, same)) for i in range(3)}
    md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN, max_attempts=2)
    a0, a1 = _attempts(out)
    assert a0["accepted"] and a1["reason"] == "duplicate_of:RU-T-0001-0000" and not a1["accepted"]
    md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN, max_attempts=1)  # the accepted hashes come from the records
    assert _attempts(out)[2]["reason"] == "duplicate_of:RU-T-0001-0000" and _npz(out) == ["RU-T-0001-0000.npz"]


def test_held_target_that_ends_tilted_is_rejected(md, tmp_path):
    out = tmp_path / "out"
    md.topple = dict(objects={"moka_pot_2": dict(exempt="held in the gripper at the end", end_deg=80.0, rest_end_deg=60.0, start_deg=0.0)}, ok=True)
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 1, A_GEN, max_attempts=1)
    a0 = _attempts(out)[0]
    assert a0["reason"] == "toppled_held" and a0["held_tilted"] == ["moka_pot_2"] and not a0["accepted"] and _npz(out) == [] and end["accepted"] == 0


def test_held_tilted_rule():
    import make_demos as MD
    lim = dict(topple_deg=45.0, upright_deg=10.0)
    tp = lambda **d: dict(objects={"mug_1": d}, limits=lim)  # noqa: E731
    assert MD.held_tilted(tp(exempt="held", rest_end_deg=45.0)) == ["mug_1"]        # at the limit: tilted
    assert MD.held_tilted(tp(exempt="held", rest_end_deg=44.9)) == []
    assert MD.held_tilted(tp(rest_end_deg=80.0)) == []                              # a released target is the generator's rule
    assert MD.held_tilted(tp(exempt="held", rest_end_deg=12.0, start_deg=30.0)) == ["mug_1"]    # body-z cannot judge: 10 deg of rest
    assert MD.held_tilted(tp(exempt="held", rest_end_deg=9.0, start_deg=30.0)) == []
    assert MD.held_tilted(dict(objects={"plate_1": dict(exempt="held", rest_end_deg=80.0)}, limits=lim)) == []   # carried on its edge
    acts = np.zeros((5, 7)); acts[2:, 6] = 1.0
    assert MD.held_at_end(acts) and not MD.held_at_end(np.zeros((5, 7)))
    acts[4, 6] = -1.0
    assert not MD.held_at_end(acts)                                                 # opened again: released


@pytest.mark.parametrize("result, reason", [
    (dict(success=True, accepted=False), "generation_failed"),                      # the run's own verdict is no
    (dict(success=False, accepted=True), "generation_failed"),                      # the goal is not reached
    (dict(success=True, accepted=True, oracle_collided=True), "collision"),
    (dict(success=False, accepted=False, oracle_collided=True), "collision"),
    (dict(success=False, accepted=False, upright=dict(ok=False, toppled=["moka_pot_2"])), "toppled"),
])
def test_invalid_generation_is_never_exported(md, tmp_path, result, reason):
    out = tmp_path / "out"
    md.mode = {0: lambda sc, seed: md.good(sc, seed, **result)}
    md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 1, A_GEN, max_attempts=1)
    a0 = _attempts(out)[0]
    assert a0["reason"] == reason and not a0["accepted"] and "actions_sha16" not in a0 and _npz(out) == []


# ---------------------------------------------------------------- budgets and end reasons
def test_budget_of_four_n_attempts(md, tmp_path):
    out = tmp_path / "out"
    md.mode = {0: lambda sc, seed: md.good(sc, seed) if seed is None else dict(success=False, accepted=False), 1: "fail", 2: "fail"}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)
    assert (end["end"], end["accepted"], end["attempts"], len(md.calls)) == ("cap_4N", 1, 8, 8)


def test_budget_of_two_n_attempts_without_an_acceptance(md, tmp_path):
    out = tmp_path / "out"; md.mode = {0: "fail", 1: "fail", 2: "fail"}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)
    assert (end["end"], end["accepted"], end["attempts"]) == ("excluded_budget", 0, 4)
    assert md.calls == [("RU-T-0001-0000", None), ("RU-T-0001-0001", None), ("RU-T-0001-0002", None), ("RU-T-0001-0000", 1)]
    n = len(md.calls)
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)           # a spent budget stays spent
    assert (end["end"], end["made"]) == ("excluded_budget", 0) and len(md.calls) == n


def test_infeasible_state_is_not_tried_with_other_seeds(md, tmp_path):
    out = tmp_path / "out"; md.mode = {0: "infeasible", 1: "fail", 2: "fail"}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 3, A_GEN)
    assert [c for c in md.calls if c[0].endswith("0000")] == [("RU-T-0001-0000", None)]
    assert md.calls[3:] == [("RU-T-0001-0001", 1), ("RU-T-0001-0002", 1), ("RU-T-0001-0001", 2)]
    assert (end["end"], end["attempts"], end["infeasible_states"]) == ("excluded_budget", 6, [0])
    assert _attempts(out)[0]["reason"] == "infeasible"


def test_needs_skill_end_and_request(md, tmp_path):
    out = tmp_path / "out"
    inf = lambda sc, seed: dict(success=False, accepted=False, infeasible=dict(reason="no grasp", needs_skill="drawer_grasp"))  # noqa: E731
    md.mode = {0: inf, 1: inf, 2: inf}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 5, A_GEN)
    assert (end["end"], end["needs_skill"], end["attempts"]) == ("needs_skill", ["drawer_grasp"], 3)
    assert _attempts(out)[0]["needs_skill"] == "drawer_grasp"
    req = [json.loads(l) for l in open(out / "skill_requests.jsonl")]
    assert len(req) == 1 and req[0]["skills"] == ["drawer_grasp"] and req[0]["states"] == [0, 1, 2]


class _Clock:
    """time.time() that advances 10 s per call: every attempt lasts 10 s (one call at its start, one at its end)."""

    def __init__(self):
        self.t = 0.0

    def time(self):
        self.t += 10.0
        return self.t


def test_zero_acceptance_wall(md, tmp_path, monkeypatch):
    monkeypatch.setattr(md, "time", _Clock())
    md.mode = {0: "fail", 1: "fail", 2: "fail"}
    end = md.run_task(BDDL, _inits(tmp_path), tmp_path / "a", "RU-T-0001", 5, A_GEN, zero_acc_wall=15.0)
    assert (end["end"], end["attempts"], end["attempt_wall_s"]) == ("excluded_time", 2, 20.0)
    md.mode = {0: lambda sc, seed: md.good(sc, seed) if seed is None else dict(success=False, accepted=False), 1: "fail", 2: "fail"}
    end = md.run_task(BDDL, _inits(tmp_path), tmp_path / "b", "RU-T-0001", 2, A_GEN, zero_acc_wall=15.0)   # one acceptance: no such end
    assert (end["end"], end["accepted"], end["attempts"]) == ("cap_4N", 1, 8)


def test_wall_cap_is_per_call(md, tmp_path, monkeypatch):
    monkeypatch.setattr(md, "time", _Clock())
    out = tmp_path / "out"; inits = _inits(tmp_path, k=8)
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 8, A_GEN, wall_cap=25.0)
    assert (end["end"], end["accepted"], end["made"], end["call_attempt_wall_s"]) == ("wall_cap", 3, 3, 30.0)
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 8, A_GEN, wall_cap=25.0)       # the earlier call's time is not counted again
    assert (end["end"], end["accepted"], end["made"], end["call_attempt_wall_s"], end["attempt_wall_s"]) == ("wall_cap", 6, 3, 30.0, 60.0)
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 8, A_GEN, wall_cap=0)          # 0: no cap
    assert (end["end"], end["accepted"], end["made"]) == ("at_target", 8, 2)


def test_wall_cap_exit_status_and_message(md, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(md, "time", _Clock())
    inits = _inits(tmp_path, k=4); out = tmp_path / "out"
    argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out), "--n", "4", "--config", "--wall-cap", str(25.0 / 3600.0)]
    assert md.main(argv) == 3
    text = capsys.readouterr().out
    assert "stopped by the wall cap of this call" in text and "3 / 4 demonstrations accepted" in text and '"end": "wall_cap"' in text
    assert md.main(argv) == 0 and '"accepted": 4' in capsys.readouterr().out        # the next call continues and completes
    with pytest.raises(SystemExit) as e:
        md.main(argv[:-1] + ["-1"])
    assert e.value.code == 2


def test_default_wall_cap_is_three_hours(md, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(md, "run_task", lambda *a, **k: seen.update(k) or dict(made=1, accepted=1, attempts=1, end="at_target"))
    md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(tmp_path / "o"), "--config"])
    assert seen["wall_cap"] == 3 * 3600.0 == md.TASK_WALL_S


# ---------------------------------------------------------------- exceptions inside attempts
def test_attempts_that_raised_are_made_again_by_the_next_call(md, tmp_path, capsys):
    inits = _inits(tmp_path); out = tmp_path / "out"

    def boom(scene, seed):
        raise ValueError("not enough values to unpack")
    md.mode = {0: boom, 1: boom, 2: boom}
    argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out), "--n", "2", "--config"]
    assert md.main(argv) == 1
    name = md.default_name(BDDL); text = capsys.readouterr().out
    assert [r["reason"][:16] for r in _attempts(out, name)] == ["error:ValueError"] * 2     # stopped at the second equal exception
    assert '"end": "repeated_error"' in text and "2 consecutive attempts ended with the same exception" in text
    assert _records(out, name)[-1]["error"].startswith("error:ValueError")
    md.mode = {}; md.calls.clear()
    assert md.main(argv) == 0                                                       # corrected: the same (state, seed) again
    text = capsys.readouterr().out
    assert md.calls == [(f"{name}-0000", None), (f"{name}-0001", None)] and "ended with an exception and are made again" in text
    assert '"accepted": 2, "attempts": 2, "end": "at_target"' in text
    md.calls.clear()
    assert md.main(argv) == 0 and md.calls == [] and "nothing left to do" in capsys.readouterr().out   # the last record of a pair counts


def test_different_exceptions_use_the_ordinary_budget(md, tmp_path):
    out = tmp_path / "out"; k = [0]

    def boom(scene, seed):
        k[0] += 1
        raise RuntimeError(f"failure {k[0]}")
    md.mode = {0: boom, 1: boom, 2: boom}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)
    assert (end["end"], end["attempts"]) == ("excluded_budget", 4)
    md.mode = {}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)           # no exception is counted against the budget
    assert (end["end"], end["accepted"], end["attempts"], end["made"]) == ("at_target", 2, 2, 2)


def test_an_exception_between_two_verdicts_does_not_stop_the_task(md, tmp_path):
    out = tmp_path / "out"

    def boom(scene, seed):
        raise ValueError("once")
    md.mode = {0: boom}
    end = md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 2, A_GEN)
    assert (end["end"], end["accepted"], end["attempts"]) == ("at_target", 2, 3)


def _run_args(**kw):
    from libero_generator.runtime import flow
    return flow.run_args(**kw)


@pytest.mark.parametrize("sets, task, msg", [
    (["novalue"], [], "--set item `novalue` is not key=value"),
    (["v_max=fast"], [], "--set item `v_max=fast` cannot be applied"),
    ([], ["L-T-0001:=3"], "--set-task item `=3` is not key=value"),
    ([], ["L-T-0001:a_max=slow"], "--set-task item `a_max=slow` cannot be applied"),
])
def test_options_that_cannot_be_applied_are_refused_before_any_attempt(md, tmp_path, monkeypatch, sets, task, msg):
    from libero_generator.runtime import flow
    monkeypatch.setattr(flow, "configure", md.real_configure)
    with pytest.raises(md.TaskInputError, match=msg):
        md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 1, _run_args(set=sets, set_task=task))
    assert md.calls == [] and not (tmp_path / "out").exists()


def test_valid_options_pass_the_check_and_leave_the_arguments_alone(md, monkeypatch):
    """No false refusal: the base configuration plus the options of every shipped example pass, for the example's own BDDL."""
    from libero_generator.runtime import flow
    monkeypatch.setattr(flow, "configure", md.real_configure)
    sets, set_task = flow.options()
    dirs = [d for d in sorted((REPO / "examples").iterdir()) if (d / "options.json").exists()]
    assert len(dirs) >= 10
    for d in dirs:
        opts = json.loads((d / "options.json").read_text())
        a = _run_args(set=sets + list(opts.get("set") or []) + ["v_max=0.012"],
                      set_task=set_task + ["L-T-0001:" + kv for kv in opts.get("set_task") or []] + ["L-O-01:v_max=word_for_another_task"])
        before = dict(vars(a)); md.check_options(next(d.glob("*.bddl")), "L-T-0001", a)
        assert vars(a) == before                                                    # checked on a copy: the attempts see the same namespace


def test_option_check_runs_in_every_call(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN); md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN)
    assert len(md.configured) == 2 and md.configured[0][1:3] == ("moka_pot_between", "L-T-0001")


# ---------------------------------------------------------------- resume counts files, not records
def test_accepted_record_without_its_file_is_made_again(md, tmp_path, capsys):
    inits = _inits(tmp_path); out = tmp_path / "out"
    argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out), "--n", "2", "--config"]
    assert md.main(argv) == 0
    name = md.default_name(BDDL); first = (out / "npz" / f"{name}-0001.npz").read_bytes()
    (out / "npz" / f"{name}-0001.npz").unlink(); md.calls.clear(); capsys.readouterr()
    assert md.main(argv) == 0
    text = capsys.readouterr().out
    assert "1 accepted demonstration(s) have no file" in text and f"{name}-0001" in text and "nothing left to do" not in text
    assert md.calls == [(f"{name}-0001", None)]                                     # that (state, seed), not the next seed
    assert _npz(out) == [f"{name}-0000.npz", f"{name}-0001.npz"] and '"accepted": 2, "attempts": 2' in text
    assert np.load(out / "npz" / f"{name}-0001.npz")["action"].tobytes() == np.load(__import__("io").BytesIO(first))["action"].tobytes()
    md.calls.clear()
    assert md.main(argv) == 0 and md.calls == [] and "nothing left to do: 2 / 2" in capsys.readouterr().out


def test_missing_file_is_not_a_duplicate_of_itself(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.run_task(BDDL, inits, out, "RU-T-0001", 3, A_GEN)
    for p in (out / "npz").iterdir():
        p.unlink()
    end = md.run_task(BDDL, inits, out, "RU-T-0001", 3, A_GEN)
    assert (end["accepted"], end["attempts"], end["made"], end["end"]) == (3, 3, 3, "at_target") and len(_npz(out)) == 3
    assert [r["reason"] for r in _attempts(out)[3:]] == [None] * 3


# ---------------------------------------------------------------- the inputs against the compiled model (freeze_one)
class _Model:
    def __init__(self, nq, nv, bodies):
        self.nq, self.nv, self.bodies = nq, nv, bodies


@pytest.fixture
def oracle(monkeypatch, tmp_path):
    """freeze_one with a fake environment: a model of nq 20 + nv 19 (state length 40), fixed bodies `table` and `stove_1`, signature
    `oracle.sig`; the signature records are those of a platform nobody ships, so only the workspace record exists."""
    import freeze_models
    import make_demos as MD
    from libero_cleaner import oracle as O
    from libero_generator.runtime import fidelity, platform
    st = Namespace(sig="a" * 64, built=0, closed=0, frozen=[], fail=None, ws=tmp_path / "ws")

    class EpisodeOracle:
        def __init__(self, suite, task):
            if st.fail:
                raise st.fail
            st.built += 1; self.env = _Model(20, 19, ["table", "stove_1"])

        @staticmethod
        def fixture_poses_of(env):
            return {b: None for b in env.bodies}

        def close(self):
            st.closed += 1
    monkeypatch.setattr(O, "EpisodeOracle", EpisodeOracle); monkeypatch.setattr(fidelity, "_raw", lambda env: env)
    monkeypatch.setattr(fidelity, "model_signature", lambda env: dict(sha256=st.sig))
    monkeypatch.setattr(platform, "platform_key", lambda: "test-platform"); monkeypatch.setenv("LG_WORKSPACE", str(st.ws))
    monkeypatch.setattr(freeze_models, "freeze_derived", lambda o, bddl, sig: st.frozen.append(sig["sha256"]) or "frozen")
    monkeypatch.setattr(MD, "check_oracle", lambda: None); monkeypatch.setattr(MD, "step_budget", lambda: 300)
    st.record = lambda sha: (fidelity.workspace_file("test-platform").parent.mkdir(parents=True, exist_ok=True),
                             fidelity.workspace_file("test-platform").write_text(json.dumps({BDDL.stem: dict(sha256=sha)})))
    st.MD = MD
    return st


def test_state_length_is_compared_with_the_model_in_every_call(oracle):
    MD = oracle.MD
    assert MD.freeze_one(BDDL, 40, ["stove_1"], "a/0000.npz") == "frozen" and oracle.frozen == ["a" * 64]
    oracle.record("a" * 64)
    assert MD.freeze_one(BDDL, 40, ["stove_1"]) == "present" and oracle.frozen == ["a" * 64]       # an entry is never frozen again
    with pytest.raises(MD.TaskInputError, match=r"moka_pot_between.bddl: the initial states \(a/0000.npz\) have 53 values, the scene of "
                                                r"this BDDL needs 40 \(time \+ 20 joint positions \+ 19 joint velocities\)"):
        MD.freeze_one(BDDL, 53, ["stove_1"], "a/0000.npz")                            # also when the signature is on record
    with pytest.raises(MD.TaskInputError, match="have 39 values"):
        MD.freeze_one(BDDL, 39, None)
    assert oracle.built == oracle.closed == 4                                       # the environment is always closed


def test_fixtures_and_signature_are_compared_with_the_model(oracle):
    MD = oracle.MD
    with pytest.raises(MD.TaskInputError, match=r"name the fixtures \['microwave_1_main'\], which are not fixed bodies"):
        MD.freeze_one(BDDL, 40, ["microwave_1_main", "table"])
    oracle.record("b" * 64)                                                         # a record of another BDDL with this file name
    with pytest.raises(MD.TaskInputError, match="moka_pot_between.bddl: the scene of this BDDL is not the one recorded for this file name"):
        MD.freeze_one(BDDL, 40, ["table"])
    assert oracle.frozen == []
    oracle.fail = Exception("Missing close parenthesis")
    with pytest.raises(MD.TaskInputError, match="the environment of this BDDL cannot be built .*Missing close parenthesis"):
        MD.freeze_one(BDDL, 40, ["table"])


def test_wrong_length_state_is_refused_through_main(oracle, tmp_path, capsys, monkeypatch):
    from libero_generator.runtime import flow
    MD = oracle.MD; oracle.record("a" * 64)
    monkeypatch.setattr(flow, "generate_scene", lambda *a, **k: pytest.fail("an attempt was made"))
    monkeypatch.setattr(flow, "configure", lambda *a, **k: (None, None))
    inits = [_init(tmp_path / f"{i}.npz", n=53, fixtures=("stove_1",), seed=i) for i in range(2)]
    assert MD.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "1", "--config"]) == 2
    err = capsys.readouterr().err
    assert "refused:" in err and "0.npz" in err and "have 53 values" in err and "needs 40" in err and not (tmp_path / "out").exists()


def test_model_check_gets_the_state_length_and_fixtures_in_every_call(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN); md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN)
    assert md.freeze_calls == [(40, ["stove_1"]), (40, ["stove_1"])]


def test_no_model_signature_ends_the_task_with_status_one(md, tmp_path, monkeypatch, capsys):
    def no_freeze(bddl, init_len=None, fixtures=None, init_file=None):
        raise RuntimeError("body masses not seen for their class")
    monkeypatch.setattr(md, "freeze_one", no_freeze)
    out = tmp_path / "out"
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(out), "--n", "1", "--config"]) == 1
    text = capsys.readouterr().out
    assert "could not be frozen (error:RuntimeError:body masses not seen" in text and '"end": "no_model_signature"' in text
    assert md.calls == [] and _records(out, md.default_name(BDDL))[-1]["freeze"].startswith("error:RuntimeError")


# ---------------------------------------------------------------- the BDDL is checked before the first attempt
def _bddl(tmp_path, old, new, name="task.bddl"):
    text = BDDL.read_text(); assert old in text
    p = tmp_path / name; p.write_text(text.replace(old, new))
    return p


@pytest.mark.parametrize("old, new, msg", [
    ("(On moka_pot_2 kitchen_table_moka_pot_2_goal_region)", "(On moka_pt_2 kitchen_table_moka_pot_2_goal_region)",
     r"the goal literal \(On moka_pt_2 kitchen_table_moka_pot_2_goal_region\) names `moka_pt_2`, which the problem does not define "
     r"\(did you mean `moka_pot_2`\?\)"),
    ("(On moka_pot_2 kitchen_table_moka_pot_2_goal_region)", "(On moka_pot_2 kitchen_table_nowhere_region)", "names `kitchen_table_nowhere_region`"),
    ("(:obj_of_interest\n    moka_pot_2", "(:obj_of_interest\n    moka_pot_9", r":obj_of_interest names `moka_pot_9`"),
    ("(:obj_of_interest\n    moka_pot_2", "(:obj_of_interest\n    moka_pot_1",
     r"moves `moka_pot_2`, which `:obj_of_interest` does not list \(it lists \['moka_pot_1'\]\)"),
    ("  (:init\n", "  (:note x)\n\n  (:init\n", r"`\(:obj_of_interest ...\)` block must stand directly before `\(:init ...\)`"),
    ("(And (On moka_pot_2 kitchen_table_moka_pot_2_goal_region))", "(And (Stack moka_pot_2 moka_pot_1))",
     r"the goal is not supported \(NotImplementedError: no primitive covers the goal"),
    ("(And (On moka_pot_2 kitchen_table_moka_pot_2_goal_region))", "", "the problem has no goal"),
    ("(And (On moka_pot_2 kitchen_table_moka_pot_2_goal_region))", "(And (Not (On moka_pot_2 moka_pot_1)))", "is not `\\(<Predicate> <name> ...\\)`"),
    ("(define (problem", "(problem", "not a BDDL problem"),
])
def test_bddl_defects_are_refused_before_any_attempt(md, tmp_path, capsys, old, new, msg):
    bad = _bddl(tmp_path, old, new); inits = _inits(tmp_path)
    with pytest.raises(md.TaskInputError, match=msg):
        md.run_task(bad, inits, tmp_path / "out", "RU-T-0001", 1, A_GEN)
    assert md.main(["--bddl", str(bad), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "1", "--config"]) == 2
    assert "refused: task.bddl" in capsys.readouterr().err
    assert md.calls == [] and md.freeze_calls == [] and not (tmp_path / "out").exists()


def test_truncated_or_unbalanced_bddl_is_refused(md, tmp_path):
    text = BDDL.read_text(); cut = tmp_path / "cut.bddl"; cut.write_text(text[: len(text) // 2])
    with pytest.raises(md.TaskInputError, match=r"cut.bddl: not a BDDL problem: \d+ '\(' are never closed"):
        md.run_task(cut, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 1, A_GEN)
    more = tmp_path / "more.bddl"; more.write_text(text + "\n)\n")
    with pytest.raises(md.TaskInputError, match="a '\\)' closes nothing"):
        md.check_bddl(more)
    with pytest.raises(md.TaskInputError, match="cannot be read"):
        md.check_bddl(tmp_path / "absent.bddl")
    assert md.calls == [] and not (tmp_path / "out").exists()


def test_shipped_bddl_files_pass_the_check():
    import make_demos as MD
    files = sorted((REPO / "examples").glob("*/*.bddl"))
    assert len(files) >= 10
    for f in files:
        MD.check_bddl(f)


def test_libero_bddl_files_pass_the_check():
    """No false refusal: every BDDL of the LIBERO tree of the simulation image passes (skipped where the tree is absent)."""
    import make_demos as MD
    try:
        from libero_cleaner.oracle.episode_oracle import LIBERO_ROOT
    except Exception:  # noqa: BLE001
        pytest.skip("no LIBERO tree")
    files = sorted(Path(LIBERO_ROOT).glob("bddl_files/libero_*/*.bddl"))
    files = [f for f in files if f.parent.name in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")]
    if not files:
        pytest.skip("no LIBERO tree")
    for f in files:
        MD.check_bddl(f)


# ---------------------------------------------------------------- --example: the comparison with expected.json
@pytest.fixture
def example(md, tmp_path, monkeypatch):
    """An example directory (BDDL, three initial states, expected.json for two accepted attempts) and its expected attempts."""
    ex = tmp_path / "example"; (ex / "inits").mkdir(parents=True)
    shutil.copy(BDDL, ex / BDDL.name)
    for i in range(3):
        _init(ex / "inits" / f"{i:04d}.npz", seed=i)
    md.run_task(ex / BDDL.name, sorted(map(str, (ex / "inits").glob("*.npz"))), tmp_path / "ref", "RX-E-0099", 2, A_GEN)
    atts = [dict(episode=r["episode_id"], accepted=r["accepted"], reason=r["reason"], actions_sha16=r["actions_sha16"], steps=6)
            for r in _attempts(tmp_path / "ref", "RX-E-0099")]
    exp = dict(name="RX-E-0099", n=2, instruction="x", platform="test-platform", attempts=atts)
    (ex / "expected.json").write_text(json.dumps(exp)); md.calls.clear()
    from libero_generator.runtime import platform
    monkeypatch.setattr(platform, "platform_key", lambda: "test-platform")
    return ex, exp


def test_example_identical(md, example, tmp_path, capsys):
    ex, exp = example
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 0
    assert capsys.readouterr().out.rstrip().endswith("expected.json (test-platform): 2 / 2 attempts identical")
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 0     # the second call does nothing
    out = capsys.readouterr().out
    assert "nothing left to do" in out and out.rstrip().endswith("2 / 2 attempts identical") and len(md.calls) == 2


def test_example_with_another_action_hash(md, example, tmp_path, capsys):
    ex, exp = example
    exp["attempts"][1]["actions_sha16"] = "0" * 16; (ex / "expected.json").write_text(json.dumps(exp))
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 1
    out = capsys.readouterr().out
    assert "expected.json: RX-E-0099-0001: actions differ: actions_sha16" in out and "expected 0000000000000000" in out
    assert out.rstrip().endswith("1 / 2 attempts identical") and '"accepted": 2' in out


def test_example_on_a_platform_without_a_record_compares_the_verdicts_only(md, example, tmp_path, capsys, monkeypatch):
    ex, exp = example
    from libero_generator.runtime import platform
    monkeypatch.setattr(platform, "platform_key", lambda: "other-platform")
    exp["attempts"][1]["actions_sha16"] = "0" * 16; (ex / "expected.json").write_text(json.dumps(exp))   # the last bits differ there
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "actions differ" not in out and "this platform is other-platform and has no record of its own" in out
    assert out.rstrip().endswith("2 / 2 attempts with the same verdict")
    md.replay = {0: dict(oracle_collided=True)}                                        # a verdict that differs is still a difference
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out2")]) == 1
    assert "RX-E-0099-0000: verdict differs" in capsys.readouterr().out


def test_example_uses_the_record_of_its_platform(md, example, tmp_path, capsys, monkeypatch):
    ex, exp = example
    from libero_generator.runtime import platform
    monkeypatch.setattr(platform, "platform_key", lambda: "other-platform")
    assert md.expected_file(ex) == ex / "expected.json" and md.expected_file(ex, "test-platform") == ex / "expected.json"
    own = dict(exp, platform="other-platform"); (ex / "expected.other-platform.json").write_text(json.dumps(own))
    wrong = dict(exp, attempts=[dict(a, actions_sha16="0" * 16) for a in exp["attempts"]]); (ex / "expected.json").write_text(json.dumps(wrong))
    assert md.expected_file(ex) == ex / "expected.other-platform.json"
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 0
    assert capsys.readouterr().out.rstrip().endswith("expected.json (other-platform): 2 / 2 attempts identical")


def test_another_control_rate_is_a_warning(md, tmp_path, capsys, monkeypatch):
    from libero_cleaner.oracle import episode_oracle
    monkeypatch.setattr(episode_oracle, "CONTROL_FREQ", 20); monkeypatch.delenv("LG_CONTROL_FREQ", raising=False)   # main() sets both
    inits = _inits(tmp_path)
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "1", "--config", "--control-freq", "10"]) == 0
    err = capsys.readouterr().err
    assert "warning: the control rate is 10 Hz" in err and "untested" in err
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out20"), "--n", "1", "--config", "--control-freq", "20"]) == 0
    assert "warning" not in capsys.readouterr().err


def test_example_with_another_verdict(md, example, tmp_path, capsys):
    ex, exp = example
    md.replay = {0: dict(oracle_collided=True)}                                        # the first attempt is now rejected
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 1
    out = capsys.readouterr().out
    assert "expected.json: RX-E-0099-0000: verdict differs: accepted=False (reason collision), expected accepted=True" in out
    assert out.rstrip().endswith("1 / 2 attempts identical") and '"accepted": 2' in out   # two were accepted: the comparison decides


def test_example_with_a_missing_attempt(md, example, tmp_path, capsys):
    ex, exp = example
    exp["attempts"].append(dict(episode="RX-E-0099-0002", accepted=False, reason="collision", actions_sha16=None, steps=None))
    (ex / "expected.json").write_text(json.dumps(exp))
    assert md.main(["--example", str(ex), "--out", str(tmp_path / "out")]) == 1
    out = capsys.readouterr().out
    assert "expected.json: RX-E-0099-0002: not attempted" in out and out.rstrip().endswith("2 / 3 attempts identical")


def test_compare_expected_uses_the_last_record_of_an_episode():
    import make_demos as MD
    exp = dict(attempts=[dict(episode="e-0000", accepted=True, reason=None, actions_sha16="ab")])
    rec = lambda **k: dict(dict(kind="attempt", episode_id="e-0000"), **k)  # noqa: E731
    assert MD.compare_expected(exp, [rec(accepted=False, reason="error:ValueError:x"), rec(accepted=True, actions_sha16="ab")]) == []
    assert len(MD.compare_expected(exp, [rec(accepted=True, actions_sha16="ab"), rec(accepted=True, actions_sha16="cd")])) == 1
    assert len(MD.compare_expected(exp, [dict(kind="header"), dict(kind="task_end")])) == 1


# ---------------------------------------------------------------- exit status of every end, and the report lines
def test_exit_status_of_every_end(md, tmp_path, capsys):
    inits = _inits(tmp_path)

    def run(out, n, mode):
        md.mode = mode
        code = md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / out), "--n", str(n), "--config"])
        text = capsys.readouterr().out
        return code, json.loads([l for l in text.splitlines() if l.startswith("{")][-1])["end"], text
    one = lambda sc, seed: md.good(sc, seed) if seed is None else dict(success=False, accepted=False)  # noqa: E731
    assert run("a", 2, {})[:2] == (0, "at_target")
    code, end, text = run("b", 2, {0: one, 1: "fail", 2: "fail"})                   # below --n, but something was accepted
    assert (code, end) == (0, "cap_4N") and "the task ended with cap_4N: 1 / 2 demonstrations accepted" in text
    assert run("c", 2, {0: "fail", 1: "fail", 2: "fail"})[:2] == (1, "excluded_budget")
    code, end, text = run("c", 2, {})                                               # the same output again: no attempt
    assert (code, end) == (1, "excluded_budget") and "no attempt was made in this call: the task ended earlier (excluded_budget)" in text
    assert run("d", 2, {0: "infeasible", 1: "infeasible", 2: "infeasible"})[:2] == (1, "infeasible_deterministic")
    inf = lambda sc, seed: dict(success=False, accepted=False, infeasible=dict(reason="r", needs_skill="shelf_side"))  # noqa: E731
    assert run("e", 2, {0: inf, 1: inf, 2: inf})[:2] == (1, "needs_skill")


def test_attempt_line_names_the_collision_and_the_failed_stage(md, tmp_path, capsys):
    coll = dict(cause="robot", objects={"plate_1": dict(max_mm=220.728, first_over_mm_step=253, touched_by={"white_yellow_mug_1_main": 165}),
                                        "bowl_1": dict(max_mm=3.2, first_over_mm_step=300, touched_by={})})
    seq = dict(done=None, bounds=[dict(step=0, primitive="open_close", literal=["Open", "drawer"], finish=54),
                                  dict(step=1, primitive="pick_and_place", literal=["In", "cheese", "drawer"], finish=None)])
    md.mode = {0: lambda sc, seed: dict(success=False, accepted=False, oracle_collided=True, collision=coll),
               1: lambda sc, seed: dict(success=False, accepted=False, primitive="sequence", steps=seq,
                                        retry=dict(attempts=[1, 2, 3, 4])),
               2: lambda sc, seed: dict(success=False, accepted=False, primitive="pick_and_place",
                                        steps=dict(close=76, grasped=80, released=278, landed=None, done=None, interest=309))}
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 2, A_GEN, max_attempts=3)
    l0, l1, l2 = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[RU-T-0001] accepted")]
    assert l0.startswith("[RU-T-0001] accepted 0/2 attempts 1/8 RU-T-0001-0000 collision ")
    assert "(plate_1 moved 220.7 mm, over 1 mm from step 253, touched by white_yellow_mug_1_main; bowl_1 moved 3.2 mm, over 1 mm from step 300 (cause: robot))" in l0
    assert "generation_failed" in l1 and "sequence: the goal was not reached: step 1 pick_and_place (In cheese drawer) did not finish; 4 run(s)" in l1
    assert "pick_and_place: the goal was not reached: last milestone `released` at step 278; 1 run(s)" in l2


def test_attempt_line_of_an_export_collision_and_of_an_acceptance(md, tmp_path, capsys):
    md.replay = {0: dict(max_disp_mm=2.345, worst_obj="ketchup_1")}
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 1, A_GEN)
    l0, l1 = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[RU-T-0001] accepted")]
    assert l0.endswith("collision 0.0s (export replay: ketchup_1 moved 2.35 mm (limit 1 mm))") or "(export replay: ketchup_1 moved 2.35 mm (limit 1 mm))" in l0
    assert l1.startswith("[RU-T-0001] accepted 1/1 attempts 2/4 RU-T-0001-0001 accepted ") and "(" not in l1
    assert md.reason_detail(dict(reason="collision", collision_info="broken")) == ""         # never raises


# ---------------------------------------------------------------- arguments
def _argv(tmp_path, *more, n="1"):
    return ["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(tmp_path / "out"), "--n", n, "--config", *more]


@pytest.mark.parametrize("n", ["0", "-3"])
def test_n_below_one_is_refused(md, tmp_path, capsys, n):
    with pytest.raises(SystemExit) as e:
        md.main(_argv(tmp_path, n=n))
    assert e.value.code == 2 and "at least one demonstration" in capsys.readouterr().err and not (tmp_path / "out").exists()
    with pytest.raises(md.TaskInputError, match="at least one demonstration"):
        md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", int(n), A_GEN)


def test_attempt_timeout_arms_the_alarm_and_zero_means_no_cap(md, tmp_path, capsys):
    left = []

    def probe(scene, seed):
        left.append(signal.alarm(0))                     # seconds left on the attempt's alarm (0: none armed)
        return md.good(scene, seed)
    md.mode = {0: probe}
    assert md.main(_argv(tmp_path)) == 0 and 590 <= left[-1] <= 600
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(tmp_path / "o2"), "--n", "1", "--config",
                    "--attempt-timeout", "0"]) == 0 and left[-1] == 0
    with pytest.raises(SystemExit) as e:
        md.main(_argv(tmp_path, "--attempt-timeout", "-5"))
    assert e.value.code == 2 and "must not be negative" in capsys.readouterr().err


def test_options_file_errors_are_refusals(md, tmp_path, capsys):
    bad = tmp_path / "bad.json"; bad.write_text('{"set": ["a=1"')
    lst = tmp_path / "list.json"; lst.write_text('["a=1"]')
    for f in (bad, lst, tmp_path / "absent.json"):
        with pytest.raises(SystemExit) as e:
            md.main(_argv(tmp_path, "--options", str(f)))
        assert e.value.code == 2 and f"--options {f}" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(tmp_path / "out"), "--config", "ops/recipe/absent.txt"])
    assert e.value.code == 2 and "--config" in capsys.readouterr().err
    assert md.calls == [] and not (tmp_path / "out").exists()


def test_relative_out_lands_in_the_workspace(md, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LG_WORKSPACE", str(tmp_path / "ws")); monkeypatch.chdir(tmp_path)
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", "demos/rel", "--n", "1", "--config"]) == 0
    assert _npz(tmp_path / "ws" / "demos" / "rel") and not (tmp_path / "demos").exists()
    assert f"--out demos/rel is relative: writing to {tmp_path / 'ws' / 'demos' / 'rel'}" in capsys.readouterr().out


def test_help_is_complete(md, capsys):
    with pytest.raises(SystemExit) as e:
        md.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert e.value.code == 0 and "Runs inside the simulation environment." in text and "--wall-cap HOURS" in text
    assert "0 = no cap" in text and "Exit status:" in text and "3 wall cap" in text


def test_name_of_a_configured_task_is_announced(md, tmp_path, capsys):
    cfg = REPO / "ops" / "recipe" / "task_options.txt"
    tid = cfg.read_text().split()[1].split(":", 1)[0]                                 # a task id of the base configuration
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(tmp_path / "out"), "--n", "1",
                    "--name", "RA-" + tid.split("-", 1)[1]]) == 0
    assert f"per-task option(s) for {tid}" in capsys.readouterr().out
    assert md.main(_argv(tmp_path)) == 0 and "per-task option" not in capsys.readouterr().out


def test_the_same_initial_state_twice_is_refused(md, tmp_path):
    inits = _inits(tmp_path); twin = tmp_path / "twin.npz"; shutil.copy(inits[0], twin)
    with pytest.raises(md.TaskInputError, match="has the same content as"):
        md.run_task(BDDL, inits + [str(twin)], tmp_path / "out", "RU-T-0001", 1, A_GEN)
    assert md.calls == [] and not (tmp_path / "out").exists()


def test_record_after_a_partial_line_is_not_lost(md, tmp_path):
    log = tmp_path / "r" / "x.jsonl"
    md.append_record(str(log), dict(kind="header", a=1))
    with open(log, "a") as f:
        f.write('{"kind": "attempt", "episode_id": "RU-T-00')                       # killed during the write
    md.append_record(str(log), dict(kind="resume", b=2)); md.append_record(str(log), dict(kind="task_end"))
    assert [r["kind"] for r in md.read_records(str(log))] == ["header", "resume", "task_end"]
    assert log.read_text().count("\n") == 4


# ---------------------------------------------------------------- --salvage-timeout
def test_salvage_takes_only_a_fresh_valid_run(tmp_path):
    import os
    import time

    import make_demos as MD
    GEN = Namespace(_name=lambda scene, seed: scene + (f"_s{seed}" if seed is not None else ""), _strict=lambda a: False,
                    _failed=lambda r, st: not r.get("accepted"))

    def run(rel, mtime, log=True, **r):
        d = tmp_path / rel; d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(r))
        if log:
            (d / "log.npz").write_bytes(b"x")
        os.utime(d / "result.json", (mtime, mtime))
    t0 = time.time()
    run("runs_cand/a/E-0000", t0 - 100, success=True, accepted=True)                 # older than the attempt: of an earlier call
    run("runs_cand/b/E-0000", t0 + 5, success=True, accepted=False)                  # not valid
    run("runs_cand/c/E-0000", t0 + 5, success=True, accepted=True, oracle_collided=True)
    run("runs_cand/d/E-0000", t0 + 5, log=False, success=True, accepted=True)        # no action log
    assert MD.salvage(tmp_path, GEN, "E-0000", None, None, t0) is None
    run("runs_retry/E-0000_s1000", t0 + 5, success=True, accepted=True)
    r = MD.salvage(tmp_path, GEN, "E-0000", None, None, t0)
    assert r["_salvaged_from"] == "runs_retry/E-0000_s1000" and (tmp_path / "runs" / "E-0000" / "log.npz").exists()


def test_timeout_with_salvage_accepts_the_finished_run(md, tmp_path, monkeypatch):
    def slow(scene, seed):
        md.good(scene, seed); raise md.Timeout("attempt timeout")
    monkeypatch.setattr(md, "salvage", lambda out, GEN, scene, seed, a_gen, t0: dict(md.good(scene, seed), _salvaged_from="runs_cand/x"))
    md.mode = {0: slow}
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "a", "RU-T-0001", 1, A_GEN, salvage_timeout=True, max_attempts=1)
    a0 = _attempts(tmp_path / "a")[0]
    assert a0["accepted"] and a0["salvaged"] == "runs_cand/x"
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "b", "RU-T-0001", 1, A_GEN, max_attempts=1)    # without the option: a timeout
    assert _attempts(tmp_path / "b")[0]["reason"] == "timeout" and _npz(tmp_path / "b") == []


# ---------------------------------------------------------------- the episode step budget (LG_MAX_STEPS)
def test_step_budget_is_recorded_in_records_and_meta(md, tmp_path, monkeypatch):
    for budget, out in ((300, tmp_path / "a"), (60, tmp_path / "b")):
        monkeypatch.setattr(md, "step_budget", lambda b=budget: b)
        md.run_task(BDDL, _inits(tmp_path), out, "RU-T-0001", 1, A_GEN)
        recs = _records(out, "RU-T-0001")
        assert [(r["kind"], r["max_steps"]) for r in recs] == [("header", budget), ("attempt", budget), ("task_end", budget)]
        assert json.loads(str(np.load(out / "npz" / "RU-T-0001-0000.npz")["meta"]))["max_steps"] == budget
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "b", "RU-T-0001", 2, A_GEN)                    # the same budget: continues
    assert [(r["kind"], r["max_steps"]) for r in _records(tmp_path / "b", "RU-T-0001")][3:] == [("resume", 60), ("attempt", 60), ("task_end", 60)]


def test_real_step_budget_is_the_oracles_and_a_bad_variable_is_a_refusal(monkeypatch):
    import make_demos as MD
    from libero_cleaner.oracle import episode_oracle as KR
    monkeypatch.setattr(KR, "MAX_STEPS", 77)
    assert MD.step_budget() == 77

    def bad_import(name, *a, **k):
        if name == "libero_cleaner.oracle":
            raise ValueError("LG_MAX_STEPS='abc' is not a valid episode step budget")
        return real_import(name, *a, **k)
    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", bad_import)
    with pytest.raises(MD.TaskInputError, match="^LG_MAX_STEPS='abc' is not a valid episode step budget$"):
        MD.step_budget()


@pytest.mark.parametrize("bad", ["abc", "", "0", "991"])
def test_bad_step_budget_is_refused_by_name_before_anything_else(tmp_path, bad):
    """The whole script in a fresh interpreter: the refusal names the variable, not an option of the configuration."""
    import os
    import subprocess
    env = dict(os.environ, LG_MAX_STEPS=bad, LG_WORKSPACE=str(tmp_path / "ws"))
    inits = sorted((EXAMPLE / "inits").glob("*.npz"))[:1]
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "make_demos.py"), "--bddl", str(BDDL), "--inits", *map(str, inits),
                        "--out", str(tmp_path / "out"), "--n", "1"], env=env, capture_output=True, text=True)
    assert p.returncode == 2, p.stderr
    assert p.stderr.startswith(f"refused: LG_MAX_STEPS={bad!r} is not a valid episode step budget: it must be an integer from 1 to 990")
    assert "flow=True" not in p.stderr + p.stdout and "Traceback" not in p.stderr and not (tmp_path / "out").exists()


def test_resume_under_another_step_budget_is_refused(md, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"; inits = _inits(tmp_path); log = out / "records" / "RU-T-0001.jsonl"
    md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN)
    before = log.read_text(); n_calls = len(md.calls)
    monkeypatch.setattr(md, "step_budget", lambda: 200)
    with pytest.raises(md.TaskInputError, match="LG_MAX_STEPS=300"):
        md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)
    assert log.read_text() == before and len(md.calls) == n_calls and md.freeze_calls == [(40, ["stove_1"])]   # nothing run or written
    monkeypatch.setattr(md, "step_budget", lambda: 300)
    assert md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)["accepted"] == 2                # the recorded budget continues
    # the other direction, through main: records made with 60, a call with the default
    out2 = tmp_path / "out2"; argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out2), "--n", "1", "--config"]
    monkeypatch.setattr(md, "step_budget", lambda: 60)
    assert md.main(argv) == 0
    monkeypatch.setattr(md, "step_budget", lambda: 300); capsys.readouterr()
    assert md.main(argv) == 2
    err = capsys.readouterr().err
    assert "refused:" in err and "LG_MAX_STEPS=60 " in err


def test_records_without_a_step_budget_count_as_300(md, tmp_path, monkeypatch):
    out = tmp_path / "out"; inits = _inits(tmp_path); log = out / "records" / "RU-T-0001.jsonl"
    md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN)
    old = [json.loads(l) for l in log.read_text().splitlines()]
    log.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "max_steps"}) + "\n" for r in old))   # records without the key
    assert md.run_task(BDDL, inits, out, "RU-T-0001", 2, A_GEN)["accepted"] == 2
    monkeypatch.setattr(md, "step_budget", lambda: 301)
    with pytest.raises(md.TaskInputError, match="LG_MAX_STEPS=300 "):
        md.run_task(BDDL, inits, out, "RU-T-0001", 3, A_GEN)
    md.check_budget("x.jsonl", [dict(kind="task_end"), dict(kind="resume", max_steps=5)], "RU-T-0001", 301)   # no attempt was made: no budget
    with pytest.raises(md.TaskInputError, match="LG_MAX_STEPS=60, 300 "):
        md.check_budget("x.jsonl", [dict(kind="header", max_steps=60), dict(kind="attempt")], "RU-T-0001", 60)


def _unfinished(md, phases):
    """A generation that did not reach the goal, with the run log of a policy that went through `phases`."""
    def run(scene, seed):
        d = Path(md.runs) / (scene.episode_id + (f"_s{seed}" if seed is not None else "")); d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "log.npz", phase=np.array(phases), actions=np.zeros((len(phases), 7), np.float32))
        return dict(success=False, accepted=False, done=False, primitive="pick_and_place", steps=dict(touched=45, done=None))
    return run


def test_attempt_that_ran_out_of_step_budget_says_so(md, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(md, "step_budget", lambda: 60)
    md.mode = {0: _unfinished(md, ["reach"] * 45 + ["place"] * 15),              # still placing at step 60: the budget ended it
               1: _unfinished(md, ["reach"] * 45 + ["place"] * 10 + ["done"] * 5),   # the policy finished, the goal does not hold
               2: _unfinished(md, ["reach"] * 45 + ["place"] * 14)}              # (a log shorter than the budget)
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 2, A_GEN, max_attempts=3)
    l0, l1, l2 = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[RU-T-0001] accepted")]
    assert "generation_failed" in l0 and ("(pick_and_place: the goal was not reached: last milestone `touched` at step 45 "
                                          "(step budget 60 reached; LG_MAX_STEPS); 1 run(s) of this state)") in l0
    assert "generation_failed" in l1 and "step budget" not in l1 and "generation_failed" in l2 and "step budget" not in l2
    a0, a1, a2 = _attempts(tmp_path / "out")
    assert a0["step_budget_reached"] is True and a0["max_steps"] == 60 and a0["reason"] == "generation_failed"
    assert "step_budget_reached" not in a1 and "step_budget_reached" not in a2
    assert md.budget_reached(tmp_path / "nowhere", 60) is False                                   # no log: cannot tell, never raises


# ---------------------------------------------------------------- the oracle check comes before the first environment
def test_oracle_check_runs_before_the_model_check_in_every_call(md, tmp_path):
    out = tmp_path / "out"; inits = _inits(tmp_path)
    md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN); md.run_task(BDDL, inits, out, "RU-T-0001", 1, A_GEN)
    assert md.oracle_checks == [0, 1] and len(md.freeze_calls) == 2                               # each before that call's model check


@pytest.mark.parametrize("msg", ["no frozen oracle record at ops/oracle/frozen.x.json; run scripts/oracle_selftest.py --freeze first",
                                 "the acceptance oracle changed (its code, the benchmark or the simulator) since it was frozen: frozen 1/a vs live 1/b."])
def test_failed_oracle_check_is_a_refusal_and_nothing_is_built_or_frozen(oracle, tmp_path, capsys, monkeypatch, msg):
    """The real check_oracle and the real freeze_one on a fake environment: no environment, no signature, no record, exit status 2."""
    from libero_cleaner import oracle as O
    from libero_generator.runtime import flow
    MD = oracle.MD

    def refuse():
        raise RuntimeError(msg)
    monkeypatch.setattr(O, "assert_frozen", refuse); monkeypatch.setattr(MD, "check_oracle", getattr(MD, "real_check_oracle", MD.check_oracle))
    monkeypatch.setattr(flow, "generate_scene", lambda *a, **k: pytest.fail("an attempt was made"))
    monkeypatch.setattr(flow, "configure", lambda *a, **k: (None, None))
    inits = [_init(tmp_path / f"{i}.npz", seed=i) for i in range(2)]
    assert MD.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "1", "--config"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: the acceptance oracle check failed: " + msg)
    assert oracle.built == 0 and oracle.frozen == [] and not (tmp_path / "out").exists()
    assert not oracle.ws.exists() or not list(oracle.ws.rglob("*.json"))                          # no signature in the workspace record


def test_passing_oracle_check_lets_a_new_signature_be_frozen(oracle, monkeypatch):
    from libero_cleaner import oracle as O
    MD = oracle.MD; seen = []
    monkeypatch.setattr(O, "assert_frozen", lambda: seen.append(1) or {})
    monkeypatch.setattr(MD, "check_oracle", getattr(MD, "real_check_oracle", MD.check_oracle))
    MD.check_oracle()
    assert seen == [1] and MD.freeze_one(BDDL, 40, ["stove_1"]) == "frozen"


# ---------------------------------------------------------------- options: unknown keys and values of the wrong kind
@pytest.mark.parametrize("sets, task, msg", [
    (["nosuchkey=1"], [], r"--set item `nosuchkey=1`: no parameter is named `nosuchkey`"),
    ([" v_max=0.01"], [], r"--set item ` v_max=0.01`: no parameter is named ` v_max` \(did you mean `v_max`\?\)"),
    (["v_maxx=0.01"], [], r"no parameter is named `v_maxx` \(did you mean `v_max`\?\)"),
    ([], ["L-T-0001:nosuchkey=1"], r"--set-task item `nosuchkey=1`: no parameter is named `nosuchkey`"),
    (["margin_xy=None"], [], r"--set item `margin_xy=None` cannot be applied: `margin_xy` \(default 0.01\) does not take None"),
    (["margin_xy=(1,2)"], [], r"--set item `margin_xy=\(1,2\)` cannot be applied: `margin_xy` is a number \(default 0.01\), `\(1,2\)` is not"),
    (["margin_xy=True"], [], r"`margin_xy` is a number \(default 0.01\), `True` is not"),
    ([], ["L-T-0001:margin_xy=[1]"], r"--set-task item `margin_xy=\[1\]` cannot be applied"),
])
def test_unknown_keys_and_values_of_the_wrong_kind_are_refused(md, tmp_path, monkeypatch, sets, task, msg):
    from libero_generator.runtime import flow
    monkeypatch.setattr(flow, "configure", md.real_configure)
    with pytest.raises(md.TaskInputError, match=msg):
        md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 1, _run_args(set=sets, set_task=task))
    assert md.calls == [] and md.freeze_calls == [] and not (tmp_path / "out").exists()


def test_unknown_key_is_refused_also_for_a_sequence_and_an_item_of_another_task_is_not_checked(md, monkeypatch):
    from libero_generator.runtime import flow
    monkeypatch.setattr(flow, "configure", md.real_configure)
    seq = REPO / "examples" / "open_drawer_take_bowl"; bddl = next(seq.glob("*.bddl"))
    _, ctrl = md.real_configure(str(seq), bddl.stem, "L-T-0001", __import__("libero_generator.tasks", fromlist=["resolve"]).resolve(bddl.read_text()),
                                _run_args())
    assert hasattr(ctrl, "child")                                                              # a sequence passes other keys to its steps
    with pytest.raises(md.TaskInputError, match="no parameter is named `nosuchkey`"):
        md.check_options(bddl, "L-T-0001", _run_args(set=["nosuchkey=1"]))
    with pytest.raises(md.TaskInputError, match="`over_travel` is a number"):                   # a step's parameter, wrong kind
        md.check_options(bddl, "L-T-0001", _run_args(set=["over_travel=far"]))
    md.check_options(bddl, "L-T-0001", _run_args(set=["over_travel=0.05"], set_task=["L-O-01:nosuchkey=1"]))
    md.check_options(BDDL, "L-T-0001", _run_args(set=["over_travel=0.05"]))                     # another primitive's key: no effect, accepted


def test_every_shipped_option_passes_the_item_check():
    """ops/recipe/options.txt, ops/recipe/task_options.txt and every examples/*/options.json: each item names a parameter and
    has a value of the right kind, checked the strict way (against every class that has the key, as for a sequence)."""
    import make_demos as MD
    from libero_generator.runtime import flow
    sets, set_task = flow.options(("ops/recipe/options.txt",))[0], flow.options(("ops/recipe/task_options.txt",))[1]
    assert len(sets) > 50 and len(set_task) > 50 and all(":" in t for t in set_task)
    items = [(kv, "--set") for kv in sets] + [(t.split(":", 1)[1], "--set-task") for t in set_task]
    files = sorted((REPO / "examples").glob("*/options.json"))
    assert len(files) >= 10
    for f in files:
        o = json.loads(f.read_text())
        assert set(o) <= {"set", "set_task"} and (o.get("set") or o.get("set_task"))
        items += [(kv, "--set") for kv in o.get("set") or []] + [(kv, "--set-task") for kv in o.get("set_task") or []]
    classes = MD.option_classes(); seq = Namespace(child={})
    assert len(classes) >= 7
    for kv, flag in items:
        MD.check_item(kv, flag, None, seq, classes)
    with pytest.raises(MD.TaskInputError):
        MD.check_item("nosuchkey=1", "--set", None, seq, classes)


def test_failure_of_the_set_up_itself_is_not_blamed_on_an_option(md, monkeypatch):
    """configure fails whatever the options are (here: with none at all): the exception propagates, no item is named."""
    from libero_generator.runtime import flow

    def broken(*a, **k):
        raise ImportError("no module named sim")
    monkeypatch.setattr(flow, "configure", broken)
    with pytest.raises(ImportError, match="no module named sim"):
        md.check_options(BDDL, "L-T-0001", _run_args(set=["v_max=0.012"]))


# ---------------------------------------------------------------- interrupt (SIGINT / SIGTERM)
def _hashes(out, name):
    return {r["episode_id"]: r["actions_sha16"] for r in _records(out, name) if r["kind"] == "attempt" and r["accepted"]}


def _kill_self(sig):
    import os
    os.kill(os.getpid(), sig)
    for _ in range(100):                                 # the handler runs between two bytecodes
        pass


@pytest.mark.parametrize("sig, status", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_interrupt_during_an_attempt_stops_the_call_and_resume_gives_the_same_episodes(md, tmp_path, capsys, sig, status):
    inits = _inits(tmp_path); out = tmp_path / "out"; name = md.default_name(BDDL)
    argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out), "--n", "3", "--config"]

    def interrupted(scene, seed):
        if len(md.calls) > 2:
            pytest.fail("another attempt was started after the signal")
        md.good(scene, seed); _kill_self(sig)
        pytest.fail("the attempt went on after the signal")
    md.mode = {1: interrupted}
    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    assert md.main(argv) == status
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before and md._INT == dict(sig=None, live=False)
    text = capsys.readouterr().out
    assert f"interrupted during {name}-0001" in text and f"interrupted ({signal.Signals(sig).name}) with 1 / 3 demonstrations accepted" in text
    assert "Call again with the same --out to continue" in text and '"end": "interrupted"' in text
    recs = _records(out, name)
    assert [r["kind"] for r in recs] == ["header", "attempt", "task_end"] and recs[-1]["end"] == "interrupted"   # no record of the cut attempt
    assert (recs[-1]["accepted"], recs[-1]["attempts"]) == (1, 1) and _npz(out) == [f"{name}-0000.npz"]
    md.mode = {}
    assert md.main(argv) == 0                                                                   # the next call makes it again
    ref = tmp_path / "ref"
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(ref), "--n", "3", "--config"]) == 0
    assert _hashes(out, name) == _hashes(ref, name) and len(_hashes(out, name)) == 3
    for f in _npz(ref):
        assert np.array_equal(np.load(out / "npz" / f)["action"], np.load(ref / "npz" / f)["action"])


def test_interrupt_whose_exception_is_swallowed_still_stops_the_attempt(md, tmp_path, capsys, monkeypatch):
    """An exception raised while a destructor runs is ignored by Python: the first raise is lost, the attempt goes on. The
    signal is remembered and raised again."""
    import time
    monkeypatch.setattr(md, "INTERRUPT_RETRY_S", 1)

    def swallowing(scene, seed):
        try:
            _kill_self(signal.SIGINT)
        except BaseException:  # noqa: BLE001
            pass
        t0 = time.time()
        while time.time() - t0 < 20:
            time.sleep(0.02)
        pytest.fail("the attempt went on after the signal")
    md.mode = {0: swallowing}
    out = tmp_path / "out"; t0 = time.time()
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(out), "--n", "1", "--config"]) == 130
    assert time.time() - t0 < 10 and [r["kind"] for r in _records(out, md.default_name(BDDL))] == ["header", "task_end"]


def test_interrupt_swallowed_until_the_generation_returns_discards_the_attempt(md, tmp_path):
    def swallowing(scene, seed):
        if len(md.calls) > 1:
            pytest.fail("another attempt was started after the signal")
        try:
            _kill_self(signal.SIGINT)
        except BaseException:  # noqa: BLE001
            pass
        return md.good(scene, seed)                      # returns before the signal is raised again
    md.mode = {0: swallowing}
    out = tmp_path / "out"
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(out), "--n", "1", "--config"]) == 130
    assert [r["kind"] for r in _records(out, md.default_name(BDDL))] == ["header", "task_end"] and _npz(out) == []


def test_interrupt_while_a_demonstration_is_written_finishes_that_record(md, tmp_path, monkeypatch, capsys):
    from libero_generator.export import npz as NPZ
    write = NPZ.write_npz; sent = []

    def write_npz(res, path, meta):
        if not sent:
            sent.append(1); _kill_self(signal.SIGINT)    # must not cut the write
        write(res, path, meta)
    monkeypatch.setattr(NPZ, "write_npz", write_npz)
    inits = _inits(tmp_path); out = tmp_path / "out"; name = md.default_name(BDDL)
    argv = ["--bddl", str(BDDL), "--inits", *inits, "--out", str(out), "--n", "2", "--config"]
    assert md.main(argv) == 130
    recs = _records(out, name)
    assert [r["kind"] for r in recs] == ["header", "attempt", "task_end"] and recs[1]["accepted"] and recs[-1]["end"] == "interrupted"
    assert _npz(out) == [f"{name}-0000.npz"] and not list((out / ".npz_tmp").iterdir()) and len(md.calls) == 1
    assert md.main(argv) == 0 and len(_hashes(out, name)) == 2


def test_interrupt_that_arrives_with_the_last_acceptance_is_a_normal_end(md, tmp_path, monkeypatch):
    from libero_generator.export import npz as NPZ
    write = NPZ.write_npz

    def write_npz(res, path, meta):
        _kill_self(signal.SIGINT); write(res, path, meta)
    monkeypatch.setattr(NPZ, "write_npz", write_npz)
    out = tmp_path / "out"
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(out), "--n", "1", "--config"]) == 0
    assert _records(out, md.default_name(BDDL))[-1]["end"] == "at_target"


def test_without_mains_handlers_run_task_is_not_changed_by_the_interrupt_state(md, tmp_path):
    assert md._INT == dict(sig=None, live=False)
    md.run_task(BDDL, _inits(tmp_path), tmp_path / "out", "RU-T-0001", 1, A_GEN)
    assert md._INT == dict(sig=None, live=False) and _records(tmp_path / "out", "RU-T-0001")[-1]["end"] == "at_target"


def test_main_asks_for_the_step_budget_before_the_generator_is_imported(md, tmp_path, monkeypatch, capsys):
    """flow.run_args imports the generator, whose modules read the budget when they are imported: main refuses before that."""
    from libero_generator.runtime import flow

    def bad():
        raise md.TaskInputError("LG_MAX_STEPS='abc' is not a valid episode step budget")
    monkeypatch.setattr(md, "step_budget", bad)
    monkeypatch.setattr(flow, "run_args", lambda **kw: pytest.fail("the generator was imported before the budget was checked"))
    assert md.main(["--bddl", str(BDDL), "--inits", *_inits(tmp_path), "--out", str(tmp_path / "out"), "--n", "1"]) == 2
    assert capsys.readouterr().err == "refused: LG_MAX_STEPS='abc' is not a valid episode step budget\n" and not (tmp_path / "out").exists()


def test_zero_acc_wall_zero_is_no_cap_and_changed_options_are_said(md, tmp_path, capsys):
    inits = _inits(tmp_path)
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "1", "--config", "--zero-acc-wall", "0"]) == 0
    assert '"accepted": 1' in capsys.readouterr().out                                # not ended before the first attempt
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "2", "--config"]) == 0
    assert "the options of this call differ" not in capsys.readouterr().out          # the same options: no note
    assert md.main(["--bddl", str(BDDL), "--inits", *inits, "--out", str(tmp_path / "out"), "--n", "3", "--config", "--set", "v_max=0.02"]) == 0
    assert "note: the options of this call differ from those of the earlier call into this output" in capsys.readouterr().out


def test_notes_of_an_accepted_attempt_and_the_primitives_of_an_episode(md):
    """an accepted episode without its release tail says so on the attempt line; one with the tail says nothing"""
    assert md.no_tail_note(None) == "" and md.no_tail_note({"extended": True, "reasons": []}) == ""
    n = md.no_tail_note({"extended": False, "reasons": ["collision: non-target 1.31 mm > 1 mm"]})
    assert "no release tail" in n and "1.31 mm" in n and ":obj_of_interest" in n
    assert "goal no longer held" in md.no_tail_note({"extended": False, "reasons": ["goal_lost: the done predicate does not hold after the last step"]})
    assert "toppled" in md.no_tail_note({"extended": False, "reasons": ["topple_final: mug_1 tilted 58.8 deg"]})
    assert "list it there" in md.no_tail_note({"extended": False, "reasons": ["displacement: non-target 0.04 -> 0.55 mm during the tail"]})
    assert "closed" not in n                                                              # a pick_and_drop ends with the fingers open
    assert md.reason_detail({"accepted": True, "release": {"extended": False, "reasons": ["collision: x"]}}).startswith("no release tail")
    assert md.reason_detail({"accepted": True, "release": {"extended": True}}) == ""
    assert "already holds" in md.reason_detail({"reason": "goal_at_start"})
    assert md.primitives_of({"primitive": "pick_and_drop"}, {"done": 9}) == ["pick_and_drop"]
    assert md.primitives_of({"primitive": "sequence"}, {"bounds": [{"primitive": "open_close"}, {"primitive": "open_close", "skipped": True},
                                                                  {"primitive": "pick_and_place"}]}) == ["open_close", "pick_and_place"]


@pytest.mark.parametrize("n, k", [(1, 3), (1, 5), (2, 3)])
def test_a_goal_that_holds_in_every_state_ends_the_task_with_goal_at_start(md, tmp_path, n, k):
    """one short attempt per state, also with more states than the attempt budgets of n: the end names the goal, not the budget"""
    md.mode = {i: (lambda scene, seed: md.good(scene, seed, acts=np.full((1, 7), 0.01, np.float32))) for i in range(k)}
    end = md.run_task(BDDL, _inits(tmp_path, k), tmp_path / "out", "RU-T-0001", n, A_GEN)
    reasons = [r.get("reason") for r in _records(tmp_path / "out", "RU-T-0001") if r["kind"] == "attempt"]
    assert end["end"] == "goal_at_start" and reasons == ["goal_at_start"] * k


def test_goal_at_start_attempts_use_no_budget(md, tmp_path):
    """states whose goal already holds do not keep the other states from their attempts, and the end names what the rest gave"""
    gs = lambda scene, seed: md.good(scene, seed, acts=np.full((1, 7), 0.01, np.float32))
    md.mode = {i: gs for i in range(8)}                                                    # state 8: accepted (the stub's default)
    end = md.run_task(BDDL, _inits(tmp_path, 9), tmp_path / "a", "RU-T-0001", 1, A_GEN)
    assert end["end"] == "at_target" and end["accepted"] == 1
    md.mode = {**{i: gs for i in range(6)}, 6: "infeasible"}
    end = md.run_task(BDDL, _inits(tmp_path, 7), tmp_path / "b", "RU-T-0001", 1, A_GEN)
    assert end["end"] == "infeasible_deterministic"
