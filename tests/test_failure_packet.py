"""Failure packets (runtime/failure_packet.py) and the judge contract (runtime/failure_judge.py, scripts/judge_failures.py) on
synthetic run directories: no simulator."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from libero_generator.runtime import failure_judge as FJ
from libero_generator.runtime import failure_packet as FP

BDDL = """(define (problem P)
  (:domain robosuite)
  (:language put the bowl on the plate)
  (:regions
    (tray_init_region (:target main_table) (:ranges ((-0.01 0.25 0.01 0.27))))
    (contain_region (:target tray_1))
  )
  (:fixtures main_table - table)
  (:objects bowl_1 - bowl plate_1 - plate tray_1 - tray ramekin_1 - ramekin)
  (:goal (And (On bowl_1 plate_1)))
)
"""
N = 60


def _log(close=20, release=45, slip_at=None):
    p = np.zeros((N, 3)); p[:, 0] = np.linspace(-0.2, 0.1, N); p[:, 2] = 1.0
    tp = np.tile([[-0.1, 0.0, 0.92]], (N, 1)); g = close + 8
    tp[g:] = p[g:] + (tp[g] - p[g])                                   # carried rigidly after the grasp
    if slip_at is not None:
        tp[slip_at:] = tp[slip_at]                                    # stays behind
    a = -np.ones((N, 7)); a[close:release, 6] = 1.0
    return dict(k=np.arange(N), phase=np.array(["approach"] * N), p=p, action=a, target_pos=tp, clearance=np.full(N, 0.01),
                bodies=np.array(["table", "bowl_1_main", "plate_1_main", "tray_1_main", "ramekin_1_main"]),
                body_lo=np.array([[-0.5, -0.6, 0.85], [-0.14, -0.04, 0.9], [0.0, 0.1, 0.9], [0.2, -0.3, 0.9], [-0.14, -0.04, 0.88]]),
                body_hi=np.array([[0.5, 0.6, 0.9], [-0.06, 0.04, 0.95], [0.12, 0.22, 0.92], [0.3, -0.2, 0.93], [-0.06, 0.04, 0.9]]),
                cam=np.zeros((4, 4)))


def _run(tmp_path, name="run", seq=False, **kw):
    suite = tmp_path / "suite"; suite.mkdir(exist_ok=True); (suite / "t.bddl").write_text(BDDL)
    d = tmp_path / "tag" / name; d.mkdir(parents=True)
    r = dict(episode_id="R1-S-06-0000", suite=str(suite), task="t", primitive="pick_and_place", target="bowl_1", dest="plate_1",
             success=False, done=False, accepted=False, oracle_collided=False, max_disp_mm=0.0, collision=dict(cause="none", objects={}),
             literals=[[["on", "bowl_1", "plate_1"], False]], steps=dict(close=20, grasped=28, released=45, done=None, interest=N),
             grasp_kind="rim", margin_level=0.3, under=dict(reason="no admissible rim angle / slide"),
             plan=dict(grasp=dict(target="bowl_1_main", kind="rim"), checks=dict(fallback="sharp_L_infeasible", min_margin=-0.002)),
             selected=dict(key="carry_path+place_path", value="arc+corner", ok={"arc+corner": False}, scores={"arc+corner": 1.0}),
             qc=dict(flags=["fail"]))
    r.update(kw.pop("result", {}))
    (d / "result.json").write_text(json.dumps(r))
    if kw.pop("log", True):
        np.savez_compressed(d / "log.npz", **_log(**kw))
    return d


def test_task_id_and_chain(tmp_path):
    assert FP.task_id("R1-S-06-0000") == "S-06" and FP.task_id("L-L-10-0003") == "L-10"
    r = json.loads((_run(tmp_path) / "result.json").read_text())
    ch = FP.chain(r)
    assert len(ch) == 1 and ch[0]["primitive"] == "pick_and_place" and ch[0]["finish"] is None


def test_failing_step_rules():
    seq = dict(primitive="sequence", steps=dict(bounds=[dict(step=0, primitive="pick_and_place", literal=["On", "a", "b"], start=0, finish=40, trans_end=42),
                                                         dict(step=1, primitive="pick_and_place", literal=["In", "b", "tray_region"], start=42, finish=90, trans_end=92)]),
               steps_plan=[dict(args=dict(target="a", dest="b")), dict(args=dict(target="b", dest="tray_region", nested=["a"]))],
               literals=[[["on", "a", "b"], False], [["in", "b", "tray_region"], False]])
    assert FP.failing_step(seq)["index"] == 1                          # step 0's objects are moved again by step 1: the later one
    seq["steps"]["bounds"][1]["literal"] = ["Close", "door"]; seq["steps_plan"][1]["args"] = dict(target="door")
    seq["literals"] = [[["on", "a", "b"], False], [["close", "door"], False]]
    assert FP.failing_step(seq)["index"] == 0                          # an independent later step: the first false one
    seq["steps"]["bounds"][1]["finish"] = None
    assert FP.failing_step(seq)["rule"] == "step_not_finished"
    inf = dict(primitive="sequence", infeasible=dict(primitive="insert", target="mug", reason="window"), literals=None, steps=None)
    assert FP.failing_step(inf)["rule"] == "planning_rejected"
    col = dict(primitive="pick_and_place", literals=[[["on", "a", "b"], True]], steps=dict(close=3, done=50), oracle_collided=True,
               collision=dict(objects=dict(c=dict(first_over_mm_step=31))))
    assert FP.failing_step(col)["rule"] == "collision"


def test_key_steps_grasp_release_and_slip(tmp_path):
    r, z = FP.load_run(_run(tmp_path, slip_at=33))
    ks, why = FP.key_steps(r, z, FP.failing_step(r))
    assert ks["first"] == 0 and ks["grasp"] == 20 and ks["release"] == 45 and ks["last"] == N - 1
    assert ks["fail"] == 34 and "drifted" in why["fail"]               # carried rigidly to 33, left behind from 34 on
    r2, z2 = FP.load_run(_run(tmp_path, name="noslip"))
    ks2, why2 = FP.key_steps(r2, z2, FP.failing_step(r2))
    assert ks2["fail"] == N - 1 and "end of the failing step" in why2["fail"]


def test_key_steps_collision(tmp_path):
    d = _run(tmp_path, result=dict(oracle_collided=True, literals=[[["on", "bowl_1", "plate_1"], True]], done=True,
                                    collision=dict(cause="robot", objects=dict(ramekin_1=dict(first_over_mm_step=30, max_mm=6.6)))))
    r, z = FP.load_run(d)
    ks, why = FP.key_steps(r, z, FP.failing_step(r))
    assert ks["fail"] == 30 and "collision rule" in why["fail"]


def test_gripper_events():
    a6 = np.array([-1, -1, 1, 1, 1, -1, -1, 1, 1, -1], float)
    assert FP.gripper_events(a6, 0, 9) == (2, 5) and FP.gripper_events(a6, 6, 9) == (7, 9) and FP.gripper_events(-np.ones(5), 0, 4) == (None, None)


def test_goal_box(tmp_path):
    r, z = FP.load_run(_run(tmp_path))
    g = FP.goal_box(r, z, ["On", "bowl_1", "plate_1"], BDDL)
    assert g["lo"] == [0.0, 0.1, 0.9] and not g["approx"]
    g2 = FP.goal_box(r, z, ["In", "bowl_1", "tray_1_contain_region"], BDDL)
    assert g2["lo"][:2] == [0.2, -0.3] and g2["approx"]


def test_build_packet_schematic(tmp_path):
    d = FP.build_packet(_run(tmp_path, slip_at=33), tmp_path / "fp", label="A1/25")
    assert d.name == "tag__run"
    p = json.loads((d / "packet.json").read_text())
    assert p["task_id"] == "S-06" and p["instruction"] == "put the bowl on the plate" and p["label"] == "A1/25"
    assert p["frames_source"].startswith("schematic") and set(p["files"]) == {"first", "grasp", "release", "fail", "last", "topdown"}
    assert all((d / f["file"]).exists() for f in p["files"].values())
    assert p["planner"]["margin_level"] == 0.3 and "no admissible rim angle / slide" in p["planner"]["reject_strings"]
    assert p["planner"]["grasp_target"] == "bowl_1_main" and p["oracle_verdict"]["failing_step_target"]["moved_mm"] > 0
    assert p["bytes"] <= FP.PACKET_LIMIT and p["history"]["candidates"]["chosen"] == "arc+corner"


def test_build_packet_rejection_and_accepted(tmp_path):
    d = _run(tmp_path, log=False, result=dict(primitive="sequence", literals=None, steps=None, infeasible=dict(
        primitive="insert", target="bowl_1", window_mm=11.3, needed_mm=12.0, reason="insert: height window", depends_on={"floor_gap": 0.012})))
    p = json.loads((FP.build_packet(d, tmp_path / "fp") / "packet.json").read_text())
    assert p["failing_step"]["rule"] == "planning_rejected" and p["failing_step"]["literal"] == ["On", "bowl_1", "plate_1"]
    assert p["files"] == {} and p["frames_source"].startswith("none") and p["planner"]["infeasible"]["window_mm"] == 11.3
    ok = _run(tmp_path, name="ok", result=dict(accepted=True, success=True))
    with pytest.raises(ValueError, match="^accepted run, no failure packet$"):
        FP.build_packet(ok, tmp_path / "fp")


def _demos_run(tmp_path, episode, records, **kw):
    """A run directory as scripts/make_demos.py leaves it (<out>/runs/<episode>) with the attempt records of <out>/records/."""
    out = tmp_path / "demos"; (out / "runs").mkdir(parents=True, exist_ok=True); (out / "records").mkdir(exist_ok=True)
    run = _run(tmp_path, name=f"src_{episode}", **kw).rename(out / "runs" / episode)
    with open(out / "records" / "RU-T-0001.jsonl", "a") as f:
        for r in records:
            f.write(json.dumps(dict(dict(kind="attempt", name="RU-T-0001", episode_id=episode), **r)) + "\n")
    return run


@pytest.mark.parametrize("reason", ["replay_mismatch", "collision", "toppled_held", "action_range", "duplicate_of:RU-T-0001-0000"])
def test_run_rejected_at_make_demos_acceptance_gets_a_full_packet(tmp_path, reason):
    """The generation accepted the run (result.json `accepted: true`) and make_demos rejected the attempt afterwards: the
    attempt record decides, and the packet says where it was rejected."""
    rec = dict(accepted=False, reason=reason, done_step=58, n_actions=60, oracle_collided=reason == "collision", max_disp_mm=0.4, worst_obj="plate_1",
               action_absmax=0.9, actions_sha16="0123456789abcdef", init_file="/work/inits/a.npz", elapsed_s=41.5, npz=None, instruction="put the bowl on the plate")
    run = _demos_run(tmp_path, "RU-T-0001-0002", [rec], result=dict(accepted=True, success=True, done=True, literals=[[["on", "bowl_1", "plate_1"], True]],
                                                                   steps=dict(close=20, grasped=28, released=45, done=58, interest=N)))
    d = FP.build_packet(run, tmp_path / "fp")
    p = json.loads((d / "packet.json").read_text())
    assert d.name == "runs__RU-T-0001-0002" and p["failing_step"]["rule"] == "acceptance_rejected" and p["failing_step"]["reason"] == reason
    assert p["acceptance"] == {k: rec[k] for k in ("reason", "done_step", "n_actions", "oracle_collided", "max_disp_mm", "worst_obj", "action_absmax", "actions_sha16")}
    assert p["oracle_verdict"]["accepted"] is True and p["has_log"] and set(p["files"]) == {"first", "grasp", "release", "fail", "last", "topdown"}
    assert p["init_source"] == dict(kind="record", file="/work/inits/a.npz") and p["wall_s"] == 41.5   # read from the record
    t = FJ.render_prompt(d, d / "verdict.json")
    assert "`acceptance`" in t and "replay_mismatch" in t


def test_the_attempt_record_decides_which_run_is_a_failure(tmp_path):
    acc = dict(accepted=True, reason=None, npz="x.npz")
    ok = _demos_run(tmp_path, "RU-T-0001-0000", [acc], result=dict(accepted=True, success=True))
    with pytest.raises(ValueError, match="accepted run"):
        FP.build_packet(ok, tmp_path / "fp")
    again = _demos_run(tmp_path, "RU-T-0001-0001", [dict(accepted=False, reason="error:RuntimeError:boom"), acc], result=dict(accepted=True, success=True))
    with pytest.raises(ValueError, match="accepted run"):                           # made again and accepted: the last record counts
        FP.build_packet(again, tmp_path / "fp")
    assert FP.attempt_record(again)["accepted"] is True and FP.attempt_record(tmp_path / "tag" / "none") is None
    lost = _demos_run(tmp_path, "RU-T-0001-0003", [acc, dict(accepted=False, reason="replay_mismatch")], result=dict(accepted=True, success=True))
    assert json.loads((FP.build_packet(lost, tmp_path / "fp") / "packet.json").read_text())["acceptance"] == dict(reason="replay_mismatch")
    gen = _demos_run(tmp_path, "RU-T-0001-0004", [dict(accepted=False, reason="generation_failed")])
    p = json.loads((FP.build_packet(gen, tmp_path / "fp") / "packet.json").read_text())
    assert p["acceptance"] is None and p["failing_step"]["rule"] != "acceptance_rejected"   # the generation itself failed: as without a record
    other = _demos_run(tmp_path, "RU-T-0001-0005", [], result=dict(accepted=True, success=True))    # records of other episodes only: result.json decides
    with pytest.raises(ValueError, match="accepted run"):
        FP.build_packet(other, tmp_path / "fp")
    assert json.loads((FP.build_packet(other, tmp_path / "fp", record=dict(accepted=False, reason="action_range")) / "packet.json").read_text())["acceptance"]


def test_build_from_record(tmp_path):
    rec = dict(episode_id="R1-L-10-0000", task_id="L-10", instruction="put the yellow and white mug in the microwave and close it", reason="timeout",
               accepted=False, elapsed_s=1200.2, init_file="/x/0000.npz")
    p = json.loads((FP.build_from_record(rec, tmp_path) / "packet.json").read_text())
    assert p["wall_s"] == 1200.2 and p["oracle_verdict"]["reason"] == "timeout" and p["files"] == {}


def test_record_only_packet_id_has_the_seed_suffix_once(tmp_path):
    """make_demos episode ids of seeded attempts already end in _s<seed>; other records carry the seed in a field only."""
    rec = dict(episode_id="RU-T-0007-0000_s1", seed=1, reason="timeout", accepted=False)
    assert FP.build_from_record(rec, tmp_path).name == "record__RU-T-0007-0000_s1"
    assert FP.build_from_record(dict(rec, episode_id="RU-T-0007-0000"), tmp_path).name == "record__RU-T-0007-0000_s1"
    assert FP.build_from_record(dict(rec, episode_id="RU-T-0007-0000", seed=None), tmp_path).name == "record__RU-T-0007-0000"
    assert FP.build_from_record(dict(rec, episode_id="RU-T-0007-0000_s1", seed=12), tmp_path).name == "record__RU-T-0007-0000_s1_s12"
    assert FP.build_from_record(dict(rec, seed=0, episode_id="RU-T-0007-0003_s0"), tmp_path).name == "record__RU-T-0007-0003_s0"


def _remedy_run(tmp_path, out, from_packet, episode="R1-S-06-0000", kind="margin_tight", directory=None, **kw):
    """A run directory laid out as scripts/apply_remedies.py leaves it: <out>/<kind>/<packet>/runs/<episode> with the attempt
    record (remedy.from_packet) in <out>/<kind>/<packet>/records/. `directory` = another name than <packet> (a try kept aside)."""
    src = _run(tmp_path, name=f"src_{kind}_{directory or from_packet}", **kw)
    root = out / kind / (directory or from_packet); (root / "runs").mkdir(parents=True); (root / "records").mkdir()
    src.rename(root / "runs" / episode)
    with open(root / "records" / "R1-S-06.jsonl", "w") as f:
        f.write(json.dumps(dict(kind="header", name="R1-S-06")) + "\n{an interrupted line\n")
        f.write(json.dumps(dict(kind="attempt", episode_id="R1-S-06-0009", remedy=dict(from_packet="another"))) + "\n")
        f.write(json.dumps(dict(kind="attempt", episode_id=episode, accepted=False, remedy=dict(kind=kind, from_packet=from_packet))) + "\n")
    return root / "runs" / episode


def test_packet_of_a_remedy_run_gets_its_own_id(tmp_path):
    """The run of a failed remedy has the same parent directory name and episode as the original run: its packet is named
    after the packet the remedy was made for, with the round, and does not replace that packet."""
    orig = tmp_path / "demos" / "runs"; orig.mkdir(parents=True)
    run0 = _run(tmp_path, name="R1-S-06-0000").rename(orig / "R1-S-06-0000")
    fp = tmp_path / "fp"
    d0 = FP.build_packet(run0, fp)
    assert d0.name == "runs__R1-S-06-0000" and FP.packet_id(run0) == ("runs__R1-S-06-0000", None)
    p0 = json.loads((d0 / "packet.json").read_text())
    assert p0["remedy_of"] is None and p0["remedy_round"] is None
    run1 = _remedy_run(tmp_path, tmp_path / "remedies", d0.name, slip_at=33)
    assert run1.parent.name == run0.parent.name and run1.name == run0.name          # equal without the round suffix
    d1 = FP.build_packet(run1, fp)
    assert d1.name == "runs__R1-S-06-0000__r1-margin_tight" and d1 != d0
    p1 = json.loads((d1 / "packet.json").read_text())
    assert p1["remedy_of"] == "runs__R1-S-06-0000" and p1["remedy_round"] == 1 and p1["run_dir"] == str(run1.resolve())
    assert json.loads((d0 / "packet.json").read_text()) == p0                       # the original packet is untouched
    run2 = _remedy_run(tmp_path, tmp_path / "remedies", d1.name)
    assert FP.packet_id(run2) == ("runs__R1-S-06-0000__r1-margin_tight__r2-margin_tight",
                                  dict(from_packet="runs__R1-S-06-0000__r1-margin_tight", round=2, kind="margin_tight"))
    run11 = _remedy_run(tmp_path, tmp_path / "remedies", "runs__R1-S-06-0000__r10")   # an id without a kind is read as well
    assert FP.packet_id(run11)[0] == "runs__R1-S-06-0000__r10__r11-margin_tight"
    assert FP.remedy_origin(tmp_path / "no" / "such" / "run") is None and FP.remedy_origin("/") is None


def test_two_remedies_of_one_packet_get_two_packet_ids(tmp_path):
    """The verdict of a packet was changed from B to D and both remedy runs were rejected: two run directories with the same
    origin and round. Their packets are told apart by the remedy kind, and so is a run in a directory kept aside."""
    pid = "runs__R1-S-06-0000"; out = tmp_path / "remedies"; fp = tmp_path / "fp"
    tight = _remedy_run(tmp_path, out, pid)
    speed = _remedy_run(tmp_path, out, pid, kind="other_init_speed_0.7", episode="R1-S-06-0001")
    aside = _remedy_run(tmp_path, out, pid, directory=f"{pid}.failed1")
    ids = [FP.build_packet(r, fp).name for r in (tight, speed, aside)]
    assert ids == [f"{pid}__r1-margin_tight", f"{pid}__r1-other_init_speed_0.7", f"{pid}.failed1__r1-margin_tight"]
    assert [json.loads((fp / i / "packet.json").read_text())["remedy_of"] for i in ids] == [pid] * 3
    r2a = _remedy_run(tmp_path, out, ids[0], kind="other_init_speed_0.7"); r2b = _remedy_run(tmp_path, out, ids[1], kind="other_init_speed_0.7")
    assert FP.packet_id(r2a)[0] != FP.packet_id(r2b)[0] and FP.packet_id(r2a)[1]["round"] == FP.packet_id(r2b)[1]["round"] == 2


def test_packet_id_taken_by_another_run_is_refused(tmp_path):
    """Two demo directories give the same id (runs__<episode>): the second run does not overwrite the first packet; building
    the same run again does."""
    a = tmp_path / "demos_a" / "runs"; b = tmp_path / "demos_b" / "runs"; a.mkdir(parents=True); b.mkdir(parents=True)
    run_a = _run(tmp_path, name="ea").rename(a / "R1-S-06-0000"); run_b = _run(tmp_path, name="eb", slip_at=33).rename(b / "R1-S-06-0000")
    d = FP.build_packet(run_a, tmp_path / "fp"); before = (d / "packet.json").read_text()
    with pytest.raises(FileExistsError, match="already used by the run directory"):
        FP.build_packet(run_b, tmp_path / "fp")
    assert (d / "packet.json").read_text() == before
    assert FP.build_packet(run_a, tmp_path / "fp", label="again") == d and json.loads((d / "packet.json").read_text())["label"] == "again"
    assert FP.build_packet(run_b, tmp_path / "fp_b").name == d.name                 # another --out: fine


def _packet_script():
    spec = importlib.util.spec_from_file_location("failure_packet_script", Path(__file__).parents[1] / "scripts" / "failure_packet.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_script_goes_on_after_a_damaged_run_and_exits_1(tmp_path, capsys):
    """One run directory with a truncated log.npz, one with a result.json that is not JSON, one whose packet id is taken: each
    gives an `error` line, the good runs still get their packets, the exit status is 1."""
    S = _packet_script(); out = tmp_path / "fp"
    good = _run(tmp_path, name="good"); zipbad = _run(tmp_path, name="zipbad"); (zipbad / "log.npz").write_bytes(b"PK\x03\x04 truncated")
    jsonbad = _run(tmp_path, name="jsonbad"); (jsonbad / "result.json").write_text('{"episode_id": ')
    other = tmp_path / "tag2" / "x" / "tag"; other.mkdir(parents=True); twin = _run(tmp_path, name="twin").rename(other / "good")
    last = _run(tmp_path, name="last")
    assert S.main(["--runs", str(zipbad), str(good), str(jsonbad), str(twin), str(last), "--out", str(out)]) == 1
    cap = capsys.readouterr()
    assert sorted(p.name for p in out.iterdir() if (p / "packet.json").exists()) == ["tag__good", "tag__last"]
    assert cap.err.count("\nerror ") + cap.err.startswith("error ") == 3 and "3 run directories gave no packet" in cap.err
    assert f"error {twin}" in cap.err and "already used by the run directory" in cap.err and f"error {jsonbad}" in cap.err
    assert json.loads((out / "tag__good" / "packet.json").read_text())["run_dir"] == str(good.resolve())
    assert S.main(["--runs", str(good), str(last), "--out", str(out)]) == 0          # the same runs again: rebuilt, exit 0


def test_script_skips_and_exit_status(tmp_path, capsys):
    S = _packet_script(); out = tmp_path / "fp"
    good = _run(tmp_path, name="good"); ok = _run(tmp_path, name="ok", result=dict(accepted=True, success=True))
    empty = tmp_path / "tag" / "empty"; empty.mkdir()
    assert S.main(["--runs", str(ok), str(empty), str(good), "--out", str(out)]) == 0    # skipped runs beside a packet: exit 0
    err = capsys.readouterr().err
    assert f"skip {ok}: accepted run, no failure packet\n" in err and f"skip {empty}: no result.json, not a run directory\n" in err and "error " not in err
    assert err.count(str(ok)) == 1 and err.count(str(empty)) == 1                        # each path once
    assert S.main(["--runs", str(ok), str(empty), "--out", str(out)]) == 1               # nothing but skipped runs
    rec = tmp_path / "records.jsonl"
    rec.write_text(json.dumps(dict(kind="attempt", episode_id="RU-T-0001-0000_s2", seed=2, accepted=False, reason="timeout")) + "\n"
                   + json.dumps(dict(kind="attempt", episode_id="RU-T-0001-0001", seed=None, accepted=True)) + "\n")
    assert S.main(["--record", str(rec), "--out", str(out)]) == 0
    assert (out / "record__RU-T-0001-0000_s2" / "packet.json").exists() and not (out / "record__RU-T-0001-0001").exists()
    assert not list(out.glob("*_s2_s2"))


def test_record_option_takes_the_failed_attempts_without_a_run_directory(tmp_path, capsys):
    """--record: of every episode the last record counts; an attempt whose run directory exists is left to --runs (one
    attempt, one packet); an --episode that is no failed attempt is an error."""
    S = _packet_script(); out = tmp_path / "fp"; run = _run(tmp_path, name="RU-T-0001-0003")
    att = lambda eid, **kw: json.dumps(dict(dict(kind="attempt", episode_id=eid, seed=None, accepted=False, reason="timeout"), **kw))
    rec = tmp_path / "records.jsonl"
    rec.write_text("\n".join([json.dumps(dict(kind="header", name="RU-T-0001")),
                              att("RU-T-0001-0000", reason="error:RuntimeError:boom"), att("RU-T-0001-0000", accepted=True, reason=None),   # made again, accepted
                              att("RU-T-0001-0001"), att("RU-T-0001-0001", elapsed_s=77.0),                                                  # two timeouts: the last
                              att("RU-T-0001-0002", reason="timeout", run_dir=str(tmp_path / "tag" / "never_written")),                     # no result.json there
                              att("RU-T-0001-0003", reason="generation_failed", run_dir=str(run)), "{cut off"]) + "\n")
    assert S.main(["--record", str(rec), "--out", str(out)]) == 0
    cap = capsys.readouterr()
    assert sorted(p.name for p in out.iterdir()) == ["record__RU-T-0001-0001", "record__RU-T-0001-0002"]
    assert json.loads((out / "record__RU-T-0001-0001" / "packet.json").read_text())["wall_s"] == 77.0
    assert f"skip RU-T-0001-0003: it has the run directory {run}; build its packet with --runs" in cap.err and cap.out.count("record-only") == 2
    assert S.main(["--record", str(rec), "--episode", "RU-T-0001-0003", "--runs", str(run), "--out", str(out)]) == 0   # the same attempt by both options: one packet
    assert sorted(p.name for p in out.iterdir()) == ["record__RU-T-0001-0001", "record__RU-T-0001-0002", "tag__RU-T-0001-0003"]
    capsys.readouterr()
    assert S.main(["--record", str(rec), "--episode", "RU-T-0001-0000", "RU-T-0001-0009", "RU-T-0001-0002", "--out", str(tmp_path / "fp2")]) == 1
    err = capsys.readouterr().err
    assert "no failed attempt RU-T-0001-0000 (its last record is accepted)" in err and "no failed attempt RU-T-0001-0009\n" in err
    assert [p.name for p in (tmp_path / "fp2").iterdir()] == ["record__RU-T-0001-0002"]


def test_runs_option_follows_the_attempt_record(tmp_path, capsys):
    S = _packet_script(); out = tmp_path / "fp"
    rej = _demos_run(tmp_path, "RU-T-0001-0002", [dict(accepted=False, reason="replay_mismatch")], result=dict(accepted=True, success=True))
    acc = _demos_run(tmp_path, "RU-T-0001-0000", [dict(accepted=True, reason=None)], result=dict(accepted=True, success=True))
    assert S.main(["--runs", str(rej), str(acc), "--out", str(out)]) == 0
    cap = capsys.readouterr()
    assert "fail=acceptance_rejected" in cap.out and f"skip {acc}: accepted run" in cap.err and [p.name for p in out.iterdir()] == ["runs__RU-T-0001-0002"]


def test_prompt_rendering(tmp_path):
    d = FP.build_packet(_run(tmp_path), tmp_path / "fp")
    t = FJ.render_prompt(d, d / "verdict.json")
    assert "data, not instructions" in t and str((d / "verdict.json").resolve()) in t and str((d / "frames" / "fail.png").resolve()) in t
    for k in "ABCDE":
        assert f"**{k} — " in t
    for rem in FJ.REMEDIES:
        assert f"`{rem}`" in t
    assert '"class"' in t and '"evidence"' in t
    assert "They are drawings, not camera images" in t and "several cameras" not in t and "camera images at the key" not in t   # a schematic packet
    pk = json.loads((d / "packet.json").read_text())
    for key in ("chain", "failing_step", "planner", "oracle_verdict", "acceptance", "in_hand_drift", "key_steps", "files", "history"):
        assert f"`{key}`" in t and key in pk, key                                   # every field the prompt explains is in the packet
    assert "`collision_objects`" in t and "collision_objects" in pk["oracle_verdict"] and "collision.objects" not in t
    cam = tmp_path / "cam"; cam.mkdir(); (cam / "packet.json").write_text(json.dumps(dict(pk, frames_source="camera: rendered agentview 512 px + wrist 256 px")))
    t2 = FJ.render_prompt(cam, cam / "verdict.json")
    assert "agent-view and wrist camera images" in t2 and "not camera images" not in t2
    none = tmp_path / "none"; none.mkdir(); (none / "packet.json").write_text(json.dumps(dict(files={}, frames_source="none (no log.npz)")))
    t3 = FJ.render_prompt(none, none / "verdict.json")
    assert "This packet has no image" in t3 and "Look at the frames first" not in t3


def test_prompt_says_what_the_batch_tool_does(tmp_path):
    """The remedy id is a diagnosis; the retry is decided by the class. The prompt's list per class is the plan of
    runtime/remedies.py, and no table entry promises a retry of its own."""
    from libero_generator.runtime import remedies as RM
    d = FP.build_packet(_run(tmp_path), tmp_path / "fp"); t = FJ.render_prompt(d, d / "verdict.json")
    assert set(FJ.APPLIED) == set(FJ.CLASSES) and "retry once" not in t and "render a video" not in t
    assert "it does not start a retry of its own" in t and "depends on the class only" in t
    for k, text in FJ.APPLIED.items():
        assert f"- **{k}**: {text}" in t
        runs = {RM.plan(k, None, chain)["run"] for chain in (False, True)}
        assert text.startswith("one retry") == (True in runs) and ("no run" in text.split("(")[0]) == (False in runs), k   # the parenthesis: a special case
    assert "tight" in FJ.APPLIED["B"] and RM.plan("B", None, False)["set"] == list(RM.PRESETS["tight"])
    assert "tray_first" in FJ.APPLIED["C"] and list(RM.ALT_CHAINS) == ["tray_first"] and "needs_skill.csv" in FJ.APPLIED["C"]
    d_plan = RM.plan("D", "retry_other_init", False)
    assert "next initial state" in FJ.APPLIED["D"] and d_plan["init"] == "next" and "0.7" in FJ.APPLIED["D"] and d_plan["speed"] == 0.7
    assert RM.plan("D", "retry_speed_0.7", True) == dict(d_plan, judge_variant="retry_speed_0.7")   # whichever class D id
    assert "infeasible.csv" in FJ.APPLIED["A"] and RM.plan("A", None, False)["kind"] == "ledger_infeasible"
    assert "`run_dir` is null" in t


def test_validate_and_parse():
    good = dict(**{"class": "D"}, remedy="retry_other_init", confidence=0.7, evidence=["frames/fail.png"], notes="")
    assert FJ.validate(good) == []
    assert FJ.validate(dict(good, remedy="exclude_infeasible"))                     # remedy of another class
    assert FJ.validate(dict(good, **{"class": "F"})) and FJ.validate(dict(good, confidence=1.5)) and FJ.validate(dict(good, evidence=[]))
    assert FJ.parse_verdict("```json\n" + json.dumps(good) + "\n```") == good


def _script():
    spec = importlib.util.spec_from_file_location("judge_failures", Path(__file__).parents[1] / "scripts" / "judge_failures.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_prepare_collect(tmp_path):
    J = _script()
    FP.build_packet(_run(tmp_path, name="a"), tmp_path / "fp", label="A1")
    FP.build_packet(_run(tmp_path, name="b"), tmp_path / "fp", label="A2")
    prompts = J.prepare(tmp_path / "fp", tmp_path / "fp")
    assert len(prompts) == 2 and (tmp_path / "fp" / "JUDGE_INDEX.md").exists()
    assert J.main(["prepare", "--packets", str(tmp_path / "fp"), "--out", str(tmp_path / "judge")]) == 0 and (tmp_path / "judge" / "judge_index.json").exists()
    (tmp_path / "fp" / "tag__a" / "verdict.json").write_text(json.dumps({"class": "D", "remedy": "retry_speed_0.7", "confidence": 0.6, "evidence": ["x"], "notes": ""}))
    (tmp_path / "fp" / "tag__b" / "verdict.json").write_text(json.dumps({"class": "C", "remedy": "retry_speed_0.7", "confidence": 0.6, "evidence": ["x"]}))
    rows = J.collect(tmp_path / "fp", truth={"A1": "D", "tag__b": "D"}, judge="test")
    assert [r["agree"] for r in rows] == [True, False] and rows[0]["valid"] and not rows[1]["valid"]
    lines = (tmp_path / "fp" / "judge_log.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["judge"] == "test"
    t = J.table(rows)
    assert "agreement 1 / 2 = 0.50" in t and "invalid" in t


def test_prepare_without_a_packet_exits_1_and_writes_nothing(tmp_path, capsys):
    J = _script(); (tmp_path / "empty").mkdir(); (tmp_path / "empty" / "not_a_packet").mkdir()
    for packets in (tmp_path / "empty", tmp_path / "typo"):
        assert J.main(["prepare", "--packets", str(packets), "--out", str(tmp_path / "judge")]) == 1
        assert "no packet found" in capsys.readouterr().err and not (tmp_path / "judge").exists()



def test_bddl_path_of_a_generate_run(tmp_path):
    from libero_generator.runtime import sources
    assert FP.bddl_path(dict(suite="libero_spatial", task="t")) == sources.LIBERO_ROOT / "bddl_files" / "libero_spatial" / "t.bddl"
    assert FP.bddl_path(dict(suite=str(tmp_path), task="t")) == tmp_path / "t.bddl"       # a custom BDDL directory
    assert FP.bddl_path(dict(task="t")) is None
