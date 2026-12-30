"""dataset_qc: one test at each limit of each check (just below / just above, in the unit of the rule), the values no rule can
judge (NaN, inf, non-unit quaternions), the identity of a finding, the end of an episode, and the stability probe with a
replayer whose single replays can be made to fail. Synthetic npz files in tmp_path; no simulator."""
import hashlib, importlib, json
from pathlib import Path

import numpy as np, pandas as pd, pytest

import dataset_qc as Q
from dataset_qc import __main__ as cli, episode as ep
from dataset_qc.findings import VERDICTS, apply_decisions, excluded, frame

S = importlib.import_module("dataset_qc.replay.stability")
NAMES = ("mug_1", "plate_1", "bowl_1")            # goal (On mug_1 plate_1): mug_1 and plate_1 are named by the task, bowl_1 is not
GREEN, BEIGE, BLUE = (0, 90, 0), (190, 180, 160), (100, 150, 230)


def _ep(T=60, names=NAMES):
    """arrays of a clean episode: the hand moves 5 mm per step along x, unit quaternions, nothing else moves"""
    st = np.zeros((T, 8), np.float32); st[:, 0] = 0.005 * np.arange(T); st[:, 6] = 0.04
    A = np.zeros((T, 7), np.float32); A[:, 0] = 0.5; A[:, 6] = -1
    O = np.zeros((T, len(names), 3), np.float32); O[:, :, 2] = 0.9
    oq = np.tile(np.array([0, 0, 0, 1], np.float32), (T, len(names), 1))
    img = np.zeros((T, 128, 128, 3), np.uint8); img[:] = GREEN                            # neither wall nor sky
    return dict(state=st, action=A, eef_quat=np.tile(np.array([0, 0, 0, 1], np.float32), (T, 1)), object_pos=O, object_quat=oq,
                object_names=np.array(list(names), dtype=str), front=img)


def _hold(X, a, b):
    """frames a .. b - 1 show the same hand pose (b - a - 1 still steps); the motion goes on from frame b"""
    x = X["state"][:, 0].astype(np.float64).copy(); T = len(x)
    x[a:b] = x[a]; x[b:] = x[a] + 0.005 * np.arange(1, T - b + 1)
    X["state"][:, 0] = x
    return X


def _save(path, X, done=None, drop=(), **meta):
    m = dict(instruction="put the mug on the plate", goal=["(On mug_1 plate_1)"], targets=[], obj_of_interest=[])
    if done is not None: m["release"] = dict(extended=True, done_step=done)
    m.update(meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(m)), **{k: v for k, v in X.items() if k not in drop})


def _scan(tmp_path, X, done=None, drop=(), **meta):
    """scan one episode: (set of (check, verdict), findings table)"""
    _save(tmp_path / "npz" / "e.npz", X, done, drop, **meta)
    F = cli.scan(tmp_path, tmp_path / "f.csv")
    assert not F.duplicated(["demo_id", "check"]).any()                                    # (demo_id, check) identifies a finding
    return {(r.check, r.verdict) for r in F.itertuples()}, F


def _val(F, check):
    return F.loc[F.check == check, "value"].item()


# ---------------------------------------------------------------- registry, documentation

def test_registry_matches_the_scan():
    assert set(cli.SCAN_CHECKS) == {c for c in Q.REGISTRY if c.startswith("ep.")} and "replay.stability" not in cli.SCAN_CHECKS
    assert {"ep.nonfinite", "ep.tail_disp", "ep.tail_disp_other"} <= set(cli.SCAN_CHECKS)
    for c in Q.REGISTRY.values():
        mod, _, fn = c.impl.split(" / ")[0].rpartition(".")
        target = importlib.import_module(c.impl) if c.id == "replay.stability" else importlib.import_module(mod)
        assert c.id == "replay.stability" or hasattr(target, fn), c.id
    assert hasattr(importlib.import_module(Q.get("replay.stability").impl), "probe")


# ---------------------------------------------------------------- still runs

@pytest.mark.parametrize("frames, flagged", [(10, False), (11, True)])
def test_still_run_limit_is_ten_steps(tmp_path, frames, flagged):
    got, F = _scan(tmp_path, _hold(_ep(), 20, 20 + frames))                                 # k equal frames = k - 1 still steps, before done
    assert got == ({("ep.still_v2", "fail")} if flagged else set())
    if flagged: assert _val(F, "ep.still_v2") == 10 and F.limit.item() == 10


@pytest.mark.parametrize("mm, deg, flagged", [(0.9, 0.0, True), (1.1, 0.0, False), (0.0, 0.4, True), (0.0, 0.6, False), (0.9, 0.4, True), (0.9, 0.6, False), (1.1, 0.4, False)])
def test_still_step_limits_one_mm_and_half_a_degree(tmp_path, mm, deg, flagged):
    """a step is still only when the hand moves < 1 mm AND turns < 0.5 deg; state is in metres, the quaternion is x, y, z, w"""
    X = _ep(); a, b = 20, 34                                                                # 13 slow steps between frames 20 and 33
    x = X["state"][:, 0].astype(np.float64).copy(); x[a:b] = x[a] + mm / 1000 * np.arange(b - a); x[b:] = x[b - 1] + 0.005 * np.arange(1, 60 - b + 1)
    X["state"][:, 0] = x
    ang = np.zeros(60); ang[a:b] = np.radians(deg) * np.arange(b - a); ang[b:] = ang[b - 1]
    X["eef_quat"] = np.stack([np.zeros(60), np.zeros(60), np.sin(ang / 2), np.cos(ang / 2)], 1)   # float64: half a degree needs the digits
    m = ep.still_mask(X["state"], X["eef_quat"])
    assert ep.max_run(m) == (13 if flagged else 0)
    got, F = _scan(tmp_path, X)
    assert got == ({("ep.still_v2", "fail")} if flagged else set())
    assert ep.turn_deg(X["eef_quat"])[a:b - 1] == pytest.approx(deg, abs=1e-6)              # degrees, not radians
    assert ep.turn_deg(-X["eef_quat"][a:a + 2] * [[1], [-1]]) == pytest.approx(deg, abs=1e-6)   # q and -q are the same rotation


@pytest.mark.parametrize("frames, flagged", [(10, False), (11, True)])
def test_still_tail_limit_is_ten_steps(tmp_path, frames, flagged):
    got, F = _scan(tmp_path, _hold(_ep(T=80), 50, 50 + frames), done=40)                    # in the release tail, not at its end
    assert got == ({("ep.still_tail", "review")} if flagged else set())
    if flagged: assert _val(F, "ep.still_tail") == 10 and "after done 40" in F.detail.item() and "not observed" not in F.detail.item()


def test_still_run_at_the_end_of_an_episode(tmp_path):
    """ten equal frames at the end are nine observed still steps plus the step of the last action, which no frame shows: ten
    stalled actions. They are flagged as ep.still_tail (in an episode cut at done the unseen step is the one that reaches done; it
    counts as before done but is not observed, so it cannot make the run a fail), with or without a tail."""
    X = _hold(_ep(), 50, 60)                                                                # cut at done, frames 50 .. 59 equal
    assert ep.still_tail(X["state"], X["eef_quat"], 60) == dict(max_all=9, span=None, length=0, before=0, after=0, unseen=0)
    assert ep.still_tail(X["state"], X["eef_quat"], 60, open_end=True) == dict(max_all=9, span=(50, 60), length=10, before=10, after=0, unseen=1)
    assert ep.still_tail(X["state"], X["eef_quat"], 40, open_end=True) == dict(max_all=9, span=(50, 60), length=10, before=0, after=10, unseen=1)
    got, F = _scan(tmp_path / "a", X)
    assert got == {("ep.still_tail", "review")} and _val(F, "ep.still_tail") == 10
    assert "steps [50, 60) ends at done 60: 10 before" in F.detail.item() and "not observed" in F.detail.item() and "episode 9" in F.detail.item()
    assert _scan(tmp_path / "b", _hold(_ep(), 51, 60))[0] == set()                          # nine equal frames: nine steps with the unseen one
    got, F = _scan(tmp_path / "c", _hold(_ep(), 49, 60))                                    # eleven equal frames: ten observed steps before done
    assert got == {("ep.still_v2", "fail")} and _val(F, "ep.still_v2") == 10                # the fail stands alone, no second row for the unseen step
    got, F = _scan(tmp_path / "d", _hold(_ep(), 50, 60), done=40)                           # the same ten frames at the end of a release tail
    assert got == {("ep.still_tail", "review")} and _val(F, "ep.still_tail") == 10 and "after done 40" in F.detail.item() and "not observed" in F.detail.item()
    assert _scan(tmp_path / "e", _hold(_ep(), 51, 60), done=40)[0] == set()
    got, F = _scan(tmp_path / "f", _hold(_hold(_ep(T=80), 20, 32), 71, 80))                  # an early fail and nine equal frames at the end
    assert got == {("ep.still_v2", "fail")}
    got, F = _scan(tmp_path / "g", _hold(_hold(_ep(T=80), 20, 32), 70, 80))                  # an early fail and ten equal frames at the end: both
    assert got == {("ep.still_v2", "fail"), ("ep.still_tail", "review")} and _val(F, "ep.still_v2") == 11 and _val(F, "ep.still_tail") == 10
    X = _ep(); X["state"][:, 0] = 0.0                                                       # the hand never moves: one run, one row
    got, F = _scan(tmp_path / "h", X)
    assert got == {("ep.still_v2", "fail")} and _val(F, "ep.still_v2") == 59


# frames a .. b - 1 equal = still steps a .. b - 2. Done D: steps t < D are before done.
@pytest.mark.parametrize("kind, a, b, want, value, detail", [
    # extended by the release tail: T = 80, done = 40, frame 40 is stored, so step 39 (the step that reaches done) is observed
    ("extended", 30, 41, "fail", 10, "max run before done"),                     # steps 30 .. 39: ten, the last ends exactly at done
    ("extended", 31, 41, None, None, None),                                      # steps 31 .. 39: nine before done, none after
    ("extended", 31, 42, "review", 10, "steps [31, 41) crosses done 40: 9 before, 1 from done on"),   # nine before done and the first tail step
    ("extended", 30, 42, "fail", 10, "max run before done"),                     # ten before done and one after: the fail owns the run
    ("extended", 22, 46, "fail", 18, "max run before done"),                     # 18 before done and 5 after: one row, not two
    ("extended", 31, 55, "review", 23, "steps [31, 54) crosses done 40: 9 before, 14 from done on"),   # nine before done, a long wait after
    ("extended", 40, 51, "review", 10, "steps [40, 50) after done 40"),           # starts with the first tail step
    ("extended", 40, 50, None, None, None),                                      # nine tail steps
    # cut at done: T = 60 = done, frame 60 is not stored, so step 59 is not observed
    ("cut", 49, 60, "fail", 10, "max run before done"),                          # steps 49 .. 58 observed: ten
    ("cut", 50, 60, "review", 10, "steps [50, 60) ends at done 60: 10 before"),  # nine observed and the unseen step 59
    ("cut", 51, 60, None, None, None),                                           # eight observed and the unseen step
    ("cut", 48, 59, "fail", 10, "max run before done"),                          # ten observed, then the hand moves into done
    ("cut", 49, 59, None, None, None),                                           # nine observed, then the hand moves
])
def test_still_run_at_the_done_boundary(tmp_path, kind, a, b, want, value, detail):
    """every still run of >= 10 steps gets exactly one row: ep.still_v2 (fail) when >= 10 of its observed steps are before done,
    else ep.still_tail (review); the boundary is the same for an episode cut at done and one extended by the release tail"""
    X = _hold(_ep(T=80 if kind == "extended" else 60), a, b)
    got, F = _scan(tmp_path, X, done=40 if kind == "extended" else None)
    if want is None:
        assert got == set(); return
    check = "ep.still_v2" if want == "fail" else "ep.still_tail"
    assert got == {(check, want)} and _val(F, check) == value and detail in F.detail.item()
    assert (cli.main(["scan", str(tmp_path), str(tmp_path / "g.csv"), "--strict"]) == 3) == (want == "fail")


def test_two_still_runs_one_row_each(tmp_path):
    """a run the fail rule owns does not hide a later run of the tail, and is not reported a second time by the review"""
    X = _hold(_hold(_ep(T=80), 25, 45), 55, 70)                                             # steps 25 .. 43 (15 before done 40) and 55 .. 68 in the tail
    got, F = _scan(tmp_path, X, done=40)
    assert got == {("ep.still_v2", "fail"), ("ep.still_tail", "review")} and _val(F, "ep.still_v2") == 15 and _val(F, "ep.still_tail") == 14
    assert "steps [55, 69) after done 40" in F.loc[F.check == "ep.still_tail", "detail"].item()
    X = _hold(_hold(_ep(T=100), 45, 56), 60, 75)                                            # two runs in the tail: 10 steps, then 14
    got, F = _scan(tmp_path / "tail", X, done=40)
    assert got == {("ep.still_tail", "review")} and _val(F, "ep.still_tail") == 14 and "steps [60, 74) after done 40" in F.detail.item()   # the longest


# ---------------------------------------------------------------- lead wait

@pytest.mark.parametrize("k, cmd, flagged", [(1, 0.0, False), (2, 0.0, True), (3, 0.9e-3, True), (3, 1.1e-3, False)])
def test_lead_wait_limit_is_two_steps_of_a_zero_arm_command(tmp_path, k, cmd, flagged):
    X = _ep(); X["action"][:k, :6] = 0; X["action"][:k, 4] = -cmd                           # any arm axis, either sign; the gripper column does not count
    assert ep.lead_wait(X["action"]) == (k if cmd < 1e-3 else 0)
    got, F = _scan(tmp_path, X)
    assert got == ({("ep.lead_wait", "fail")} if flagged else set())
    if flagged: assert _val(F, "ep.lead_wait") == k


# ---------------------------------------------------------------- objects after and before done

@pytest.mark.parametrize("mm, flagged", [(19.0, False), (21.0, True)])
def test_fall_limit_is_twenty_mm(tmp_path, mm, flagged):
    X = _ep(); X["object_pos"][53:, 0, 2] -= mm / 1000                                      # the target drops after done = 50
    got, F = _scan(tmp_path, X, done=50)
    assert (("ep.fall", "fail") in got) == flagged and ("ep.tail_disp", "review") in got    # more than 10 mm either way
    if flagged: assert _val(F, "ep.fall") == pytest.approx(mm, abs=0.1) and F.loc[F.check == "ep.fall", "limit"].item() == 20.0


def test_fall_counts_targets_after_done_only(tmp_path):
    X = _ep(); X["object_pos"][53:, 2, 2] -= 0.05                                           # an object the task does not name falls: not ep.fall
    assert _scan(tmp_path / "a", X, done=50)[0] == {("ep.tail_disp_other", "fail")}
    X = _ep(); X["object_pos"][53:, 0, 2] += 0.05                                           # the target rises: not a fall
    assert _scan(tmp_path / "b", X, done=50)[0] == {("ep.tail_disp", "review")}
    X = _ep(); X["object_pos"][30:, 0, 2] -= 0.05                                           # the target is put down before done
    assert _scan(tmp_path / "c", X, done=50)[0] == set()
    X = _ep(); X["object_pos"][53:, 1, 2] -= 0.05                                           # the plate is named but is not the target (first argument)
    assert _scan(tmp_path / "d", X, done=50)[0] == {("ep.tail_disp", "review")}
    assert _scan(tmp_path / "e", X, done=50, targets=["plate_1"])[0] == {("ep.tail_disp", "review"), ("ep.fall", "fail")}


@pytest.mark.parametrize("obj, mm, want", [("plate_1", 9.5, set()), ("plate_1", 10.5, {("ep.tail_disp", "review")}), ("mug_1", 10.5, {("ep.tail_disp", "review")}),
                                           ("bowl_1", 0.9, set()), ("bowl_1", 1.1, {("ep.tail_disp_other", "fail")})])
def test_tail_disp_limits_ten_mm_named_one_mm_other(tmp_path, obj, mm, want):
    X = _ep(); X["object_pos"][53:, NAMES.index(obj), 0] += mm / 1000
    got, F = _scan(tmp_path, X, done=50)
    assert got == want
    if want: assert F.value.item() == pytest.approx(mm, abs=0.05) and F.limit.item() == (10.0 if obj != "bowl_1" else 1.0) and obj in F.detail.item()


def test_displacement_is_the_l1_distance_in_mm(tmp_path):
    X = _ep(); X["object_pos"][53:, 2, 0] += 0.0006; X["object_pos"][53:, 2, 1] -= 0.0006     # 0.6 mm on two axes: 1.2 mm L1, 0.85 mm L2
    got, F = _scan(tmp_path / "a", X, done=50)
    assert got == {("ep.tail_disp_other", "fail")} and F.value.item() == pytest.approx(1.2, abs=0.02)
    X = _ep(); X["object_pos"][20:, 2, 0] += 0.0006; X["object_pos"][20:, 2, 2] += 0.0006     # the same before done
    got, F = _scan(tmp_path / "b", X)
    assert got == {("ep.prefix_disp", "fail")} and F.value.item() == pytest.approx(1.2, abs=0.02)
    X = _ep(); X["object_pos"][53:56, 2, 0] += 0.002                                         # moved and back: the maximum counts, not the end
    assert _scan(tmp_path / "c", X, done=50)[0] == {("ep.tail_disp_other", "fail")}


@pytest.mark.parametrize("mm, flagged", [(0.9, False), (1.1, True)])
def test_prefix_disp_limit_is_one_mm(tmp_path, mm, flagged):
    X = _ep(); X["object_pos"][20:, 2, 0] += mm / 1000
    got, F = _scan(tmp_path / "a", X)
    assert got == ({("ep.prefix_disp", "fail")} if flagged else set())
    X = _ep(); X["object_pos"][20:, 1, 0] += 0.05                                           # a named object may be moved before done
    assert _scan(tmp_path / "b", X)[0] == set()


# ---------------------------------------------------------------- gripper

def _stick(rise_mm=20.0, hand_mm=20.0, at=10, finger=0.04, hold=0):
    """close for 10 steps, optionally hold (0), open; `at` steps after the open the object and the hand are `rise` mm higher"""
    X = _ep(names=("can_1",)); r0 = 10 + hold
    X["action"][:10, 6] = 1; X["action"][10:r0, 6] = 0; X["action"][r0:, 6] = -1
    X["state"][:, 6] = finger; X["state"][r0 + at:, 2] = hand_mm / 1000; X["object_pos"][r0 + at:, 0, 2] += rise_mm / 1000
    return X, r0


@pytest.mark.parametrize("kw, flagged", [(dict(rise_mm=9, hand_mm=9), True), (dict(rise_mm=7, hand_mm=9), False), (dict(rise_mm=9, hand_mm=7), False),
                                         (dict(finger=0.031), True), (dict(finger=0.029), False), (dict(at=29), True), (dict(at=30), False),
                                         (dict(hold=5), True), (dict(hold=5, at=30), False)])
def test_gripper_stick_limits(tmp_path, kw, flagged):
    """8 mm rise of the object and of the hand, within 30 steps of the open command, fingers open more than 30 mm"""
    X, r0 = _stick(**kw)
    hits = ep.gripper_stick(X["action"], X["state"], X["object_pos"], ["can_1"])
    assert bool(hits) == flagged
    if flagged: assert hits == [f"can_1+{kw.get('rise_mm', 20):.0f}mm@{r0}"]                # millimetres, and the step of the open command
    got, F = _scan(tmp_path, X, goal=["(On can_1 table_region)"])
    assert (("ep.gripper_stick", "fail") in got) == flagged


def test_gripper_stick_needs_a_close_before_the_open():
    X, _ = _stick(); X["action"][:, 6] = -1                                                # open all the time: no release
    assert ep.gripper_stick(X["action"], X["state"], X["object_pos"], ["can_1"]) == []
    X, _ = _stick(); X["action"][:10, 6] = 0                                               # hold, then open: nothing was closed
    assert ep.gripper_stick(X["action"], X["state"], X["object_pos"], ["can_1"]) == []


@pytest.mark.parametrize("length, moved_mm, flagged", [(8, 0.0, True), (9, 0.0, False), (8, 4.0, True), (8, 6.0, False)])
def test_air_close_limits_eight_steps_and_five_mm(tmp_path, length, moved_mm, flagged):
    X = _ep(); X["action"][5:5 + length, 6] = 1; X["object_pos"][7:, 0, 1] += moved_mm / 1000
    assert ep.air_closes(X["action"][:, 6], X["object_pos"]) == ([(5, 5 + length)] if flagged else [])
    got, F = _scan(tmp_path, X)
    assert (("ep.air_close", "review") in got) == flagged
    if flagged: assert json.loads(F.loc[F.check == "ep.air_close", "detail"].item()) == [[5, 5 + length]]


@pytest.mark.parametrize("instruction, verdict", [("pick up the book and place it in the back compartment of the caddy", "keep"),
                                                  ("put the book into the caddy", "keep"),
                                                  ("take the book out of the caddy and put it in the basket", "review"),
                                                  ("put the notebook in the caddy", "review"), ("put the mug on the plate", "review")])
def test_air_close_is_kept_only_for_a_book_into_a_caddy(tmp_path, instruction, verdict):
    X = _ep(); X["action"][5:9, 6] = 1
    got, F = _scan(tmp_path, X, instruction=instruction)
    assert got == {("ep.air_close", verdict)} and ("pre-shape" in F.detail.item()) == (verdict == "keep")


def test_close_phase_without_objects(tmp_path):
    X = _ep(names=()); X["action"][5:9, 6] = 1                                             # nothing to move: still a clack, not a crash
    assert ep.close_phases(X["action"][:, 6], X["object_pos"]) == [(5, 9, 0.0)]
    assert _scan(tmp_path, X, goal=[])[0] == {("ep.air_close", "review")}


# ---------------------------------------------------------------- images

@pytest.mark.parametrize("rows, flagged", [(91, False), (92, True)])
def test_front_blank_limit(tmp_path, rows, flagged):
    """wall colour in more than 95 % of the upper 96 rows of the upright image = the last 96 rows as stored (91 / 96 = 0.948)"""
    X = _ep(); X["front"][0, 128 - rows:] = BEIGE
    assert ep.front_blank(X["front"][0]) == pytest.approx(rows / 96)
    got, F = _scan(tmp_path, X)
    assert got == ({("ep.front_blank", "fail")} if flagged else set())
    X = _ep(); X["front"][1:] = BEIGE                                                       # only frame 0 is judged
    assert _scan(tmp_path / "later", X)[0] == set()


@pytest.mark.parametrize("rows, flagged", [(19, False), (20, True)])
def test_sky_limit(tmp_path, rows, flagged):
    """blue in more than 30 % of the stored top half (64 rows; 19 / 64 = 0.297)"""
    X = _ep(); X["front"][0, :rows] = BLUE
    assert ep.sky_fraction(X["front"][0]) == (pytest.approx(rows / 64), 0.0)
    assert _scan(tmp_path, X)[0] == ({("ep.sky", "review")} if flagged else set())


# ---------------------------------------------------------------- values no rule can judge

def _poison(key, value, where=slice(10, 40)):
    X = _ep()
    X[key] = X[key].copy(); X[key][where] = value
    return X


@pytest.mark.parametrize("key", ["state", "action", "object_pos", "eef_quat", "object_quat"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_fail(tmp_path, key, value):
    got, F = _scan(tmp_path, _poison(key, value))
    assert got == {("ep.nonfinite", "fail")} and excluded(F) == {"e"}                       # one row, and no other check pretends to have run
    assert F.value.item() == 30 and f"{key}: non-finite values in 30 of 60 frames (first frame 10)" in F.detail.item()
    assert cli.main(["scan", str(tmp_path), str(tmp_path / "g.csv")]) == 0                  # a flag does not change the status ...
    assert cli.main(["scan", str(tmp_path), str(tmp_path / "g.csv"), "--strict"]) == 3      # ... unless asked


def test_nonfinite_single_value_and_summary(tmp_path, capsys):
    X = _ep(); X["object_pos"][59, 2, 1] = np.nan                                           # one value in the last frame
    got, F = _scan(tmp_path, X)
    assert got == {("ep.nonfinite", "fail")} and F.value.item() == 1 and "first frame 59" in F.detail.item()
    out = capsys.readouterr().out
    assert "ep.nonfinite           1  (fail: 1)" in out and "ep.still_v2            0  [not run on 1" in out


def test_zero_quaternion_does_not_switch_the_still_rule_off(tmp_path):
    X = _ep(); X["state"][:, 0] = 0.0                                                       # a motionless hand: 59 still steps
    assert _scan(tmp_path / "ok", X)[0] == {("ep.still_v2", "fail")}
    X["eef_quat"] = np.zeros((60, 4), np.float32)                                          # all-zero quaternions must not read as "turning"
    got, F = _scan(tmp_path / "zero", X)
    assert got == {("ep.nonfinite", "fail")} and "eef_quat: quaternion norm not 1 in 60 of 60 frames (first frame 0, norm 0)" in F.detail.item()
    X = _ep(); X["object_quat"][30:, 1] = 0                                                 # one object, from frame 30 on
    got, F = _scan(tmp_path / "obj", X)
    assert got == {("ep.nonfinite", "fail")} and "object_quat: quaternion norm not 1 in 30 of 60 frames (first frame 30" in F.detail.item()


@pytest.mark.parametrize("scale, flagged", [(1.0005, False), (0.9995, False), (1.002, True), (0.998, True), (0.5, True)])
def test_quaternion_norm_tolerance(tmp_path, scale, flagged):
    X = _ep(); X["eef_quat"] = X["eef_quat"].astype(np.float64) * scale
    assert _scan(tmp_path, X)[0] == ({("ep.nonfinite", "fail")} if flagged else set())
    n, what = ep.bad_values(X["state"], X["eef_quat"], X["action"], X["object_pos"])
    assert (n, bool(what)) == ((60, True) if flagged else (0, False))


def test_object_quat_is_optional_but_must_fit(tmp_path):
    assert _scan(tmp_path / "none", _ep(), drop=("object_quat",))[0] == set()
    X = _ep(); X["object_quat"] = X["object_quat"][:, :2]
    got, F = _scan(tmp_path / "shape", X)
    assert got == {("scan.error", "review")} and "object_quat has shape (60, 2, 4)" in F.detail.item()


# ---------------------------------------------------------------- the identity of a finding, decisions

def test_keep_on_the_review_row_does_not_clear_the_fail_row(tmp_path):
    X = _ep(); X["object_pos"][53:, 1, 0] += 0.05; X["object_pos"][53:, 2, 0] += 0.002         # the plate 50 mm (review) and the bowl 2 mm (fail)
    got, F = _scan(tmp_path, X, done=50)
    assert got == {("ep.tail_disp", "review"), ("ep.tail_disp_other", "fail")} and excluded(F) == {"e"}
    F = pd.read_csv(tmp_path / "f.csv")                                                     # as a user reads it
    keep = pd.DataFrame([dict(demo_id="e", check="ep.tail_disp", verdict="keep", note="the plate gives way, seen", decided_by="reviewer")])
    G = apply_decisions(F, keep)
    assert excluded(G) == {"e"}                                                             # the bowl's fail stands
    assert G.set_index("check").verdict.to_dict() == {"ep.tail_disp": "keep", "ep.tail_disp_other": "fail"}
    assert G.set_index("check").decided_by.to_dict() == {"ep.tail_disp": "reviewer", "ep.tail_disp_other": "rule"}
    both = pd.concat([keep, pd.DataFrame([dict(demo_id="e", check="ep.tail_disp_other", verdict="keep", note="2 mm, seen", decided_by="reviewer")])])
    assert excluded(apply_decisions(F, both)) == set()                                      # only a decision that names the fail clears it


def test_decisions_are_validated():
    F = frame([dict(demo_id="d1", check="ep.fall", verdict="fail"), dict(demo_id="d2", check="ep.air_close", verdict="review")])
    for bad in ("", "kept", "Fail", np.nan):                                                # an empty cell must not blank a fail
        with pytest.raises(ValueError, match="verdict"):
            apply_decisions(F, pd.DataFrame([dict(demo_id="d1", check="ep.fall", verdict=bad, note="looked at it")]))
    with pytest.raises(ValueError, match="column"):
        apply_decisions(F, pd.DataFrame([dict(demo_id="d1", check="ep.fall", note="no verdict column")]))
    for v in VERDICTS:
        G = apply_decisions(F, pd.DataFrame([dict(demo_id="d1", check="ep.fall", verdict=v)]))
        assert G.loc[G.demo_id == "d1", "verdict"].item() == v and (excluded(G) == {"d1"}) == (v in ("fail", "exclude"))
    old = frame([dict(demo_id="d1", check="ep.tail_disp", verdict="fail"), dict(demo_id="d1", check="ep.tail_disp", verdict="review")])
    with pytest.raises(ValueError, match="more than one row"):                              # two rows of one key: a decision could not tell them apart
        apply_decisions(old, pd.DataFrame([dict(demo_id="d1", check="ep.tail_disp", verdict="keep")]))
    assert excluded(F) == {"d1"} and excluded(frame([dict(demo_id="d3", check="x", verdict="exclude"), dict(demo_id="d4", check="x", verdict="keep")])) == {"d3"}


# ---------------------------------------------------------------- meta, directories, exit status

def test_meta_object_fields_as_strings_or_of_a_wrong_type(tmp_path):
    def fell(**meta):
        X = _ep(); X["object_pos"][53:, 0, 2] -= 0.05
        return _scan(tmp_path / str(len(list(tmp_path.glob("*")))), X, done=50, **meta)
    want = {("ep.fall", "fail"), ("ep.tail_disp", "review")}
    assert fell()[0] == want and fell(goal="(On mug_1 plate_1)")[0] == want                 # one string = a list of one
    assert fell(goal=[], targets="mug_1")[0] == want and fell(goal=None, targets=[], obj_of_interest="mug_1")[0] == {("ep.tail_disp", "review")}
    for meta in (dict(goal={"On": ["mug_1", "plate_1"]}), dict(targets=3), dict(obj_of_interest=["mug_1", 7])):
        got, F = fell(**meta)
        assert got == {("scan.error", "review")} and "unexpected meta type: " + next(iter(meta)) in F.detail.item()


def test_scan_exit_status_and_directories(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    for d in (tmp_path / "empty", tmp_path / "missing"):
        with pytest.raises(SystemExit) as e:
            cli.main(["scan", str(d), str(tmp_path / "f.csv")])
        assert e.value.code == 2 and "no npz files" in capsys.readouterr().err
    _save(tmp_path / "all" / "task_a" / "npz" / "a.npz", _ep()); _save(tmp_path / "all" / "task_b" / "b.npz", _ep())
    with pytest.raises(SystemExit) as e:                                                    # the parent of two demos directories
        cli.main(["scan", str(tmp_path / "all"), str(tmp_path / "f.csv")])
    assert e.value.code == 2 and "scan each of them: task_a, task_b" in capsys.readouterr().err
    out = tmp_path / "new" / "dir" / "f.csv"                                                # the parent of the table is created before the scan
    assert cli.main(["scan", str(tmp_path / "all" / "task_a"), str(out)]) == 0 and list(pd.read_csv(out).columns) == list(frame([]).columns)
    assert cli.main(["scan", str(tmp_path / "all" / "task_a"), str(out), "--strict"]) == 0  # nothing failed
    (tmp_path / "file").write_text("x")
    with pytest.raises(SystemExit) as e:                                                    # a table that cannot be written: before any work
        cli.main(["scan", str(tmp_path / "all" / "task_a"), str(tmp_path / "file" / "f.csv")])
    assert e.value.code == 2 and "cannot write" in capsys.readouterr().err
    (tmp_path / "all" / "task_a" / "npz" / "bad.npz").write_bytes(b"x")
    _save(tmp_path / "all" / "task_a" / "npz" / "nan.npz", _poison("state", np.nan))
    assert cli.main(["scan", str(tmp_path / "all" / "task_a"), str(out), "--strict"]) == 1  # an unreadable file comes first
    G = pd.read_csv(out)
    assert set(G.check) == {"scan.error", "ep.nonfinite"} and (G.verdict == "fail").any()   # both rows are there: status 1, not 3
    (tmp_path / "all" / "task_a" / "npz" / "bad.npz").unlink()
    assert cli.main(["scan", str(tmp_path / "all" / "task_a"), str(out), "--strict"]) == 3  # every npz checked, one fail
    assert cli.main(["scan", str(tmp_path / "all" / "task_a"), str(out)]) == 0              # without --strict a fail does not change the status
    X = _ep(); X["object_pos"][53:, 1, 0] += 0.05                                           # the plate moves 50 mm after done: a review row
    _save(tmp_path / "rev" / "npz" / "r.npz", X, done=50)
    assert cli.main(["scan", str(tmp_path / "rev"), str(out), "--strict"]) == 0 and set(pd.read_csv(out).verdict) == {"review"}   # a review is not a fail
    with pytest.raises(SystemExit) as e:                                                    # a layer that does not exist is not an empty catalog
        cli.main(["catalog", "L3"])
    assert e.value.code == 2 and cli.main(["catalog", "L2"]) == 0 and "replay.stability" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["scan", str(tmp_path / "all" / "task_a")])                                 # no findings path
    assert e.value.code == 2


# ---------------------------------------------------------------- stability probe

class _Scripted:
    """stands in for the Replayer: replay k (0 = the reference, then sigma by sigma, rep by rep) reaches the goal at `done`
    unless `change[k]` overrides the result; the initial states are kept"""
    def __init__(self, done, change=None): self.done = done; self.change = change or {}; self.inits = []

    def replay(self, bddl, init, fixtures, actions, through_done=True, record=False):
        k = len(self.inits); self.inits.append(np.array(init))
        return dict(dict(done_step=self.done, done_final=True, oracle_collided=False, max_disp_mm=0.1), **self.change.get(k, {}))


def _probe_npz(tmp_path, name="a", T=60, done=None, sha=True, bddl_name="task.bddl"):
    bddl = tmp_path / bddl_name; bddl.write_text("(define (problem t))")
    meta = dict(bddl=str(bddl)); p = tmp_path / "demos" / "npz" / f"{name}.npz"
    if sha: meta["bddl_sha256"] = hashlib.sha256(bddl.read_bytes()).hexdigest()
    X = dict(_ep(T), init_state=np.linspace(1.0, 2.0, 12), fixture_names=np.array(["cabinet_1"], dtype=str), fixture_pos=np.zeros((1, 3)), fixture_quat=np.zeros((1, 4)))
    _save(p, X, done, **meta)
    return p


@pytest.mark.parametrize("change, verdict, by", [
    ({}, "stable", {"1e-09": [2, 2], "1e-06": [2, 2]}),
    ({1: dict(done_step=59)}, "fragile", {"1e-09": [1, 2], "1e-06": [2, 2]}),               # one replay at the smallest level misses the step
    ({2: dict(oracle_collided=True)}, "fragile", {"1e-09": [1, 2], "1e-06": [2, 2]}),          # ... or collides
    ({3: dict(done_step=59), 4: dict(done_step=59)}, "stable", {"1e-09": [2, 2], "1e-06": [0, 2]}),   # the larger level is information only
    ({0: dict(done_step=59)}, "fragile", {"1e-09": [2, 2], "1e-06": [2, 2]}),               # the reference itself
])
def test_stability_verdict_from_single_replays(tmp_path, capsys, change, verdict, by):
    p = _probe_npz(tmp_path); rep = _Scripted(60, change)
    r = S.probe(rep, p)
    assert S.verdict(r) == verdict and r["by_sigma"] == by and r["n"] == 4 and r["n_ok"] == sum(o for o, _ in by.values()) and r["ref_ok"] == (0 not in change)
    assert [(x["sigma"], x["k"]) for x in r["runs"]] == [(0.0, 0), (1e-9, 0), (1e-9, 1), (1e-6, 0), (1e-6, 1)]
    assert S.main([str(p)], rep=_Scripted(60, change)) == (0 if verdict == "stable" else 1)
    out = capsys.readouterr().out
    assert ("a stable" if verdict == "stable" else "a FRAGILE") in out and ("reference FAIL" in out) == (0 in change)


def test_stability_goal_must_hold_after_a_tail(tmp_path):
    p = _probe_npz(tmp_path, T=60, done=40)                                                 # 20 steps after done
    assert S.verdict(S.probe(_Scripted(40), p)) == "stable"
    assert S.verdict(S.probe(_Scripted(40, {1: dict(done_final=False)}), p)) == "fragile"
    assert S.verdict(S.probe(_Scripted(60), p)) == "fragile"                               # the stored done step is compared, not the length


def test_stability_perturbs_the_initial_state(tmp_path):
    p = _probe_npz(tmp_path); rep = _Scripted(60); S.probe(rep, p); init0 = np.linspace(1.0, 2.0, 12); I = rep.inits
    assert len(I) == 5 and np.array_equal(I[0], init0)                                      # the reference is the stored state
    for k, sigma in ((1, 1e-9), (2, 1e-9), (3, 1e-6), (4, 1e-6)):
        dlt = I[k] - init0
        assert dlt[0] == 0 and np.all(dlt[1:] != 0)                                         # the time entry stays, every other entry moves
        assert 0.3 * sigma < np.abs(dlt[1:]).std() < 3 * sigma and np.abs(dlt).max() < 6 * sigma
    assert not np.array_equal(I[1], I[2]) and not np.array_equal(I[3], I[4])                # two replays of a level differ
    rep2 = _Scripted(60); S.probe(rep2, p)
    assert all(np.array_equal(a, b) for a, b in zip(I, rep2.inits))                         # and the probe is repeatable


def test_stability_without_a_perturbed_replay_is_not_stable(tmp_path, capsys, monkeypatch):
    p = _probe_npz(tmp_path); rep = _Scripted(60)
    for kw in (dict(sigmas=()), dict(reps=0), dict(sigmas=(), reps=0)):
        r = S.probe(rep, p, **kw)
        assert r["stable"] is None and r["not_run"] is True and r["n"] == 0 and S.verdict(r) == "not_run"
    for bad in ((0.0,), (1e-9, 0), (-1e-9,), (float("nan"),), (float("inf"),)):
        with pytest.raises(ValueError, match="sigmas"):
            S.probe(rep, p, sigmas=bad)
    assert S.verdict(dict(stable=True)) == "not_run" and S.verdict(dict(stable=True, n=0)) == "not_run" and S.verdict(dict(stable=True, n=4)) == "stable"
    assert S.verdict(dict(stable=False, n=4)) == "fragile" and S.verdict(dict(stable=True, n=4, error="x")) == "error" and S.verdict({}) == "error"
    calls = len(rep.inits)
    for args in (["--sigmas", ""], ["--sigmas", "0"], ["--sigmas", "1e-9,0"], ["--sigmas", "abc"], ["--sigmas", "-1e-9"], ["--reps", "0"], ["--reps", "-2"], ["--reps", "x"],
                 ["--bddl", str(tmp_path / "missing.bddl")]):
        with pytest.raises(SystemExit) as e:
            S.main([str(p)] + args, rep=rep)
        assert e.value.code == 2, args
    assert len(rep.inits) == calls                                                          # refused before any replay
    assert S.main([str(p), "--sigmas", "1e-9", "--reps", "4"], rep=rep) == 0 and len(rep.inits) == calls + 5 and "sigma 1e-09: 4/4" in capsys.readouterr().out
    log = tmp_path / "log.jsonl"                                                            # a probe that ran no perturbed replay: reported, status 1, not reused
    monkeypatch.setattr(S, "probe", lambda *a, **k: dict(ref_ok=True, n=0, by_sigma={}, stable=None, not_run=True))
    assert S.main([str(p), "--log", str(log)], rep=rep) == 1
    out = capsys.readouterr().out
    assert "a not_run  reference ok  no perturbed replay ran" in out and "0 stable, 0 fragile, 0 with an error, 1 not_run" in out
    assert S.main([str(p), "--log", str(log)], rep=rep) == 1 and "from the log" not in capsys.readouterr().out and len(log.read_text().splitlines()) == 2


def test_stability_log_is_not_reused_for_a_changed_npz(tmp_path, capsys):
    p = _probe_npz(tmp_path); log = tmp_path / "log.jsonl"; rep = _Scripted(60); args = [str(p), "--log", str(log)]
    assert S.main(args, rep=rep) == 0 and len(rep.inits) == 5
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["npz_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and rec["npz"] == str(p)
    assert S.main(args, rep=rep) == 0 and len(rep.inits) == 5 and "(from the log)" in capsys.readouterr().out
    _probe_npz(tmp_path, T=50)                                                              # the same name, another episode (done 50)
    assert S.main(args, rep=rep) == 1 and len(rep.inits) == 10
    out = capsys.readouterr().out
    assert "a FRAGILE" in out and "from the log" not in out
    assert S.main(args, rep=rep) == 1 and len(rep.inits) == 10 and "(from the log)" in capsys.readouterr().out   # the new verdict is the logged one
    old = dict(episode_id="a", npz=str(p), stable=True, n=4, ref_ok=True, by_sigma={})        # a record without the hash is not trusted
    log2 = tmp_path / "old.jsonl"; log2.write_text(json.dumps(old) + "\n")
    assert S.main([str(p), "--log", str(log2)], rep=rep) == 1 and len(rep.inits) == 15
    q = tmp_path / "other" / "a.npz"; q.parent.mkdir(); q.write_bytes(_probe_npz(tmp_path, T=60).read_bytes())   # the same episode id elsewhere
    assert S.main([str(q), "--log", str(log)], rep=rep) == 0 and len(rep.inits) == 20        # the log holds the T = 50 file under this id


def test_decisions_that_match_no_finding(tmp_path):
    F = frame([dict(demo_id="e", check="ep.lead_wait", verdict="fail", value=3)])
    ok = apply_decisions(F, pd.DataFrame([dict(demo_id="e ", check=" ep.lead_wait", verdict="keep")]))   # white space around the ids
    assert excluded(ok) == set() and len(ok) == 1
    for demo, check, v in (("e", "ep.leadwait", "keep"), ("f", "ep.lead_wait", "keep"), ("e", "ep.fall", "review"), ("e", "ep.fall", "pass"), ("e", "ep.fall", "flag")):
        with pytest.raises(ValueError, match="match no finding.*" + check):                 # the fail it was meant for would stay without a word
            apply_decisions(F, pd.DataFrame([dict(demo_id=demo, check=check, verdict=v)]))
    G = apply_decisions(F, pd.DataFrame([dict(demo_id="e ", check="by eye", verdict="exclude"), dict(demo_id="g", check="by eye", verdict="fail")]))
    assert excluded(G) == {"e", "g"} and len(G) == 3                                         # an exclusion needs no finding; the id is the stripped one
    with pytest.raises(ValueError, match="match no finding"):                               # one bad decision refuses the table, nothing is half applied
        apply_decisions(F, pd.DataFrame([dict(demo_id="e", check="ep.lead_wait", verdict="keep"), dict(demo_id="e", check="ep.x", verdict="keep")]))
    f = tmp_path / "f.csv"; frame([dict(demo_id="e", check="ep.lead_wait", layer="L1 filter", value=3, limit=2, verdict="fail", decided_by="rule")]).to_csv(f, index=False)
    import warnings
    with warnings.catch_warnings():                                                         # a table read back from CSV has an all-empty (float) detail column
        warnings.simplefilter("error")
        H = apply_decisions(pd.read_csv(f), pd.DataFrame([dict(demo_id="e", check="ep.lead_wait", verdict="keep", note="seen")]))
    assert H.detail.item() == "seen" and H.verdict.item() == "keep"


def test_stability_arguments_are_checked_before_any_replay(tmp_path, capsys, monkeypatch):
    p = _probe_npz(tmp_path); rep = _Scripted(60)
    assert S.main([str(tmp_path / "nothing")], rep=rep) == 2 and "no such file or directory" in capsys.readouterr().err
    assert S.main([str(p), str(tmp_path / "nothing.npz")], rep=rep) == 2 and rep.inits == []   # one mistyped path refuses the call
    (tmp_path / "file").write_text("x")
    assert S.main([str(p), "--log", str(tmp_path / "file" / "log.jsonl")], rep=rep) == 2 and "cannot write the log" in capsys.readouterr().err
    assert S.main([str(p), "--log", str(tmp_path)], rep=rep) == 2 and rep.inits == []        # a directory is no log
    log = tmp_path / "new" / "dir" / "log.jsonl"                                             # a missing directory is created
    assert S.main([str(p), "--log", str(log)], rep=rep) == 0 and len(log.read_text().splitlines()) == 1 and len(rep.inits) == 5
    monkeypatch.chdir(p.parent)                                                             # one file, three spellings: one episode, one record
    assert S.main([p.name, str(p), str(p.parent / ".." / "npz" / p.name), "--log", str(log)], rep=rep) == 0 and len(rep.inits) == 5
    assert "1 episodes: 1 stable" in capsys.readouterr().out and json.loads(log.read_text().splitlines()[0])["npz"] == str(p.resolve())
    assert S.main([p.name], rep=rep) == 0 and len(rep.inits) == 10 and [q.name for q in S.episodes([p.name, str(p)])] == [p.name]


def test_stability_noise_differs_between_any_two_levels(tmp_path):
    p = _probe_npz(tmp_path); init0 = np.linspace(1.0, 2.0, 12)
    rep = _Scripted(60); S.probe(rep, p, sigmas=(2e-9, 5e-9), reps=1)                       # two levels of one decade
    d2, d5 = rep.inits[1] - init0, rep.inits[2] - init0
    assert abs(np.corrcoef(d2[1:], d5[1:])[0, 1]) < 0.95                                    # not one vector scaled by 2.5
    rep = _Scripted(60); r = S.probe(rep, p, sigmas=(10.0, 1e-9), reps=2)                   # a level >= 1 has a seed like any other
    assert len(rep.inits) == 5 and r["by_sigma"] == {"1e-09": [2, 2], "10": [2, 2]}
    rep2 = _Scripted(60); S.probe(rep2, p, sigmas=(1e-9, 10.0), reps=2)                     # the noise of a level does not depend on its place in the list
    assert np.array_equal(rep.inits[3], rep2.inits[1]) and np.array_equal(rep.inits[1], rep2.inits[3])
    assert S.noise_seed(1e-9, 0) != S.noise_seed(1e-9, 1) and S.noise_seed(2e-9, 0) != S.noise_seed(5e-9, 0)


def test_stability_bddl_of_another_task(tmp_path, capsys):
    p = _probe_npz(tmp_path, sha=False); other = tmp_path / "other.bddl"; other.write_text("(define (problem o))"); rep = _Scripted(60)
    assert S.main([str(p), "--bddl", str(other)], rep=rep) == 1 and "is not the BDDL file" in capsys.readouterr().out and rep.inits == []
    same = tmp_path / "moved" / "task.bddl"; same.parent.mkdir(); same.write_text("(define (problem t))")
    assert S.main([str(p), "--bddl", str(same)], rep=rep) == 0                              # the file moved: same name (no sha256 to compare)
    p = _probe_npz(tmp_path, name="b"); renamed = tmp_path / "renamed.bddl"; renamed.write_text("(define (problem t))")
    assert S.main([str(p), "--bddl", str(renamed)], rep=rep) == 0                           # with a sha256 the name does not matter
    assert S.main([str(p), "--bddl", str(other)], rep=rep) == 1 and "sha256 differs" in capsys.readouterr().out


def test_a_fall_after_done_is_a_look_in_a_pick_and_drop_episode(tmp_path):
    """pick_and_drop lets go above the container by design: ep.fall is review there, fail elsewhere"""
    def fallen(): X = _ep(); X["object_pos"][53:, 0, 2] -= 0.05; return X
    assert ("ep.fall", "fail") in _scan(tmp_path / "a", fallen(), done=50)[0]
    assert ("ep.fall", "fail") in _scan(tmp_path / "b", fallen(), done=50, primitives=["pick_and_place"])[0]
    got, F = _scan(tmp_path / "c", fallen(), done=50, primitives=["open_close", "pick_and_drop"])
    assert ("ep.fall", "review") in got and "pick_and_drop" in F.loc[F.check == "ep.fall", "detail"].item()
    assert ("ep.fall", "review") in _scan(tmp_path / "d", fallen(), done=50, generation={"primitive": "pick_and_drop"})[0]   # older files


def test_an_episode_without_its_release_tail_is_a_look(tmp_path):
    """make_demos tried the tail and did not keep it: ep.no_release, review, with the reason; no flag with the tail or without a record"""
    rel = {"extended": False, "reason": "goal_lost", "reasons": ["goal_lost: the done predicate does not hold after the last step"]}
    got, F = _scan(tmp_path / "a", _ep(), release=rel)
    assert got == {("ep.no_release", "review")} and "goal_lost" in F.detail.item()
    assert _scan(tmp_path / "b", _ep())[0] == set()
    assert _scan(tmp_path / "c", _ep(), done=50)[0] == set()
