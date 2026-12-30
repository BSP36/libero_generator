"""dataset_qc (src/dataset_qc): registry consistency, the episode checks on synthetic arrays, decision overrides and the scan of a
make_demos-style directory written into tmp_path (no simulator)."""
import hashlib, importlib, json, multiprocessing, os, re

import numpy as np, pandas as pd, pytest

import dataset_qc as Q
from dataset_qc import __main__ as cli, episode as ep
from dataset_qc.findings import COLS, apply_decisions, excluded, frame


def test_registry_ids_and_layers():
    assert len(Q.REGISTRY) == len({c.id for c in Q.REGISTRY.values()})
    assert {c.layer.split()[0] for c in Q.REGISTRY.values()} <= {"L1", "L2"}
    for c in Q.REGISTRY.values():
        assert c.detects and c.rule and c.impl, c.id
        mod, _, fn = c.impl.split(" / ")[0].rpartition(".")           # every entry names code that exists in the package
        if mod == "dataset_qc.episode":
            assert hasattr(ep, fn), c.id
    assert "replay.stability" in Q.catalog("L2") and "ep.still_v2" not in Q.catalog("L2")


@pytest.mark.parametrize("mod", ["dataset_qc.episode", "dataset_qc.findings", "dataset_qc.__main__", "dataset_qc.replay.stability"])
def test_modules_import(mod):
    importlib.import_module(mod)                                       # the stability probe imports the simulator only when run


def _quat_still(T):
    return np.tile([0, 0, 0, 1.0], (T, 1))


def test_still_counts_rotation_as_motion():
    T = 30; pos = np.zeros((T, 3)); q = _quat_still(T)
    assert ep.max_run(ep.still_mask(pos, q)) == T - 1                     # nothing moves
    ang = np.radians(np.arange(T) * 1.0)                                   # 1 deg per step about z, no translation
    q2 = np.stack([np.zeros(T), np.zeros(T), np.sin(ang / 2), np.cos(ang / 2)], 1)
    assert ep.max_run(ep.still_mask(pos, q2)) == 0                         # a turn in place is motion
    assert ep.max_run(ep.still_mask(pos)) == T - 1                         # position only would call it still


def test_runs_and_lead_wait():
    assert ep.runs([1, 1, 0, 1, 1, 1, 0]) == [2, 3] and ep.max_run([0, 0]) == 0
    A = np.zeros((5, 7)); A[3:, 0] = 0.5
    assert ep.lead_wait(A) == 3


def test_air_close_clack_vs_preshape():
    O = np.zeros((40, 1, 3))
    clack = np.full(40, -1.0); clack[5:9] = 1; clack[14:18] = 1; clack[30:] = 1            # two clacks, then the real close to the end
    assert ep.air_closes(clack, O) == [(5, 9), (14, 18)]
    pre = np.full(40, -1.0); pre[5:7] = 1; pre[7:30] = 0; pre[30:] = 1                     # narrow, hold, close: a pre-shape
    assert ep.air_closes(pre, O) == []
    grasp = clack.copy(); O2 = O.copy(); O2[6:, 0, 2] = 0.01                              # the first close moves an object 10 mm
    assert ep.air_closes(grasp, O2) == [(14, 18)]


def test_fall_and_displacement():
    O = np.zeros((20, 2, 3)); O[12:, 0, 2] = -0.03; O[15:, 1, 0] = 0.0005
    assert ep.fall_after(O, ["a", "b"], ["a"], 10) == pytest.approx(30.0)
    assert ep.fall_after(O, ["a", "b"], ["a"], 10, end=12) == 0.0                         # the fall is outside the frames given
    t, o = ep.displacement(O, ["a", "b"], ["a"], 10)
    assert t == pytest.approx(30.0) and o == pytest.approx(0.5)


def test_gripper_stick():
    T = 40; A = np.zeros((T, 7)); A[:10, 6] = 1; A[10:, 6] = -1
    st = np.zeros((T, 8)); st[10:, 2] = np.linspace(0, 0.05, T - 10); st[:, 6] = 0.04
    O = np.zeros((T, 1, 3)); O[10:, 0, 2] = np.linspace(0, 0.05, T - 10)
    assert ep.gripper_stick(A, st, O, ["can"]) and not ep.gripper_stick(A, st, np.zeros((T, 1, 3)), ["can"])


def test_front_image_checks():
    wall = np.zeros((128, 128, 3), np.uint8); wall[:] = (190, 180, 160)                   # beige everywhere
    assert ep.front_blank(wall) > 0.95 and ep.sky_fraction(wall)[0] == 0.0
    sky = np.zeros((128, 128, 3), np.uint8); sky[:64] = (100, 150, 230)                   # blue top half as stored
    assert ep.sky_fraction(sky) == (1.0, 0.0) and ep.front_blank(sky) < 0.95


def test_psnr_and_jump():
    a = np.zeros((3, 8, 8, 3), np.uint8); b = a.copy(); b[1] = 255
    p = ep.psnr(a, b)
    assert p[0] == 99.0 and p[1] == pytest.approx(0.0) and ep.max_jump(a) == 0.0 and ep.max_jump(b) == pytest.approx(255.0)


def test_decisions_override():
    F = frame([dict(demo_id="d1", check="ep.air_close", verdict="review"), dict(demo_id="d2", check="ep.air_close", verdict="fail")])
    D = pd.DataFrame([dict(demo_id="d1", check="ep.air_close", verdict="exclude", note="clack without a purpose", decided_by="reviewer")])
    G = apply_decisions(F, D)
    assert excluded(G) == {"d1", "d2"} and G.loc[G.demo_id == "d1", "decided_by"].item() == "reviewer"


def test_done_of_meta():
    assert cli.done_of({}, 50) == 50                                                      # cut at done
    assert cli.done_of({"release": {"extended": True, "done_step": 40}}, 50) == 40        # release tail after done
    assert cli.done_of({"release": {"extended": False, "done_step": 40}}, 50) == 50       # the tail was not exported
    assert cli.done_of({"done_step": 30}, 50) == 30


def test_stability_pass_rule_and_inputs(tmp_path):
    S = importlib.import_module("dataset_qc.replay.stability")
    run = dict(done_step=40, done_final=True, collided=False)
    assert S.passes(run, 40, True) and not S.passes(run, 41, True) and not S.passes(dict(run, collided=True), 40, False)
    assert not S.passes(dict(run, done_final=False), 40, True) and S.passes(dict(run, done_final=False), 40, False)   # the goal must hold only after a tail
    assert S.done_of({"release": {"extended": True, "done_step": 40}}, 50) == 40 and S.done_of({}, 50) == 50
    (tmp_path / "npz").mkdir(); (tmp_path / "npz" / "b.npz").touch(); (tmp_path / "npz" / "a.npz").touch()
    assert [p.name for p in S.episodes([tmp_path, tmp_path / "npz" / "b.npz"])] == ["a.npz", "b.npz"]   # a file named twice: once


def test_goal_objects_from_meta_or_goal():
    names = ["mug_1", "plate_1", "bowl_1"]
    assert cli.goal_objects({"targets": ["bowl_1"], "obj_of_interest": ["bowl_1", "plate_1"]}, names) == (["bowl_1"], ["bowl_1", "plate_1"])
    m = {"targets": [], "obj_of_interest": [], "goal": ["(On mug_1 plate_1)", "(And (Close cabinet_1_top_region) (On mug_1 table_region))"]}
    assert cli.goal_objects(m, names) == (["mug_1"], ["mug_1", "plate_1"])                # fixtures and regions are not in names
    assert cli.goal_objects({}, names) == ([], [])


def _write_npz(path, T=60, done=None, still=None, lead=0, fall=False, front=True, meta_extra=None, names=("mug_1", "bowl_1"), move=(), drop=(), extra=None):
    """a synthetic episode with the make_demos keys: the hand moves 5 mm per step along x; one target `mug_1`, one other object.
    move = [(object, first frame, metres along x)]; drop = keys left out; extra = arrays added or replaced."""
    state = np.zeros((T, 8), np.float32); state[:, 0] = 0.005 * np.arange(T); state[:, 6] = 0.04
    if still:
        a, b = still; state[a:b, 0] = state[a, 0]; state[b:, 0] = state[a, 0] + 0.005 * np.arange(1, T - b + 1)
    action = np.zeros((T, 7), np.float32); action[lead:, 0] = 0.5; action[:, 6] = -1
    O = np.zeros((T, len(names), 3), np.float32); O[:, 0, 2] = 0.9
    for name, t0, dx in move: O[t0:, names.index(name), 0] += dx
    meta = dict(instruction="put the mug on the plate", goal=["(On mug_1 plate_1)"], targets=[], obj_of_interest=[])
    if done is not None:
        meta["release"] = dict(extended=True, done_step=done)
        if fall: O[done + 2:, 0, 2] -= 0.05
    meta.update(meta_extra or {})
    arrays = dict(state=state, action=action, eef_quat=_quat_still(T).astype(np.float32), object_pos=O, object_names=np.array(list(names), dtype=str),
                  meta=np.array(json.dumps(meta)))
    if front:
        img = np.zeros((T, 128, 128, 3), np.uint8); img[:, :, :, 1] = 90                  # neither wall nor sky
        arrays["front"] = img
    arrays.update(extra or {})
    np.savez_compressed(path, **{k: v for k, v in arrays.items() if k not in drop})


def test_scan_demos_dir(tmp_path, capsys):
    d = tmp_path / "demos" / "npz"; d.mkdir(parents=True)
    _write_npz(d / "ep0000.npz")                                                        # clean, cut at done
    _write_npz(d / "ep0001.npz", still=(20, 35))                                        # 15 equal frames = 14 still steps before done
    _write_npz(d / "ep0002.npz", lead=3)                                                # three leading zero actions
    _write_npz(d / "ep0003.npz", done=50, fall=True)                                    # the target drops 5 cm after done
    _write_npz(d / "ep0004.npz", front=False)                                           # no images: the image checks are not run
    out = tmp_path / "findings.csv"
    F = cli.scan(tmp_path / "demos", out, workers=1)
    assert list(F.columns) == COLS and list(pd.read_csv(out).columns) == COLS
    got = {(r.demo_id, r.check, r.verdict) for r in F.itertuples()}
    assert got == {("ep0001", "ep.still_v2", "fail"), ("ep0002", "ep.lead_wait", "fail"), ("ep0003", "ep.fall", "fail"),
                   ("ep0003", "ep.tail_disp", "review")}
    assert F.loc[F.check == "ep.still_v2", "value"].item() == 14 and excluded(F) == {"ep0001", "ep0002", "ep0003"}
    text = capsys.readouterr().out
    assert "5 demos scanned, 3 with at least one flag" in text and "not run on 1" in text
    cli.main(["scan", str(d), str(tmp_path / "flat.csv"), "--workers", "2"])               # a directory of npz files, two processes
    assert len(pd.read_csv(tmp_path / "flat.csv")) == len(F)


def test_scan_empty_dir(tmp_path):
    with pytest.raises(SystemExit):
        cli.scan(tmp_path, tmp_path / "f.csv")


def _flags(F):
    return {(r.demo_id, r.check, r.verdict) for r in F.itertuples()}


def test_still_tail_function():
    T = 80; pos = np.zeros((T, 3)); pos[:, 0] = 0.005 * np.arange(T); pos[46:58, 0] = pos[46, 0]; pos[58:, 0] = pos[46, 0] + 0.005 * np.arange(1, T - 57)
    q = _quat_still(T)
    assert ep.run_spans(ep.still_mask(pos, q)) == [(46, 57)]                               # frames 46..57 equal = 11 still steps
    r = ep.still_tail(pos, q, 50)
    assert r == dict(max_all=11, span=(46, 57), length=11, before=4, after=7, unseen=0)   # steps 46..49 before done, 50..56 from done on
    assert ep.still_report(pos, q, 50)["still2_max_done"] == 4                            # the rule before done sees four steps
    assert list(ep.before_done(np.arange(79), 50)) == list(range(50)) and len(ep.before_done(np.arange(79), 80)) == 79
    nothing = dict(max_all=11, span=None, length=0, before=0, after=0, unseen=0)
    assert ep.still_tail(pos, q, 80) == nothing                                           # cut at done: nothing left to report
    assert ep.still_tail(pos, q, 40)["before"] == 0 and ep.still_tail(pos, q, 40)["length"] == 11  # entirely after done
    assert ep.still_tail(pos, q, 57) == nothing and ep.still_report(pos, q, 57)["still2_max_done"] == 11   # ends at done: the fail rule's
    assert ep.still_tail(pos, q, 56) == nothing and ep.still_report(pos, q, 56)["still2_max_done"] == 10   # ten before done, one after: still the fail rule's
    assert ep.still_tail(pos, q, 55) == dict(max_all=11, span=(46, 57), length=11, before=9, after=2, unseen=0)   # nine before done: the review
    assert ep.still_report(pos, q, 55)["still2_max_done"] == 9 and ep.still_report(pos, q, 55)["n_still2_10_done"] == 0 and ep.still_report(pos, q, 56)["n_still2_10_done"] == 1


def test_scan_still_run_across_and_after_done(tmp_path, capsys):
    d = tmp_path / "npz"; d.mkdir()
    _write_npz(d / "cross.npz", T=80, done=50, still=(46, 58))                            # 4 still steps before done + 7 after
    _write_npz(d / "after.npz", T=80, done=50, still=(55, 70))                            # 14 still steps in the release tail
    _write_npz(d / "before.npz", T=80, done=50, still=(20, 35))                           # 14 before done: the fail rule only
    _write_npz(d / "long.npz", T=80, done=50, still=(30, 60))                             # 20 before done and 9 more after: one run, one row
    _write_npz(d / "short.npz", T=80, done=50, still=(46, 55))                            # 8 steps across done: under the limit
    _write_npz(d / "cut.npz", T=80, still=(60, 80))                                       # cut at done: 19 steps, all before done
    F = cli.scan(tmp_path, tmp_path / "f.csv")
    assert _flags(F) == {("cross", "ep.still_tail", "review"), ("after", "ep.still_tail", "review"), ("before", "ep.still_v2", "fail"),
                         ("long", "ep.still_v2", "fail"), ("cut", "ep.still_v2", "fail")}
    val = lambda demo, check: F.loc[(F.demo_id == demo) & (F.check == check), "value"].item()
    assert val("cross", "ep.still_tail") == 11 and val("after", "ep.still_tail") == 14
    assert val("before", "ep.still_v2") == 14 and val("long", "ep.still_v2") == 20 and val("cut", "ep.still_v2") == 19   # observed steps before done
    det = lambda demo: F.loc[(F.demo_id == demo) & (F.check == "ep.still_tail"), "detail"].item()
    assert "crosses done 50: 4 before, 7 from done on" in det("cross") and "after done 50" in det("after") and "longest still run of the episode 14" in det("after")
    assert excluded(F) == {"before", "long", "cut"}                                       # a review does not exclude
    assert "ep.still_tail" in capsys.readouterr().out and "ep.still_tail" in Q.catalog("L1")


def test_scan_tail_disp_judges_every_object(tmp_path):
    d = tmp_path / "npz"; d.mkdir(); names = ("mug_1", "plate_1", "bowl_1")              # goal (On mug_1 plate_1): plate_1 is named, bowl_1 is not
    _write_npz(d / "plate50.npz", done=50, names=names, move=[("plate_1", 53, 0.05)])    # the release pushes the plate 50 mm
    _write_npz(d / "plate5.npz", done=50, names=names, move=[("plate_1", 53, 0.005)])    # a named object may settle up to 10 mm
    _write_npz(d / "bowl2.npz", done=50, names=names, move=[("bowl_1", 53, 0.002)])      # any other object: 1 mm
    _write_npz(d / "both.npz", done=50, names=names, move=[("plate_1", 53, 0.05), ("bowl_1", 53, 0.002)])
    _write_npz(d / "meta.npz", done=50, names=names, move=[("plate_1", 53, 0.05)],       # the same from filled meta fields
               meta_extra=dict(targets=["mug_1"], obj_of_interest=["mug_1", "plate_1"]))
    _write_npz(d / "atdone.npz", done=50, names=names, move=[("bowl_1", 50, 0.002)])     # moved by the last step before done: a collision up to done
    _write_npz(d / "cut.npz", names=names)
    F = cli.scan(tmp_path, tmp_path / "f.csv")
    assert _flags(F) == {("plate50", "ep.tail_disp", "review"), ("bowl2", "ep.tail_disp_other", "fail"), ("both", "ep.tail_disp", "review"),
                         ("both", "ep.tail_disp_other", "fail"), ("meta", "ep.tail_disp", "review"), ("atdone", "ep.prefix_disp", "fail")}
    assert not F.duplicated(["demo_id", "check"]).any()                                  # the fail level has its own check id
    r = F[F.demo_id == "plate50"].iloc[0]
    assert r.value == pytest.approx(50.0, abs=0.01) and r.limit == 10.0 and "plate_1" in r.detail and "mug_1" not in r.detail
    r = F[F.demo_id == "bowl2"].iloc[0]
    assert r.value == pytest.approx(2.0, abs=0.01) and r.limit == 1.0 and "bowl_1" in r.detail


def _malformed_dir(tmp_path):
    d = tmp_path / "npz"; d.mkdir()
    _write_npz(d / "ok.npz")
    _write_npz(d / "nokey.npz", drop=("action", "object_pos"))
    _write_npz(d / "nometa.npz", drop=("meta",))
    _write_npz(d / "badmeta.npz", extra=dict(meta=np.array("{not json")))
    _write_npz(d / "listmeta.npz", extra=dict(meta=np.array("[1, 2]")))
    _write_npz(d / "length.npz", extra=dict(action=np.zeros((59, 7), np.float32)))
    _write_npz(d / "front.npz", extra=dict(front=np.zeros((3, 128, 128, 3), np.uint8)))
    _write_npz(d / "shape.npz", extra=dict(eef_quat=np.zeros((60, 3), np.float32)))
    _write_npz(d / "objects.npz", extra=dict(object_names=np.array(["mug_1"], dtype=str)))
    _write_npz(d / "done.npz", done=80)                                                   # done step beyond the 60 frames
    _write_npz(d / "empty.npz", T=0, front=False)
    (d / "garbage.npz").write_bytes(b"this is not a zip archive")
    raw = (d / "ok.npz").read_bytes(); (d / "truncated.npz").write_bytes(raw[:len(raw) // 2])
    return d, dict(nokey="missing keys: action, object_pos", nometa="missing keys: meta", badmeta="unreadable meta", listmeta="unreadable meta: a JSON list",
                   length="inconsistent lengths: state 60, eef_quat 60, action 59", front="front 3", shape="unexpected shape: eef_quat has shape (60, 3)",
                   objects="inconsistent objects", done="done step 80 outside the episode", empty="no frames", garbage="unreadable npz", truncated="unreadable npz")


@pytest.mark.parametrize("workers", [1, 2])
def test_scan_malformed_input_gives_one_review_row(tmp_path, capsys, workers):
    d, want = _malformed_dir(tmp_path)
    F = cli.scan(d, tmp_path / "f.csv", workers=workers)
    assert sorted(F.demo_id) == sorted(want) and set(F.check) == {"scan.error"} and set(F.verdict) == {"review"}   # one row each, none for ok
    for demo, text in want.items():
        assert text in F.loc[F.demo_id == demo, "detail"].item(), demo
    out = capsys.readouterr().out
    assert re.search(rf"scan\.error\s+{len(want)}\s+\(review: {len(want)}\)", out)
    assert f"not run on {len(want)}" in out
    assert cli.main(["scan", str(d), str(tmp_path / "g.csv")]) == 1                       # the exit status says that something was not checked
    for p in d.glob("*.npz"):
        if p.stem != "ok": p.unlink()
    assert cli.main(["scan", str(d), str(tmp_path / "h.csv")]) == 0 and cli.main(["catalog"]) == 0


_REAL_SCAN_NPZ = cli.scan_npz
_PARENT = os.getpid()


def _raising_scan_npz(path):
    if "bad" in os.path.basename(path): raise RuntimeError("boom")
    return _REAL_SCAN_NPZ(path)


def _dying_scan_npz(path):
    if "bad" in os.path.basename(path) and os.getpid() != _PARENT: os._exit(1)            # the worker process dies without an exception
    return _REAL_SCAN_NPZ(path)


@pytest.mark.skipif(multiprocessing.get_start_method() != "fork", reason="the stand-in reaches the workers by fork")
def test_scan_pool_survives_worker_failures(tmp_path, monkeypatch, capsys):
    d = tmp_path / "npz"; d.mkdir()
    for i in range(6): _write_npz(d / f"ep{i}.npz", T=20, still=(2, 16))
    _write_npz(d / "bad.npz", T=20)
    ref = _flags(cli.scan(d, tmp_path / "ref.csv"))
    assert len(ref) == 6
    monkeypatch.setattr(cli, "scan_npz", _raising_scan_npz)                               # an exception escapes scan_npz, in a worker and in this process
    F = cli.scan(d, tmp_path / "a.csv", workers=2)
    assert _flags(F) == ref | {("bad", "scan.error", "review")} and "boom" in F.loc[F.demo_id == "bad", "detail"].item()
    assert _flags(cli.scan(d, tmp_path / "b.csv", workers=1)) == ref | {("bad", "scan.error", "review")}
    monkeypatch.setattr(cli, "scan_npz", _dying_scan_npz)                                 # a worker dies: the pool is broken, the scan still ends
    assert _flags(cli.scan(d, tmp_path / "c.csv", workers=2)) == ref
    assert "scanned again in the main process" in capsys.readouterr().err


def test_decisions_without_a_matching_row_are_kept():
    F = frame([dict(demo_id="d1", check="ep.air_close", verdict="review")])
    D = pd.DataFrame([dict(demo_id="d9", check="manual", verdict="exclude", note="wrong object", decided_by="reviewer"),
                      dict(demo_id="d1", check="ep.air_close", verdict="exclude", note="first", decided_by="reviewer"),
                      dict(demo_id="d1", check="ep.air_close", verdict="keep", note="second", decided_by="reviewer")])
    G = apply_decisions(F, D)
    assert list(G.columns) == COLS and len(G) == 2 and excluded(G) == {"d9"}              # the manual exclusion counts; the last decision on d1 wins
    assert G.loc[G.demo_id == "d9", "detail"].item() == "wrong object" and G.loc[G.demo_id == "d1", "detail"].item() == "second"
    assert len(apply_decisions(F, D.iloc[1:2])) == 1


class _FakeReplayer:
    """stands in for libero_generator.replay.replayer.Replayer: every replay reaches the goal at `done` and keeps it"""
    def __init__(self, done): self.done = done; self.calls = 0

    def replay(self, bddl, init, fixtures, actions, through_done=True, record=False):
        self.calls += 1
        return dict(done_step=self.done, done_final=True, oracle_collided=False, max_disp_mm=0.1)


def _probe_npz(path, T, bddl, **kw):
    sim = dict(init_state=np.zeros(12), fixture_names=np.array(["cabinet_1"], dtype=str), fixture_pos=np.zeros((1, 3)), fixture_quat=np.zeros((1, 4)))
    sim.update(kw.pop("extra", {}))
    _write_npz(path, T=T, front=False, meta_extra=dict(bddl=str(bddl), bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest()), extra=sim, **kw)


def test_stability_exit_status_counts_every_episode(tmp_path, capsys):
    S = importlib.import_module("dataset_qc.replay.stability")
    bddl = tmp_path / "task.bddl"; bddl.write_text("(define (problem t))")
    d = tmp_path / "demos" / "npz"; d.mkdir(parents=True); log = tmp_path / "stability.jsonl"
    _probe_npz(d / "a.npz", 60, bddl)                                                     # done 60 = the stand-in's done: stable
    _probe_npz(d / "b.npz", 50, bddl)                                                     # done 50: every replay misses it: fragile
    _probe_npz(d / "c.npz", 60, bddl, drop=("init_state",))                               # cannot be replayed: error
    rep = _FakeReplayer(60)
    r = S.probe(rep, d / "a.npz")
    assert r["stable"] and r["ref_ok"] and r["by_sigma"] == {"1e-09": [2, 2], "1e-06": [2, 2]} and rep.calls == 5
    args = [str(tmp_path / "demos"), "--log", str(log)]
    assert S.main(args, rep=rep) == 1                                                     # first run: one stable, one fragile, one error
    out = capsys.readouterr().out
    assert "a stable" in out and "b FRAGILE" in out and "c error" in out and "3 episodes: 1 stable, 1 fragile, 1 with an error" in out
    assert rep.calls == 15 and len(log.read_text().splitlines()) == 3
    with open(log, "a") as f: f.write('{"episode_id": "x", "npz": "cut off')                # an interrupted run leaves a partial last line
    assert S.main(args, rep=rep) == 1                                                     # second run: the logged verdicts still count
    out = capsys.readouterr().out
    assert "b FRAGILE" in out and "(from the log)" in out and "c error" in out and "1 stable, 1 fragile, 1 with an error (2 read from the log)" in out
    assert rep.calls == 15                                                                # a and b were not replayed; c failed before a replay
    assert all(isinstance(json.loads(l), dict) for l in log.read_text().splitlines() if not l.startswith('{"episode_id": "x"'))
    assert S.main([str(d / "b.npz"), "--log", str(log)], rep=rep) == 1                    # a fragile episode read from the log alone
    assert S.main([str(d / "c.npz"), "--log", str(log)], rep=rep) == 1                    # an error is never stable
    assert S.main([str(d / "a.npz"), str(d / "a.npz"), "--log", str(log)], rep=None) == 0 and "1 episodes: 1 stable" in capsys.readouterr().out   # no replay needed
    _probe_npz(d / "c.npz", 60, bddl)                                                     # the errored episode is repaired and probed again
    assert S.main([str(d / "a.npz"), str(d / "c.npz"), "--log", str(log)], rep=rep) == 0 and rep.calls == 20
    assert S.main(args, rep=rep) == 1 and rep.calls == 20                                 # all three from the log: b keeps the status at 1
    assert S.main([str(d / "a.npz")], rep=rep) == 0 and S.main([str(d / "b.npz")], rep=rep) == 1    # without a log
    (tmp_path / "none").mkdir()
    assert S.main([str(tmp_path / "none")], rep=rep) == 2                                 # nothing to probe is not a success
    bddl.write_text("(define (problem other))")                                           # the BDDL file changed since the episode was made
    assert S.main([str(d / "a.npz")], rep=rep) == 1 and "is not the BDDL file" in capsys.readouterr().out
