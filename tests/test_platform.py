"""Platform-keyed evaluator-fidelity records: the key and the lookup
order (platform file first, then the fallback record); check() stays strict."""
import json
import platform
import sys
from pathlib import Path

import pytest

from libero_generator.runtime import fidelity
from libero_generator.runtime.platform import platform_key, platform_record


def test_key_recipe():
    mujoco = pytest.importorskip("mujoco")                 # the key reads its version
    import numpy
    k = platform_key()
    assert k == f"{platform.machine()}-py{sys.version_info.major}.{sys.version_info.minor}-mujoco{mujoco.__version__}-numpy{numpy.__version__}"
    assert platform_key(machine="aarch64", py="3.10", mujoco="3.7.0", numpy="1.26.4") == "aarch64-py3.10-mujoco3.7.0-numpy1.26.4"
    assert "/" not in platform_key(machine="a/b c")
    r = platform_record()
    assert r["key"] == k and {"hostname", "cpu", "os"} <= set(r)


def test_vendored_oracle_uses_the_same_key():
    pytest.importorskip("mujoco")
    from libero_cleaner.oracle import episode_oracle
    assert episode_oracle.platform_key() == platform_key()
    assert episode_oracle.FROZEN_FILE == episode_oracle.FROZEN_FILE_PLATFORM


def _sig(sha, mass=0.1):
    return dict(sha256=sha, masses_kg={"obj_1": mass}, control_freq=20.0)


@pytest.fixture
def ops(tmp_path, monkeypatch):
    fallback = tmp_path / "evaluator_models.json"
    pdir = tmp_path / "evaluator_models"; pdir.mkdir()
    monkeypatch.setattr(fidelity, "FROZEN", fallback); monkeypatch.setattr(fidelity, "PLATFORM_DIR", pdir)
    monkeypatch.setenv("LG_WORKSPACE", str(tmp_path / "ws"))                      # run-time freezes go to the workspace record
    fallback.write_text(json.dumps({"t_both": _sig("a" * 64), "t_fallback": _sig("b" * 64)}))
    (pdir / "pk.json").write_text(json.dumps({"t_both": _sig("c" * 64), "t_plat": _sig("d" * 64)}))
    return tmp_path


def test_lookup_order(ops):
    ref, src = fidelity.lookup("t_both", key="pk")
    assert ref["sha256"] == "c" * 64 and src.name == "pk.json"                  # platform file wins
    ref, src = fidelity.lookup("t_fallback", key="pk")
    assert ref["sha256"] == "b" * 64 and src.name == "evaluator_models.json"    # the fallback record
    assert fidelity.lookup("t_none", key="pk") == (None, None)
    ref, src = fidelity.lookup("t_both", key="other")                            # another platform: fallback only
    assert ref["sha256"] == "a" * 64 and src.name == "evaluator_models.json"
    assert fidelity.frozen(key="pk")["t_both"]["sha256"] == "c" * 64 and set(fidelity.frozen(key="pk")) == {"t_both", "t_fallback", "t_plat"}


def test_check_strict(ops):
    assert fidelity.check("t_both", _sig("c" * 64), key="pk") == "match"
    assert fidelity.check("t_fallback", _sig("b" * 64), key="pk") == "match"
    with pytest.raises(RuntimeError, match="evaluator_models/pk.json"):          # names the platform file to freeze
        fidelity.check("t_none", _sig("x" * 64), key="pk")
    with pytest.raises(RuntimeError, match="no own entry"):                      # fallback mismatch: freeze hint
        fidelity.check("t_fallback", _sig("x" * 64), key="pk")
    with pytest.raises(RuntimeError, match="mass differences {'obj_1': \\(0.1, 0.2\\)}"):
        fidelity.check("t_both", _sig("x" * 64, mass=0.2), key="pk")
    assert fidelity.check("t_both", _sig("a" * 64), strict=False, key="pk") == "MISMATCH"   # fallback never overrides the platform entry
    assert fidelity.check("t_none", _sig("x" * 64), strict=False, key="pk") == "unfrozen"


@pytest.fixture
def ops_derived(ops):
    (ops / "evaluator_models" / "pk.derived.json").write_text(json.dumps({"t_both": _sig("e" * 64), "t_fallback": _sig("f" * 64),
                                                                          "t_der": _sig("9" * 64)}))
    return ops


def test_lookup_order_with_derived_file(ops_derived):
    """platform file -> <key>.derived.json -> fallback."""
    ref, src = fidelity.lookup("t_both", key="pk")
    assert ref["sha256"] == "c" * 64 and src.name == "pk.json"                   # the platform file still wins
    ref, src = fidelity.lookup("t_der", key="pk")
    assert ref["sha256"] == "9" * 64 and src.name == "pk.derived.json"
    ref, src = fidelity.lookup("t_fallback", key="pk")
    assert ref["sha256"] == "f" * 64 and src.name == "pk.derived.json"          # derived before fallback
    assert fidelity.lookup("t_der", key="other") == (None, None)                 # another platform does not see it
    assert fidelity.derived_file("pk").name == "pk.derived.json"
    F = fidelity.frozen(key="pk")
    assert F["t_both"]["sha256"] == "c" * 64 and F["t_fallback"]["sha256"] == "f" * 64 and "t_der" in F
    assert fidelity.check("t_der", _sig("9" * 64), key="pk") == "match"
    with pytest.raises(RuntimeError) as e:                                        # a derived mismatch is never a "new platform"
        fidelity.check("t_der", _sig("x" * 64), key="pk")
    assert "no own entry" not in str(e.value)


def test_lookup_order_with_workspace_record(ops_derived):
    """platform file -> shipped <key>.derived.json -> workspace record -> fallback."""
    ws = fidelity.workspace_file("pk")
    assert ws == ops_derived / "ws" / "evaluator_models" / "pk.derived.json" and not ws.exists()
    ws.parent.mkdir(parents=True)
    ws.write_text(json.dumps({"t_der": _sig("1" * 64), "t_fallback": _sig("2" * 64), "t_ws": _sig("3" * 64)}))
    ref, src = fidelity.lookup("t_der", key="pk")
    assert ref["sha256"] == "9" * 64 and src == fidelity.derived_file("pk")       # the shipped record wins over the workspace
    ref, src = fidelity.lookup("t_ws", key="pk")
    assert ref["sha256"] == "3" * 64 and src == ws
    (ops_derived / "evaluator_models" / "pk.derived.json").unlink()
    ref, src = fidelity.lookup("t_fallback", key="pk")
    assert ref["sha256"] == "2" * 64 and src == ws                                # workspace before fallback
    F = fidelity.frozen(key="pk")
    assert F["t_ws"]["sha256"] == "3" * 64 and F["t_fallback"]["sha256"] == "2" * 64 and F["t_both"]["sha256"] == "c" * 64
    with pytest.raises(RuntimeError, match="delete the entry `t_ws`"):            # a stale run-time entry: how to freeze again
        fidelity.check("t_ws", _sig("x" * 64), key="pk")


def test_freeze_derived_writes_only_the_workspace_record(ops, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import freeze_models
    from libero_generator.runtime import platform as P
    monkeypatch.setattr(P, "platform_key", lambda: "pk")
    monkeypatch.setattr(fidelity, "platform_key", lambda: "pk")
    pytest.importorskip("libero_cleaner.oracle")
    import libero_cleaner.oracle as LO
    monkeypatch.setattr(LO, "frozen_record", lambda: {"version": "test"})
    monkeypatch.setattr(P, "platform_record", lambda: {"key": "pk"})
    sig = dict(_sig("7" * 64), controller={"type": "OSC_POSE"}, timestep=0.002)
    ops_plat = ops / "evaluator_models" / "pk.json"; before = ops_plat.read_text()
    d = json.loads(before); d["t_plat"].update(controller={"type": "OSC_POSE"}, timestep=0.002); ops_plat.write_text(json.dumps(d)); before = ops_plat.read_text()

    class Env:
        def reset(self):
            pass

    class Oracle:
        env = Env()
    monkeypatch.setattr(fidelity, "model_signature", lambda env: sig)
    assert freeze_models.freeze_derived(Oracle(), str(ops / "x" / "t_new_custom.bddl"), sig) == "frozen"
    assert ops_plat.read_text() == before                                         # platform file untouched
    assert not (ops / "evaluator_models" / "pk.derived.json").exists()            # the shipped derived record is never written
    der = json.loads(fidelity.workspace_file("pk").read_text())
    assert set(der) == {"t_new_custom"} and der["t_new_custom"]["sha256"] == "7" * 64
    assert freeze_models.freeze_derived(Oracle(), str(ops / "x" / "t_new_custom.bddl"), sig) == "present"


def _freeze_main(monkeypatch, tmp_path, argv):
    """scripts/freeze_models.main with a stub EpisodeOracle (no simulator): every task gets the same stable signature."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import freeze_models
    pytest.importorskip("libero_cleaner.oracle")
    import libero_cleaner.oracle as LO
    import libero_cleaner.oracle.episode_oracle as KR
    from libero_generator.runtime import platform as P

    class Oracle:
        def __init__(self, suite, task):
            self.env = self

        def reset(self):
            pass

        def close(self):
            pass
    monkeypatch.setattr(LO, "EpisodeOracle", Oracle); monkeypatch.setattr(LO, "assert_frozen", lambda: None)
    monkeypatch.setattr(LO, "frozen_record", lambda: {"version": "test"}); monkeypatch.setattr(KR, "LIBERO_ROOT", tmp_path / "lib")
    monkeypatch.setattr(P, "platform_key", lambda: "pk"); monkeypatch.setattr(P, "platform_record", lambda: {"key": "pk"})
    monkeypatch.setattr(fidelity, "platform_key", lambda: "pk"); monkeypatch.setattr(fidelity, "model_signature", lambda env: _sig("5" * 64))
    monkeypatch.setattr(sys, "argv", ["freeze_models.py"] + argv)
    freeze_models.main()
    return freeze_models


def test_freeze_main_routes_custom_suites_to_the_workspace_record(ops, monkeypatch, tmp_path):
    """freeze_models.py --suite <custom abs dir> writes the workspace <key>.derived.json; the platform file is LIBERO-only."""
    plat = ops / "evaluator_models" / "pk.json"; der = fidelity.workspace_file("pk"); before = plat.read_text()
    custom = tmp_path / "custom_bddl" / "libero_object"; custom.mkdir(parents=True)
    _freeze_main(monkeypatch, tmp_path, ["--suite", str(custom), "--tasks", "c_custom_task"])
    assert plat.read_text() == before                                             # platform file untouched
    d = json.loads(der.read_text()); assert set(d) == {"c_custom_task"} and d["c_custom_task"]["suite"] == str(custom)
    FM = _freeze_main(monkeypatch, tmp_path, ["--suite", "libero_goal", "--tasks", "t_goal"])     # a LIBERO suite by name -> platform file
    assert "t_goal" in json.loads(plat.read_text()) and "t_goal" not in json.loads(der.read_text())
    lib = tmp_path / "lib" / "bddl_files" / "libero_90"; lib.mkdir(parents=True)
    assert FM.target_file(str(lib), tmp_path / "lib", "pk").name == "pk.json"    # a LIBERO suite as its absolute dir
    assert FM.target_file(str(tmp_path / "lib" / "bddl_files" / "libero_90_custom"), tmp_path / "lib", "pk").name == "pk.derived.json"
    assert FM.target_file("libero_plus_extra", tmp_path / "lib", "pk").name == "pk.derived.json"


# ---------------------------------------------------------------- the oracle check's message and the self-test's step budget
def test_oracle_check_refuses_without_a_record_and_on_another_fingerprint(monkeypatch):
    import libero_cleaner.oracle.episode_oracle as KR
    monkeypatch.setattr(KR, "frozen_record", lambda: None)
    with pytest.raises(RuntimeError, match="no frozen oracle record"):
        KR.assert_frozen()
    monkeypatch.setattr(KR, "fingerprint", lambda: "b" * 64)
    monkeypatch.setattr(KR, "frozen_record", lambda: dict(version=KR.ORACLE_VERSION, fingerprint="a" * 64))
    with pytest.raises(RuntimeError, match="aaaaaaaaaaaa.*bbbbbbbbbbbb"):
        KR.assert_frozen()
    monkeypatch.setattr(KR, "frozen_record", lambda: dict(version=KR.ORACLE_VERSION, fingerprint="b" * 64))
    assert KR.assert_frozen()["fingerprint"] == "b" * 64


def test_shipped_oracle_record_is_of_the_current_oracle_version():
    import libero_cleaner.oracle.episode_oracle as KR
    recs = sorted((Path(__file__).resolve().parents[1] / "ops" / "oracle").glob("frozen.*.json"))
    assert recs and all(json.loads(p.read_text())["version"] == KR.ORACLE_VERSION and "kit_ref" not in json.loads(p.read_text()) for p in recs)


@pytest.fixture
def selftest(monkeypatch, tmp_path):
    """scripts/oracle_selftest.py with a EpisodeOracle that records how it was built and then stops the run, the LIBERO file of
    the first golden task in `selftest.libero`, and the platform record redirected to a temporary file."""
    import sys
    from argparse import Namespace
    from pathlib import Path
    h5py = pytest.importorskip("h5py")
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import oracle_selftest as OS
    import libero_cleaner.oracle.episode_oracle as KR
    st = Namespace(OS=OS, KR=KR, built=[], libero=tmp_path / "libero", frozen=tmp_path / "frozen.json")

    class Stop(Exception):
        pass

    class Oracle:
        def __init__(self, suite, task, max_steps=None, **kw):
            st.built.append(max_steps); st.kw = kw; raise Stop
    suite, task, demos = OS.GOLDEN_EPISODES[0]
    (st.libero / suite).mkdir(parents=True)
    with h5py.File(st.libero / suite / f"{task}_demo.hdf5", "w") as f:
        for d in demos:
            g = f.create_group(f"data/{d}"); g.attrs["init_state"] = np.zeros(3); g.create_dataset("actions", data=np.zeros((2, 7)))
    monkeypatch.setattr(OS, "EpisodeOracle", Oracle); monkeypatch.setattr(OS, "fingerprint", lambda: "f" * 64)
    monkeypatch.setattr(KR, "FROZEN_FILE_PLATFORM", st.frozen); monkeypatch.setattr(KR, "MAX_STEPS", KR.DEFAULT_MAX_STEPS)
    st.Stop = Stop
    return st


def test_selftest_runs_with_the_golden_records_budget_and_says_when_the_variable_differs(selftest, monkeypatch, capsys):
    OS, KR = selftest.OS, selftest.KR
    golden = json.loads((OS.ROOT / "ops/oracle/golden.json").read_text())
    assert golden.get("max_steps", KR.DEFAULT_MAX_STEPS) == 300 and max(e["total_steps"] for e in golden["episodes"]) <= 300
    with pytest.raises(selftest.Stop):
        OS.main(["--libero", str(selftest.libero)])
    out = capsys.readouterr().out
    assert selftest.built == [300] and "step budget 300" in out and "note:" not in out
    assert selftest.kw == dict(seed=KR.DEFAULT_ENV_SEED, control_freq=KR.DEFAULT_CONTROL_FREQ)       # never the variables' values
    monkeypatch.setattr(KR, "MAX_STEPS", 200)
    with pytest.raises(selftest.Stop):
        OS.main(["--libero", str(selftest.libero)])
    out = capsys.readouterr().out
    assert selftest.built == [300, 300]                                             # not the variable's 200
    assert ("note: the episode step budget of this call is 200 (LG_MAX_STEPS), the golden record was made with 300; the self-test "
            "runs with 300") in out


def test_selftest_freeze_is_refused_under_another_budget(selftest, monkeypatch, capsys):
    OS, KR = selftest.OS, selftest.KR
    monkeypatch.setattr(KR, "MAX_STEPS", 450)
    with pytest.raises(SystemExit) as e:
        OS.main(["--libero", str(selftest.libero), "--freeze"])
    err = capsys.readouterr().err
    assert e.value.code == 2 and selftest.built == [] and not selftest.frozen.exists()
    assert err.startswith("refused: the episode step budget of this call is 450 (LG_MAX_STEPS), the golden record was made with 300; "
                          "--freeze writes a platform record only with the golden record's budget")
    monkeypatch.setattr(KR, "MAX_STEPS", 300)
    with pytest.raises(selftest.Stop):                                             # the default budget: --freeze goes on to the run
        OS.main(["--libero", str(selftest.libero), "--freeze"])
    assert selftest.built == [300]
    assert OS.golden_budget(dict(max_steps=450), False) == 450 and OS.golden_budget({}, True) == 300   # a golden record names its budget


def test_another_control_rate_is_hashed_at_the_reference_rate():
    """A signature made at 10 Hz is compared as if at 20 Hz: only the rate and the controller's policy_freq are replaced."""
    at20 = dict(controller=dict(policy_freq=20, kp=150), control_freq=20.0)
    at10 = dict(controller=dict(policy_freq=10, kp=150), control_freq=10.0)
    assert fidelity.reference_view(at20) == at20 and fidelity.reference_view(at10) == at20
    assert at10["controller"]["policy_freq"] == 10                                   # the signature itself keeps its rate
    assert fidelity.reference_view(dict(controller=dict(policy_freq=10, kp=99), control_freq=10.0)) != at20
    nan = dict(controller={}, control_freq=float("nan"))
    assert fidelity.reference_view(nan)["control_freq"] != fidelity.reference_view(nan)["control_freq"]   # no rate: unchanged
    assert fidelity.reference_view(dict(controller={})) == dict(controller={}, control_freq=None)


def test_freeze_models_default_tasks_are_the_suites_tasks(tmp_path):
    """Without --tasks a LIBERO suite is its tasks of ops/libero_tasks.csv (the name filter for perturbed variants would drop
    a task with `_table` in its name); another directory is filtered by name."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import freeze_models
    n = {s: len(freeze_models.default_tasks(s, tmp_path)) for s in freeze_models.LIBERO_SUITES}
    assert n == dict(libero_spatial=10, libero_object=10, libero_goal=10, libero_10=10, libero_90=90)
    assert "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate" in freeze_models.default_tasks("libero_spatial", tmp_path)
    for name in ("a", "a_view_1", "b_table_2", "c"):
        (tmp_path / f"{name}.bddl").write_text("")
    assert freeze_models.default_tasks(str(tmp_path), tmp_path) == ["a", "c"]


SHIPPED_PLATFORMS = ("aarch64-py3.10-mujoco3.7.0-numpy1.26.4", "x86_64-py3.10-mujoco3.7.0-numpy1.26.4")


def test_every_shipped_platform_has_all_its_records():
    """The oracle record, the model signatures of the examples and of the LIBERO tasks, the expected result of every example
    and the reference hashes exist for each shipped platform and name it."""
    repo = Path(__file__).resolve().parents[1]; examples = sorted(p.name for p in (repo / "examples").iterdir() if p.is_dir())
    tasks = [l.split(",")[2] for l in (repo / "ops" / "libero_tasks.csv").read_text().splitlines()[1:]]
    ids = (repo / "ops" / "recipe" / "episodes.txt").read_text().split()
    assert len(examples) == 10 and len(tasks) == 130 and len(ids) == 200
    hashes = {}
    for key in SHIPPED_PLATFORMS:
        machine = key.split("-")[0]
        assert json.loads((repo / "ops" / "oracle" / f"frozen.{key}.json").read_text())["platform"] == key
        derived = json.loads(fidelity.derived_file(key).read_text())
        assert sorted(derived) == examples and all(e["platform"]["key"] == key for e in derived.values())
        for t in tasks:
            assert fidelity.lookup(t, key)[0] is not None, (key, t)
        own = json.loads(fidelity.platform_file(key).read_text()) if fidelity.platform_file(key).exists() else None
        assert own is None or (sorted(own) == sorted(tasks) and all(e["platform"]["key"] == key for e in own.values()))
        assert own is not None or machine == "aarch64"                              # aarch64: the fallback record
        for ex in examples:
            f = repo / "examples" / ex / f"expected.{key}.json"
            f = f if f.exists() else repo / "examples" / ex / "expected.json"
            exp = json.loads(f.read_text()); ref = json.loads((repo / "examples" / ex / "expected.json").read_text())
            assert exp["platform"] == key and (exp["name"], exp["n"], exp["instruction"]) == (ref["name"], ref["n"], ref["instruction"])
            assert sum(a["accepted"] for a in exp["attempts"]) == exp["n"]
        f = repo / "ops" / "recipe" / f"actions_sha256.{machine}.txt"
        f = f if f.exists() else repo / "ops" / "recipe" / "actions_sha256.txt"
        rows = [l.split() for l in f.read_text().splitlines() if l.strip()]
        assert [r[0] for r in rows] == sorted(ids) or sorted(r[0] for r in rows) == sorted(ids)
        hashes[key] = {r[0]: r[2] for r in rows}
    a, b = (hashes[k] for k in SHIPPED_PLATFORMS)
    assert all(a[e] != b[e] for e in a)                                             # the last bits differ between the two
