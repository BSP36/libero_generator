"""The small command-line tools on synthetic files (no simulator): summarize.py, recipe_check.py, recipe_metrics.py, recipe.sh,
docker/run_sim.sh (with a stub `docker`), skills_table.py, the path set-up of the host tools and the reference-free paths of viz."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
FIVE = dict(n_steps=120.0, cartesian_path_length=0.9, avg_cartesian_jerk=4.0, orientation_path_length=1.2, sparc=-2.5, geo_mean=1.0)


def _result(d: Path, **kw):
    d.mkdir(parents=True)
    r = dict(episode_id=d.name, seed=None, success=True, accepted=True, oracle_collided=False, max_disp_mm=0.1, min_clearance_mm=4.0,
             five=dict(FIVE), five_ratio=None, reference=None, reference_steps=None, primitive="pick_and_place",
             steps=dict(done=120, interest=120, close=30, grasped=40), track_err_mm=dict(max=1.5), plan=dict(grasp=dict(yaw_delta_deg=12.4)))
    r.update(kw); (d / "result.json").write_text(json.dumps(r))
    return r


# ------------------------------------------------------------------------------------------------------------------ summarize.py
def test_summarize_without_reference_and_with_other_primitives(tmp_path):
    import summarize as S
    t = tmp_path / "runs" / "t1"
    _result(t / "E-0001")                                                           # a pick run, no reference dataset
    _result(t / "E-0002", primitive="open_close", steps=dict(contact=10, move=20, end=60, done=60, interest=60), plan=None, track_err_mm=None,
            five=dict(FIVE, n_steps=60.0))
    _result(t / "E-0003", primitive="sequence", steps=dict(done=300, interest=300, bounds=[0, 150]), plan=dict(steps=[]), oracle_collided=True,
            five=dict(FIVE, n_steps=300.0))
    _result(t / "E-0004", success=False, accepted=False, five=None, steps=None, plan=None, track_err_mm=None, min_clearance_mm=None,
            max_disp_mm=None, infeasible=dict(reason="no grasp candidate"), primitive=None)     # a planning rejection
    (t / "E-0005").mkdir(); (t / "E-0005" / "result.json").write_text("{broken")
    x = S.set_row("t1", S.load("t1", tmp_path / "runs"))
    assert (x["n"], x["ok"], x["collided"], x["kind"]) == (4, 3, 1, "abs")
    assert x["med"]["n_steps"] == 120.0 and x["len_mean"] == pytest.approx(160.0) and x["track_max"] == 1.5 and x["slip_max"] is None
    lines = S.sets(["t1", "missing"], tmp_path / "runs")
    assert " 3/4 " in lines[1] and " abs " in lines[1] and "no result.json found" in lines[2]
    per = S.runs("t1", tmp_path / "runs")
    assert len(per) == 4 and "close 30" in per[0] and "yaw 12" in per[0] and "| close" not in per[1] and "abs n_ste=60.00" in per[1]
    assert "FAIL" in per[3] and "no grasp candidate" in per[3]
    assert S.main(["--root", str(tmp_path / "runs"), "t1"]) == 0 and S.main(["--root", str(tmp_path / "runs"), "--runs", "t1"]) == 0


def test_summarize_with_reference_ratios(tmp_path):
    import summarize as S
    t = tmp_path / "t2"
    _result(t / "E-0001", five_ratio=dict(FIVE, n_steps=0.9, geo_mean=0.8)); _result(t / "E-0002", five_ratio=dict(FIVE, n_steps=1.1, geo_mean=1.0))
    _result(t / "E-0003")                                                           # one scene without a reference in the same set
    x = S.set_row("t2", S.load(str(t)))                                             # a run-set directory given directly
    assert x["kind"] == "ratio" and x["med"]["n_steps"] == pytest.approx(1.0) and x["med"]["geo_mean"] == pytest.approx(0.9)
    assert S.sets(["empty"], tmp_path)[1].endswith("no result.json found")


# --------------------------------------------------------------------------------------------------------------- recipe_check.py
def _run(d: Path, acts, **kw):
    _result(d, **kw); np.savez(d / "log.npz", actions=acts, ee_post=np.cumsum(np.full((len(acts) + 1, 3), 0.002), axis=0))


@pytest.fixture
def recipe(tmp_path):
    acts = {f"L-X-01-{i:04d}": np.full((5 + i, 7), 0.1 * (i + 1), np.float32) for i in range(4)}
    ref = {e: (len(a), hashlib.sha256(a.tobytes()).hexdigest()) for e, a in acts.items()}
    (tmp_path / "ref.txt").write_text("".join(f"{e} {n} {h}\n" for e, (n, h) in ref.items()))
    return tmp_path, acts, ref


def test_recipe_check_uses_the_reference_of_the_architecture(recipe, capsys, monkeypatch):
    import recipe_check as RC
    tmp, acts, ref = recipe; rs = tmp / "runs" / "t"
    for e, a in acts.items():
        _run(rs / e, a + 1e-6)                                                      # the last bits of another architecture
    monkeypatch.setattr(RC, "REFERENCE", tmp / "ref.txt")
    assert RC.reference_file("riscv64") == tmp / "ref.txt"
    monkeypatch.setattr(RC.platform, "machine", lambda: "riscv64")
    assert RC.main(["t", "--runs-dir", str(tmp / "runs")]) == 1
    assert "note: no reference for riscv64 ships" in capsys.readouterr().out
    own = {e: (len(a), hashlib.sha256((a + 1e-6).astype(np.float32).tobytes()).hexdigest()) for e, a in acts.items()}
    (tmp / "ref.riscv64.txt").write_text("".join(f"{e} {n} {h}\n" for e, (n, h) in own.items()))
    assert RC.reference_file() == tmp / "ref.riscv64.txt" and RC.reference_file("aarch64") == tmp / "ref.txt"
    assert RC.main(["t", "--runs-dir", str(tmp / "runs")]) == 0
    out = capsys.readouterr().out
    assert "4 of 4 present, all present ones identical" in out and "note:" not in out
    assert RC.main(["t", "--runs-dir", str(tmp / "runs"), "--reference", str(tmp / "ref.txt")]) == 1    # an explicit file wins


def test_recipe_check_partial_and_full(recipe, capsys):
    import recipe_check as RC
    tmp, acts, ref = recipe; rs = tmp / "runs" / "smoke"
    assert RC.read_reference(tmp / "ref.txt") == ref
    code, lines = RC.check(rs, ref)
    assert code == 1 and lines[0].startswith("0 of 4 reference episodes present")   # nothing present is not a pass
    for e in list(acts)[:3]:
        _run(rs / e, acts[e])
    code, lines = RC.check(rs, ref)
    assert code == 0 and lines[0].startswith("3 of 4 present, all present ones identical") and "missing 1" in lines[1]
    code, lines = RC.check(rs, ref, require_all=True)
    assert code == 1 and lines[0].startswith("3 of 4 present, all present ones identical")
    argv = ["smoke", "--runs-dir", str(tmp / "runs"), "--reference", str(tmp / "ref.txt")]
    assert RC.main(argv) == 0 and RC.main(argv + ["--require-all"]) == 1
    (tmp / "three.txt").write_text("\n".join(list(acts)[:3]) + "\n")
    assert RC.main(argv + ["--episodes", str(tmp / "three.txt")]) == 0              # exactly these three: complete
    (tmp / "bad.txt").write_text("L-X-01-0003\nL-Q-99-0000\n")
    assert RC.main(argv + ["--episodes", str(tmp / "bad.txt")]) == 2
    capsys.readouterr()
    _run(rs / "L-X-01-0003", acts["L-X-01-0003"])
    assert RC.main(argv + ["--require-all"]) == 0 and "4 of 4 present, all present ones identical" in capsys.readouterr().out


def test_recipe_check_differences_and_failures(recipe):
    import recipe_check as RC
    tmp, acts, ref = recipe; rs = tmp / "runs" / "t"
    e0, e1, e2, e3 = list(acts)
    _run(rs / e0, acts[e0]); _run(rs / e1, acts[e1] + np.float32(1e-6)); _run(rs / e2, acts[e2], oracle_collided=True)
    code, lines = RC.check(rs, ref)
    assert code == 1 and lines[0] == "3 of 4 present: 2 identical to the reference, 1 different, 1 not successful / not collision-free"
    assert any(e1 in l for l in lines) and any(e2 in l and "failed" in l for l in lines)
    (rs / e3).mkdir(); (rs / e3 / "log.npz").write_bytes(b"truncated")
    code, lines = RC.check(rs, ref)
    assert code == 1 and "2 different" in lines[0] and "unreadable" in "\n".join(lines)


@pytest.mark.parametrize("script", ["recipe_check.py", "recipe_metrics.py", "summarize.py", "skills_table.py", "judge_failures.py",
                                    "failure_packet.py", "apply_remedies.py", "demo_video.py"])
def test_help_runs_without_pythonpath_and_writes_nothing(script, tmp_path):
    """`python scripts/<tool>.py --help` from any directory, without PYTHONPATH: usage text, exit 0, no file touched."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    before = (REPO / "docs" / "skills.md").stat().st_mtime_ns
    p = subprocess.run([sys.executable, str(REPO / "scripts" / script), "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.startswith("usage:"), p.stderr
    assert (REPO / "docs" / "skills.md").stat().st_mtime_ns == before and not list(tmp_path.iterdir())


def test_recipe_metrics_on_a_partial_set(recipe, capsys, monkeypatch):
    import recipe_metrics as RM
    tmp, acts, ref = recipe; rs = tmp / "runs" / "m"
    monkeypatch.setattr(RM, "REFERENCE", tmp / "ref.txt")
    assert RM.main(["m", str(tmp / "runs")]) == 1                                   # nothing there: a message, not a traceback
    assert "no run with metrics found" in capsys.readouterr().err
    m = dict(n_steps=5, avg_cartesian_jerk=3.0, sparc=-2.0, cartesian_path_length=0.5, orientation_path_length=0.2)
    e0, e1 = list(acts)[:2]
    _run(rs / e0, acts[e0], official=dict(generated=dict(metrics=m)))
    _result(rs / e1, success=False, accepted=False, official=None)                  # a planning rejection: no log.npz, no metrics
    assert RM.main(["m", str(tmp / "runs")]) == 0
    out = capsys.readouterr().out
    assert "n=1 ok=1 bit_identical=1" in out and "without_metrics=1" in out and e1 in out


# ---------------------------------------------------------------------------------------------------- recipe.sh / docker/run_sim.sh
def _stub_docker(tmp_path, body):
    b = tmp_path / "bin"; b.mkdir(exist_ok=True)
    (b / "docker").write_text("#!/usr/bin/env bash\n" + body); (b / "docker").chmod(0o755)
    return dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", LG_WORKSPACE=str(tmp_path / "ws"))


def test_recipe_sh_reports_failed_containers(tmp_path):
    eps = tmp_path / "eps.txt"; eps.write_text("L-O-01-0001\nL-O-02-0001\nL-O-03-0001\n")
    env = _stub_docker(tmp_path, 'echo "docker: Error response from daemon: no such image" >&2; exit 125\n')
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "2"], env=env, capture_output=True, text=True)
    assert p.returncode == 1 and "FAILED: 3 of 3 episodes left no result" in p.stdout and p.stdout.count("  FAILED   L-O-0") == 3
    assert "DONE" not in p.stdout
    # the second episode's container fails, the others print their result line
    env = _stub_docker(tmp_path, 'case "$*" in *L-O-02-0001*) echo "Traceback (most recent call last):"; exit 1;; esac\necho \'{"episode_id": "x", "success": true}\'\n')
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "1"], env=env, capture_output=True, text=True)
    assert p.returncode == 1 and "3 episodes to run" in p.stdout and "FAILED: 1 of 3 episodes" in p.stdout and p.stdout.count("  finished L-O-0") == 2
    env = _stub_docker(tmp_path, 'echo \'{"episode_id": "x", "success": true}\'\n')
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "1"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "1 episodes to run" in p.stdout and "finished L-O-02-0001" in p.stdout and "DONE: 1 episodes ran" in p.stdout
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "1"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "0 episodes to run" in p.stdout                    # resumable: nothing left
    assert subprocess.run([str(REPO / "scripts" / "recipe.sh"), "--help"], env=env, capture_output=True, text=True).returncode == 0


def test_recipe_sh_par_is_optional(tmp_path):
    """Without PAR the third argument belongs to generate.py; a word that is neither a number nor an option is refused."""
    eps = tmp_path / "eps.txt"; eps.write_text("L-O-01-0001\n")
    env = _stub_docker(tmp_path, 'echo "args: $*"\necho \'{"episode_id": "x", "success": true}\'\n')
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "--fail-retries", "5"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "8 in parallel" in p.stdout and "DONE: 1 episodes ran" in p.stdout, p.stdout + p.stderr
    assert (tmp_path / "ws" / "logs" / "t_L-O-01-0001.log").read_text().splitlines()[0].endswith("--fail-retries 5")
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "u", str(eps), "3", "--fail-retries", "5"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "3 in parallel" in p.stdout
    assert (tmp_path / "ws" / "logs" / "u_L-O-01-0001.log").read_text().splitlines()[0].endswith("--fail-retries 5")
    for bad in ("many", "0"):
        p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "v", str(eps), bad], env=env, capture_output=True, text=True)
        assert p.returncode == 2 and "PAR" in p.stderr and not (tmp_path / "ws" / "logs" / "v_L-O-01-0001.log").exists()


def test_recipe_sh_reads_windows_line_ends_and_refuses_an_empty_file(tmp_path):
    env = _stub_docker(tmp_path, 'echo \'{"episode_id": "x", "success": true}\'\n')
    eps = tmp_path / "eps.txt"; eps.write_bytes(b"L-O-01-0001\r\n\r\nL-O-02-0001\r\n")
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "2"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "2 episodes to run (2 in" in p.stdout and "DONE: 2 episodes ran, 2 reached the goal" in p.stdout
    assert sorted(f.name for f in (tmp_path / "ws" / "logs").iterdir()) == ["t_L-O-01-0001.log", "t_L-O-02-0001.log"]
    empty = tmp_path / "empty.txt"; empty.write_text("\n\n")
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "u", str(empty)], env=env, capture_output=True, text=True)
    assert p.returncode == 2 and "holds no episode id" in p.stderr


def test_recipe_sh_with_a_relative_workspace(tmp_path):
    """LG_WORKSPACE relative to the caller's directory: the logs land there, not under the checkout."""
    env = dict(_stub_docker(tmp_path, 'echo \'{"episode_id": "x", "success": true}\'\n'), LG_WORKSPACE="relws")
    eps = tmp_path / "eps.txt"; eps.write_text("L-O-01-0001\n")
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "1"], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0 and (tmp_path / "relws" / "logs" / "t_L-O-01-0001.log").exists() and not (REPO / "relws").exists()


def _docker_args(tmp_path, **env_over):
    env = _stub_docker(tmp_path, 'printf "%s\\n" "$@"\n'); env.update(env_over)
    for k in ("SIM_GPUS", "SIM_DOCKER_ARGS", "LG_LIBERO_HDF5", "LG_INITS", "LG_REFERENCE_DATASET", "LG_REFERENCE_ACTIONS", "LG_EXPORTED_ACTIONS"):
        if k not in env_over:
            env.pop(k, None)
    p = subprocess.run([str(REPO / "docker" / "run_sim.sh"), "python", "x.py", "a b"], env=env, capture_output=True, text=True)
    return p, p.stdout.split("\n")[:-1]


def test_run_sim_forwards_data_locations_and_gpu_flag(tmp_path):
    hdf5 = tmp_path / "my data" / "libero hdf5"; hdf5.mkdir(parents=True)              # a host path with spaces
    ra1 = tmp_path / "ra1"; ra1.mkdir(); ra2 = tmp_path / "ra 2"; ra2.mkdir()
    ws = tmp_path / "ws"; (ws / "inits" / "mine").mkdir(parents=True)
    p, a = _docker_args(tmp_path, LG_LIBERO_HDF5=str(hdf5), LG_INITS=str(ws / "inits" / "mine"), LG_REFERENCE_ACTIONS=f"{ra1}:{ra2}",
                        LG_REFERENCE_DATASET=str(REPO / "ops"), SIM_DOCKER_ARGS="--cpus 2")
    assert p.returncode == 0, p.stderr
    assert a[0] == "run" and a[a.index("--gpus") + 1] == "all" and a[-4:] == ["libero-generator-sim", "python", "x.py", "a b"]
    assert f"{hdf5}:/mnt/lg/libero_hdf5:ro" in a and "LG_LIBERO_HDF5=/mnt/lg/libero_hdf5" in a      # outside: read-only mount
    assert "LG_INITS=/work/inits/mine" in a and "LG_REFERENCE_DATASET=/work/libero_generator/ops" in a   # inside: rewritten, no mount
    assert f"{ra1}:/mnt/lg/reference_actions_0:ro" in a and f"{ra2}:/mnt/lg/reference_actions_1:ro" in a
    assert "LG_REFERENCE_ACTIONS=/mnt/lg/reference_actions_0:/mnt/lg/reference_actions_1" in a
    assert f"LG_HOST_WORKSPACE={ws}" in a and f"LG_HOST_CHECKOUT={REPO}" in a
    assert a[a.index("--cpus") + 1] == "2" and f"{ws}:/work" in a and (ws / "libero_generator").is_dir()
    p, a = _docker_args(tmp_path, SIM_GPUS="")                                       # empty: no --gpus argument
    assert p.returncode == 0 and "--gpus" not in a and not any(x.startswith("LG_INITS=") for x in a)
    p, a = _docker_args(tmp_path, SIM_GPUS="device=1")
    assert a[a.index("--gpus") + 1] == "device=1"
    p, a = _docker_args(tmp_path, LG_INITS=str(tmp_path / "nowhere"))
    assert p.returncode == 2 and "does not exist on the host" in p.stderr and a == []


def test_run_sim_usage_missing_image_and_verbose(tmp_path):
    env = _stub_docker(tmp_path, 'printf "%s\\n" "$@"\n')
    p = subprocess.run([str(REPO / "docker" / "run_sim.sh")], env=env, capture_output=True, text=True)
    assert p.returncode == 2 and p.stderr.startswith("usage: docker/run_sim.sh <command>") and p.stdout == ""
    p, a = _docker_args(tmp_path)
    assert p.returncode == 0 and a[0] == "run" and a[a.index("--entrypoint") + 1] == "" and "LG_VERBOSE" in a    # quiet: no banner
    p, a = _docker_args(tmp_path, LG_VERBOSE="1")
    assert p.returncode == 0 and "--entrypoint" not in a and "LG_VERBOSE" in a
    env = _stub_docker(tmp_path, 'if [ "$1" = image ]; then echo "Error: No such image" >&2; exit 1; fi\necho pulled\n')
    p = subprocess.run([str(REPO / "docker" / "run_sim.sh"), "true"], env=dict(env, SIM_IMAGE="no-such-image"), capture_output=True, text=True)
    assert p.returncode == 2 and p.stdout == ""                                     # docker run is never reached: nothing is pulled
    assert "no-such-image" in p.stderr


# ---------------------------------------------------------------------------------------------------------------- quiet
def test_quiet_sends_import_warnings_to_the_log_file(tmp_path):
    """runtime/quiet.py in a fresh process: a noisy import reaches the log file, not stderr;
    later stderr output is untouched; LG_VERBOSE=1 leaves everything on the terminal."""
    (tmp_path / "noisy_mod.py").write_text("import sys\nprint('IMPORT NOISE', file=sys.stderr)\n")
    code = ("import logging, sys\n"
            "from libero_generator.runtime import quiet as Q\n"
            "Q.NOISY_IMPORTS = ('noisy_mod', 'no_such_module_xyz')\n"
            "log = Q.quiet(); assert Q.quiet() == log\n"
            "logging.getLogger('other').warning('OTHER WARNING')\n"
            "print('OWN LINE', file=sys.stderr); print(log)\n")
    env = dict(os.environ, PYTHONPATH=f"{REPO / 'src'}:{tmp_path}", LG_WORKSPACE=str(tmp_path / "ws"))
    env.pop("LG_VERBOSE", None)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    log = tmp_path / "ws" / "logs" / "third_party.log"
    assert p.returncode == 0 and p.stdout.strip() == str(log), p.stderr
    assert "IMPORT NOISE" not in p.stderr and "OWN LINE" in p.stderr and "OTHER WARNING" in p.stderr
    text = log.read_text()
    assert text.startswith("== ") and "IMPORT NOISE" in text and "OWN LINE" not in text
    p = subprocess.run([sys.executable, "-c", code], env=dict(env, LG_VERBOSE="1"), capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "None" and "OWN LINE" in p.stderr
    assert log.read_text() == text                                                  # verbose: nothing more is logged
    env.pop("LG_WORKSPACE")                                                         # no workspace: dropped, still quiet
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "IMPORT NOISE" not in p.stderr and "OWN LINE" in p.stderr


def test_partial_reference_dataset_is_a_one_line_message(tmp_path, monkeypatch):
    from libero_generator.runtime import sources
    ref = tmp_path / "ref"; (ref / "meta").mkdir(parents=True)
    (ref / "meta" / "provenance.csv").write_text("episode_id,suite,task_name,demo,n_frames,fixture_file,action_sha256_exported\n"
                                                  "N-01-0000,libero_90,t,demo_0,5,f.npz,abc\n")
    monkeypatch.setattr(sources, "BUILD", ref); monkeypatch.setattr(sources, "EXPORTED_ACTIONS", tmp_path / "exp")
    eid = sorted(p.stem for p in sources.SCENES.glob("*.npz"))[0]                   # a shipped scene the csv does not list
    with pytest.raises(sources.ReferenceDataError, match=rf"provenance\.csv: no row with episode_id {eid} .*LG_REFERENCE_DATASET"):
        sources.shipped_scene(eid)
    with pytest.raises(sources.ReferenceDataError, match=r"exp/N-01-0000\.npy: the exported action sequence of episode N-01-0000 is missing"):
        sources._exported_actions("N-01-0000", "abc", 5)
    assert issubclass(sources.ReferenceDataError, LookupError)
    assert sources.LIBERO_HDF5 == Path(os.environ.get("LG_LIBERO_HDF5", sources.WS / "datasets/libero"))


# ---------------------------------------------------------------------------------------------------------------- skills_table.py
def test_skills_table_check_mode_writes_nothing(tmp_path, capsys):
    import skills_table as ST
    f = tmp_path / "skills.md"
    f.write_text("# x\n<!-- CATALOG:BEGIN -->\nold table\n<!-- CATALOG:END -->\ntail\n"); before = f.stat().st_mtime_ns
    assert ST.main(["--check", "--file", str(f)]) == 1 and f.read_text().count("old table") == 1 and f.stat().st_mtime_ns == before
    assert ST.main(["--file", str(f)]) == 0 and "old table" not in f.read_text() and "### Skills" in f.read_text()
    after = f.stat().st_mtime_ns
    assert ST.main(["--check", "--file", str(f)]) == 0 and ST.main(["--file", str(f)]) == 0 and f.stat().st_mtime_ns == after
    g = tmp_path / "plain.md"; g.write_text("no markers\n")
    assert ST.main(["--check", "--file", str(g)]) == 2


# ------------------------------------------------------------------------------------------------------------- paths of the loop
def test_container_path_mapping(monkeypatch):
    import _repo
    monkeypatch.setenv("LG_HOST_WORKSPACE", "/data/ws"); monkeypatch.setenv("LG_HOST_CHECKOUT", "/src/lg")
    assert _repo.host_path("/work/fp/judge/x/verdict.json") == "/data/ws/fp/judge/x/verdict.json"
    assert _repo.host_path("/work/libero_generator/examples/a/a.bddl") == "/src/lg/examples/a/a.bddl"
    assert _repo.host_path("/elsewhere/x") is None
    assert "`/data/ws/<x>`" in _repo.path_note() and "`/src/lg/<x>`" in _repo.path_note()
    monkeypatch.delenv("LG_HOST_WORKSPACE"); monkeypatch.delenv("LG_HOST_CHECKOUT")
    assert _repo.host_path("/work/fp/x") is None and "<workspace>/<x>" in _repo.path_note()
    assert str(REPO / "src") in [str(Path(p).resolve()) for p in sys.path if p]


# ----------------------------------------------------------------------------------------------------------------------------- viz
def test_viz_without_reference(tmp_path, monkeypatch, capsys):
    """A run made without a reference dataset: compare() says so instead of failing on a missing key, the CLI skips --compare, and
    the analysis video's footer and speed panel are built without the reference."""
    pytest.importorskip("matplotlib"); pytest.importorskip("imageio")
    from libero_generator.viz import episode as V
    run = tmp_path / "E-0001"
    r = _result(run, target="mug_1", ours=dict(close_step=30, path_m=0.4, mean_jerk=3.2), grasp_ok=True, lift_ok=True, replay_dev_mm=0.01)
    assert V.has_reference(run) is False
    with pytest.raises(ValueError, match="no reference recording"):
        V.compare(run)
    (run / "ref_agentview.npy").write_bytes(b"")                                    # frames alone are not enough: the statistics are null
    assert V.has_reference(run) is False
    (run / "result.json").write_text(json.dumps(dict(r, reference=dict(close_step=40, path_m=0.5, mean_jerk=5.0))))
    assert V.has_reference(run) is True
    (run / "ref_agentview.npy").unlink(); (run / "result.json").write_text(json.dumps(r))
    done = []
    monkeypatch.setattr(V, "still", lambda d: done.append("still")); monkeypatch.setattr(V, "video", lambda d: done.append("video"))
    monkeypatch.setattr(V, "compare", lambda d, **k: done.append("compare"))
    monkeypatch.setattr(V, "load", lambda d: ({}, r)); monkeypatch.setattr(sys, "argv", ["viz.py", str(run), "--compare"])
    V.main()
    assert done == ["still", "video"] and "--compare skipped" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------- options given more than once
class _Parsed(Exception):
    pass


@pytest.mark.parametrize("script", ["generate.py", "make_demos.py"])
def test_a_second_set_adds_to_the_first(script, monkeypatch):
    """recipe.sh puts the configuration into one --set and appends the caller's arguments: a later --set must not replace it."""
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location(script[:-3] + "_cli", REPO / "scripts" / script)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    real = argparse.ArgumentParser.parse_args

    def parse(self, args=None, namespace=None):
        raise _Parsed(real(self, args, namespace))
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse)
    argv = ["--set", "a=1", "b=2", "--set-task", "T:x=1", "--set", "c=3", "--set-task", "T:y=2"]
    monkeypatch.setattr(sys, "argv", [script, "--episodes", "E", "--tag", "t"] + argv)
    with pytest.raises(_Parsed) as e:
        m.main() if script == "generate.py" else m.main(["--bddl", "t.bddl", "--inits", "i", "--out", "o"] + argv)
    a = e.value.args[0]
    assert a.set == ["a=1", "b=2", "c=3"] and a.set_task == ["T:x=1", "T:y=2"]


def test_recipe_sh_passes_extra_options_and_keeps_the_whole_log(tmp_path):
    eps = tmp_path / "eps.txt"; eps.write_text("L-O-01-0001\n")
    env = _stub_docker(tmp_path, '[ "$1" = image ] && exit 0\nprintf "%s\\n" "$@"\necho "refused: not a JSON line"\n')
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "t", str(eps), "1", "--set", "rb_grasp=(0.003,0,0,0)"], env=env,
                       capture_output=True, text=True)
    log = (tmp_path / "ws" / "logs" / "t_L-O-01-0001.log").read_text()
    assert p.returncode == 1 and "refused: not a JSON line" in log                  # the cause is in the log the message names
    a = log.split("\n")
    first = (REPO / "ops" / "recipe" / "options.txt").read_text().split()[0]
    assert first in a and "rb_grasp=(0.003,0,0,0)" in a and a.index(first) < a.index("rb_grasp=(0.003,0,0,0)")
    env = _stub_docker(tmp_path, 'echo \'{"episode_id": "x", "success": false}\'\n')
    p = subprocess.run([str(REPO / "scripts" / "recipe.sh"), "u", str(eps), "1"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "DONE: 1 episodes ran, 0 reached the goal" in p.stdout


def test_run_sim_names_the_docker_failure_and_mounts_inits_writable(tmp_path):
    env = _stub_docker(tmp_path, 'if [ "$1" = image ]; then echo "permission denied while trying to connect to the Docker daemon socket" >&2; exit 1; fi\n')
    p = subprocess.run([str(REPO / "docker" / "run_sim.sh"), "true"], env=env, capture_output=True, text=True)
    assert p.returncode == 2 and "permission denied" in p.stderr and "does not exist on this machine" not in p.stderr
    import shutil
    bare = tmp_path / "bare"; bare.mkdir()                                          # the tools the script needs, and no docker
    for tool in ("dirname", "mkdir"):
        (bare / tool).symlink_to(shutil.which(tool))
    p = subprocess.run(["/bin/bash", str(REPO / "docker" / "run_sim.sh"), "true"], env=dict(env, PATH=str(bare)), capture_output=True, text=True)
    assert p.returncode == 2 and "docker is not installed" in p.stderr
    inits = tmp_path / "elsewhere"; inits.mkdir()
    p, a = _docker_args(tmp_path, LG_INITS=str(inits))
    assert p.returncode == 0 and f"{inits}:/mnt/lg/inits:rw" in a and "LG_INITS=/mnt/lg/inits" in a


# ------------------------------------------------------------------------------------------------- _repo.output_path
def test_output_path_inside_the_container(monkeypatch, tmp_path):
    """Inside docker/run_sim.sh a path that is not on a mounted directory is refused; a host path of the workspace is mapped."""
    import _repo
    assert _repo.output_path("/tmp/x") == Path("/tmp/x") and _repo.output_path("demos/x") == Path("demos/x")   # outside: unchanged
    monkeypatch.setattr(_repo, "in_container", lambda: True); monkeypatch.delenv("LG_ALLOW_CONTAINER_OUT", raising=False)
    monkeypatch.setenv("LG_HOST_WORKSPACE", "/data/ws"); monkeypatch.setenv("LG_HOST_CHECKOUT", "/src/lg")
    mounts = {"/work": ("/work", "ext4"), "/tmp": ("/tmp", "tmpfs"), "/mnt/lg/inits": ("/mnt/lg/inits", "xfs")}
    monkeypatch.setattr(_repo, "_mount_of", lambda p: next((v for k, v in mounts.items() if str(p) == k or str(p).startswith(k + "/")), ("/", "overlay")))
    monkeypatch.setattr(Path, "exists", lambda self: str(self) in ("/", "/work", "/tmp", "/mnt/lg/inits", "/home"))
    assert _repo.output_path("/work/demos/x") == Path("/work/demos/x") and _repo.output_path("/mnt/lg/inits/a") == Path("/mnt/lg/inits/a")
    assert _repo.output_path("/data/ws/demos/x") == Path("/work/demos/x")
    assert _repo.output_path("/src/lg/workspace2/x") == Path("/work/libero_generator/workspace2/x")
    assert _repo.output_path("rel/x") == Path("rel/x")
    with pytest.raises(_repo.OutputPathError, match=r"--out /tmp/demos: .*temporary filesystem.*/work/<x> is /data/ws/<x> on the host"):
        _repo.output_path("/tmp/demos")
    with pytest.raises(_repo.OutputPathError, match=r"--video-out /home/me/demos: .*container's own filesystem"):
        _repo.output_path("/home/me/demos", "--video-out")
    monkeypatch.setenv("LG_ALLOW_CONTAINER_OUT", "1")
    assert _repo.output_path("/tmp/demos") == Path("/tmp/demos")
