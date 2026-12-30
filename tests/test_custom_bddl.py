"""A sampled-scene npz whose suite is an absolute directory reads its BDDL there."""
import numpy as np

from libero_generator.runtime import sources


def _npz(path, suite, task):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, init_state=np.zeros(5), fixture_names=np.asarray(["floor"]), fixture_pos=np.zeros((1, 3)),
             fixture_quat=np.array([[1.0, 0, 0, 0]]), suite=suite, task_name=task)


def test_absolute_suite(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "SAMPLED", tmp_path / "inits")
    bdir = tmp_path / "custom_bddl" / "libero_object"
    _npz(tmp_path / "inits/1/O-01/0000.npz", str(bdir), "c_task")
    s = sources.scene("R1-O-01-0000")
    assert s.suite == str(bdir) and s.bddl_path == bdir / "c_task.bddl" and s.task_name == "c_task"


def test_relative_suite_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "SAMPLED", tmp_path / "inits")
    _npz(tmp_path / "inits/1/S-01/7.npz", "libero_spatial", "t")
    assert sources.scene("R1-S-01-7").bddl_path == sources.LIBERO_ROOT / "bddl_files/libero_spatial/t.bddl"
