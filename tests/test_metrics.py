"""The episode metrics on fixed random episodes: the values are pinned, so a change to a formula fails here."""
import math

import numpy as np
import pytest

from libero_generator import metrics as M

PINNED = {
    (0, 4): {'cartesian_path_length': 0.01529811664859021, 'joint_path_length': 0.05683981376892004, 'orientation_path_length': 7.918592887119649, 'avg_cartesian_jerk': 165.6621365883741, 'rms_cartesian_jerk': 165.6621365883741, 'avg_joint_jerk': 481.93386940754345, 'rms_joint_jerk': 481.93386940754345, 'sparc': -1.6759427257104624},
    (1, 37): {'cartesian_path_length': 0.19897572898327365, 'joint_path_length': 0.8474572881788875, 'orientation_path_length': 79.24356331170858, 'avg_cartesian_jerk': 104.2806483995673, 'rms_cartesian_jerk': 113.75851574522163, 'avg_joint_jerk': 420.59533089775897, 'rms_joint_jerk': 442.88740211774893, 'sparc': -3.718985394452263},
    (2, 150): {'cartesian_path_length': 0.9787054543620646, 'joint_path_length': 3.8442763157271447, 'orientation_path_length': 317.3471605755795, 'avg_cartesian_jerk': 131.64973453165607, 'rms_cartesian_jerk': 141.18647880970607, 'avg_joint_jerk': 518.7830435684285, 'rms_joint_jerk': 533.954823220996, 'sparc': -4.687421011999749},
    (3, 299): {'cartesian_path_length': 1.9009340883275747, 'joint_path_length': 7.704993103243132, 'orientation_path_length': 666.1105515633176, 'avg_cartesian_jerk': 125.59778521276618, 'rms_cartesian_jerk': 136.14917370065925, 'avg_joint_jerk': 490.3132683752049, 'rms_joint_jerk': 509.7473775206188, 'sparc': -4.847344305207578},
}


def _episode(seed, n):
    rng = np.random.default_rng(seed)
    ee = np.cumsum(rng.normal(0, 0.004, (n, 3)), 0) + [0, 0, 0.3]
    jp = np.cumsum(rng.normal(0, 0.01, (n, 7)), 0)
    q = rng.normal(0, 1, (n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return ee, jp, q


@pytest.mark.parametrize("seed,n", sorted(PINNED))
def test_episode_metrics_are_the_pinned_values(seed, n):
    ee, jp, q = _episode(seed, n)
    want = dict(PINNED[(seed, n)]); sparc = want.pop("sparc")
    got = M.episode_metrics(ee, jp, q, n)
    assert set(got) == set(want) and all(got[k] == pytest.approx(want[k], rel=1e-9) for k in want)
    assert M.compute_sparc(ee) == pytest.approx(sparc, rel=1e-9)


def test_short_episode_has_no_metrics():
    ee, jp, q = _episode(4, 3)
    assert M.episode_metrics(ee, jp, q, 3) is None
    assert M.compute_sparc(_episode(5, 2)[0]) == pytest.approx(-1.204681090402036, rel=1e-9)


def test_collision_rule():
    assert M.COLLISION_THRESHOLD_M == 0.001
    assert not M.collision({"a": 0.001}) and M.collision({"a": 0.0010001})


def test_proxy_is_gated():
    m = {"n_steps": 100, "avg_cartesian_jerk": 1.0, "sparc": -2.0, "cartesian_path_length": 1.0, "orientation_path_length": 0.3}
    assert M.proxy_score(False, False, m, m) == 0.0 and M.proxy_score(True, True, m, m) == 0.0
    assert abs(M.proxy_score(True, False, m, m) - 1.0) < 1e-12
