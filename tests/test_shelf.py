"""Pure helpers of primitives/pick_and_place/shelf.py, and the flag's default (off)."""
import numpy as np

from libero_generator.common.rotation import log_rot
from libero_generator.primitives.pick_and_place import shelf as SH
from libero_generator.primitives.pick_and_place.params import CtrlParams


def test_flag_off_by_default():
    assert CtrlParams().shelf_side is False


def test_frame_is_a_rotation():
    f = np.array([1.0, 0.0, 0.0]); a = np.array([0.0, -np.sqrt(0.5), -np.sqrt(0.5)])
    X = SH._frame(f, a)
    assert np.allclose(X.T @ X, np.eye(3)) and np.isclose(np.linalg.det(X), 1.0)
    X0 = SH._frame(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0]))
    M = X @ X0.T                                                         # maps the start's (finger, approach) onto (f, a)
    assert np.allclose(M @ np.array([0.0, 1.0, 0.0]), f) and np.allclose(M @ np.array([0.0, 0.0, -1.0]), a)
    assert np.linalg.norm(log_rot(M)) > 0


def test_thin():
    P = np.arange(30).reshape(10, 3)
    assert len(SH._thin(P, 4)) == 4 and len(SH._thin(P, 20)) == 10


def test_place_flag_off_by_default():
    from libero_generator.primitives.insert.params import CtrlParams as InsertCtrl
    c = InsertCtrl()
    assert c.shelf_place is False and c.stacked_preshape is False
    assert CtrlParams().shelf_no_fallback is False
