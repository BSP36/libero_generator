"""The final withdrawal profile (sequences/platestill.py) and the flags' defaults (off)."""
import numpy as np

from libero_generator.sequences.composer import SequenceParams
from libero_generator.sequences.platestill import final_rise


def test_defaults_off():
    assert SequenceParams().ps_final_rise == 0.0


def test_final_rise_profile():
    L = final_rise(np.zeros(3), 0.002, 0.04, 0.003, 0.0013)
    v = np.diff(L[:, 2])
    assert abs(L[-1, 2] - 0.04) < 1e-9 and np.allclose(L[:, :2], 0.0)
    assert v.min() >= -1e-9 and v.max() <= 0.003 + 1e-9 and abs(v[0] - 0.002) < 5e-4 and abs(v[-1]) < 2e-4
    assert final_rise(np.zeros(3), 0.0, 0.0, 0.003, 0.0013) is None
