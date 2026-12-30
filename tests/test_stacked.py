"""Pure helpers of primitives/pick_and_place/stacked.py, and the flags' defaults (off)."""
import numpy as np

from libero_generator.common.scene import Q_OPEN
from libero_generator.primitives.pick_and_place import stacked as ST
from libero_generator.primitives.pick_and_place.params import CtrlParams


def test_flags_off_by_default():
    c = CtrlParams()
    assert c.stacked_preshape is False and c.stacked_support3d is False
    assert c.stacked_inner_short is False and c.stacked_face_pitch is False and c.stacked_unload == 0.0 and c.stacked_pad_up == 0.0 and c.stacked_inner_first is False and c.stacked_target_clear == 0.0


def test_preshape_options():
    o = ST.preshape_options(0.0399)
    assert [n for _, n, _ in o] == [0, 1, 2, 3] and all(s < 0 for s, _, _ in o)
    assert [n for _, n, _ in ST.preshape_options(0.077)] == [1, 2]
    assert ST.preshape_options(0.060) == []


def test_finger_q_for():
    assert np.isclose(ST.finger_q_for(0.040, 0.02, 0.040), Q_OPEN)          # no extra opening
    assert np.isclose(Q_OPEN - ST.finger_q_for(0.040, 0.02, 0.057), 0.0085)  # per finger: half the gap change


def test_preshape_command():
    class C:
        preshape = dict(cmd=-1.0, steps=2, gap=0.057, k0=None)
    c = C()
    assert [ST.preshape_command(c, k) for k in range(5, 10)] == [-1.0, -1.0, 0.0, 0.0, 0.0]


def _box_corners(c, R, h):
    """8 corners in geom_world_box order (x slowest): index 4 - 0 along axis 0, 2 - 0 along axis 1, 1 - 0 along axis 2."""
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out.append(c + R @ (np.array([sx, sy, sz]) * h))
    return np.array(out)


def test_plate_slabs_finds_the_rim_ring():
    from libero_generator.common.rotation import rodrigues
    from libero_generator.common.scene import Body
    cs = [_box_corners(np.array([0.0, 0.0, 0.002]), np.eye(3), np.array([0.03, 0.03, 0.002]))]   # base disc
    for k in range(9):
        th = 2 * np.pi * k / 9; u = np.array([np.cos(th), np.sin(th), 0.0])
        R = rodrigues(np.cross([0.0, 0.0, 1.0], u) * np.radians(-20.0))   # long axis rising outward 20 deg
        Rz = rodrigues(np.array([0.0, 0.0, th]))
        cs.append(_box_corners(0.05 * u + np.array([0.0, 0.0, 0.01]), R @ Rz, np.array([0.0285, 0.019, 0.0025])))
    C = np.vstack(cs)
    B = Body("plate", C.min(0), C.max(0), C, list(range(10)))
    sl = ST.plate_slabs(B, np.zeros(2))
    assert len(sl) == 9
    for (c, n, a, w, ht, hl, hw) in sl:
        assert n[2] > 0.9 and np.isclose(ht, 0.0025) and np.isclose(hl, 0.0285) and float(a[:2] @ c[:2]) > 0
