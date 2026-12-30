"""skills/bridge.py: the quintic matches position, velocity and acceleration at both ends; the time warp is monotone with unit
rate at both ends; a splice keeps the reference outside the window and shortens it by q2 - q1 - n; options default off."""
import numpy as np

from libero_generator.common.timing import mj
from libero_generator.skills import bridge as B


def _ref():
    t = np.arange(61) / 60.0
    up = 0.04 * mj(np.clip(t / 0.3, 0, 1))                      # a lift, then a horizontal move starting before it ends
    side = 0.25 * mj(np.clip((t - 0.2) / 0.8, 0, 1))
    return np.c_[side, 0 * t, up]


def test_quintic_end_conditions():
    p0, v0, a0 = np.array([0.0, 0, 0]), np.array([0.0, 0, 0.004]), np.array([0.0, 0, -0.0005])
    p1, v1, a1 = np.array([0.03, 0, 0.01]), np.array([0.005, 0, 0.0]), np.array([0.0003, 0, 0.0])
    n, N = 12, 6000
    Q = B.quintic(p0, v0, a0, p1, v1, a1, n)
    assert np.allclose(Q[0], p0) and np.allclose(Q[-1], p1)
    k = n / N                                                   # the same curve on a fine grid (per fine step: v x k, a x k^2)
    Qf = B.quintic(p0, v0 * k, a0 * k * k, p1, v1 * k, a1 * k * k, N)
    assert np.allclose(Qf[::N // n], Q, atol=1e-12)
    assert np.allclose((Qf[1] - Qf[0]) / k, v0, atol=1e-5) and np.allclose((Qf[-1] - Qf[-2]) / k, v1, atol=1e-5)
    acc0 = (Qf[2] - 2 * Qf[1] + Qf[0]) / k ** 2; acc1 = (Qf[-1] - 2 * Qf[-2] + Qf[-3]) / k ** 2
    assert np.allclose(acc0, a0, atol=2e-5) and np.allclose(acc1, a1, atol=2e-5)


def test_warp_monotone_unit_ends():
    for D, n in [(22, 19), (20, 10), (9, 5)]:
        x = B.warp(D, n)
        assert x[0] == 0.0 and abs(x[-1] - D) < 1e-9
        assert np.all(np.diff(x) > 0)
        fine = B.warp(D * 1000, n * 1000) / 1000                    # the same warp on a fine grid: unit rate at both ends
        assert abs((fine[1] - fine[0]) * 1000 - 1.0) < 0.01 and abs((fine[-1] - fine[-2]) * 1000 - 1.0) < 0.01


def test_splice_keeps_outside():
    P = _ref(); R = np.repeat(np.eye(3)[None], len(P), 0)
    P2, R2 = B.splice(P, R, 15, 30, 11)
    assert len(P2) == len(P) - (30 - 15 - 11)
    assert np.allclose(P2[:16], P[:16]) and np.allclose(P2[15 + 11:], P[30:])
    assert R2.shape == (len(P2), 3, 3)


def test_defaults_off():
    from libero_generator.primitives.pick_and_place.params import CtrlParams
    from libero_generator.sequences.composer import SequenceParams
    assert CtrlParams().approach_bridge == ()
    assert SequenceParams().lead_in_at_release is False
