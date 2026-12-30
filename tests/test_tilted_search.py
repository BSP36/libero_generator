"""Tilted grasp search cost: the pruned posed clearance, the memoised release sweep
and the lazy lateral-offset search must return exactly what the plain implementation returns (same floats, same binding,
same goals in the same order)."""
from dataclasses import replace

import numpy as np
import pytest

from libero_generator.common import posed
from libero_generator.common.rotation import rodrigues
from libero_generator.primitives.insert import tilted as T
from libero_generator.primitives.insert.enclosure import enclosure_from_boxes
from libero_generator.primitives.insert.params import CtrlParams


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _scene(open_x=0.12, depth=0.10, ceil=0.072):
    """A microwave-like box open toward -y (interior 2 x open_x wide, z +-ceil about 1.016), a door panel standing in front
    of the hinge side and a few far boxes; obstacles as posed.obstacles builds them."""
    walls = [_box([-open_x - 0.03, -0.08, -0.09], [-open_x, depth + 0.02, 0.09]), _box([open_x, -0.08, -0.09], [open_x + 0.03, depth + 0.02, 0.09]),
             _box([-open_x, depth, -0.09], [open_x, depth + 0.02, 0.09]), _box([-open_x, -0.08, -0.09], [open_x, depth, -ceil]),
             _box([-open_x, -0.08, ceil], [open_x, depth, 0.09])]
    pos = np.array([0.0, 0.0, 1.016])
    E = enclosure_from_boxes(pos, np.eye(3), np.array([open_x + 0.02, 0.08, ceil - 0.012]), [w + pos for w in walls])
    door = _box([-open_x - 0.06, -0.30, -0.09], [-open_x - 0.04, -0.08, 0.09]) + pos
    far = [_box([0.4, 0.3, -0.2], [0.5, 0.4, 0.0]) + pos, _box([-0.6, -0.5, -0.2], [-0.5, -0.4, -0.15]) + pos,
           _box([-0.8, -0.8, -0.25], [0.8, 0.8, -0.2]) + pos]
    C, Ex, H, K = [], [], [], []
    for i, b in enumerate(walls + [door] + far):
        bw = b + pos if i < len(walls) else b
        c, e, h = posed.obb(bw); C.append(c); Ex.append(e); H.append(h); K.append(f"box{i}")
    return E, (np.array(C), np.array(Ex), np.array(H), K)


def _hand(rng, n=1500):
    """A 20 x 6 x 10 cm hand shell (surface samples) and two finger blocks below it, part frame at the site."""
    u = rng.uniform(-1, 1, (n, 3)); ax = rng.integers(0, 3, n); u[np.arange(n), ax] = np.sign(u[np.arange(n), ax])
    shell = u * np.array([0.10, 0.03, 0.05]) + np.array([0.0, 0.0, 0.09])
    f1 = rng.uniform(-1, 1, (200, 3)) * np.array([0.008, 0.01, 0.025]) + np.array([0.03, 0.0, 0.02])
    f2 = f1 * np.array([-1.0, 1.0, 1.0])
    return [("hand:mesh", shell), ("finger1", f1), ("finger2", f2)]


def test_pruned_clearance_random_exact():
    rng = np.random.default_rng(20261109)
    for trial in range(200):
        nb = int(rng.integers(1, 50)); C = rng.uniform(-0.3, 0.3, (nb, 3))
        E = np.array([rodrigues(rng.normal(size=3)) for _ in range(nb)])
        H = rng.uniform(0.001, 0.08 if trial % 2 else 0.01, (nb, 3))         # odd: overlapping boxes (0 distance ties), even: gaps
        obs = (C, E, H, [f"b{i}" for i in range(nb)])
        parts = [(f"p{i}", rng.uniform(-0.1, 0.1, (int(rng.integers(1, 300)), 3))) for i in range(int(rng.integers(1, 4)))]
        if trial % 5 == 0:
            parts.append(("dup", parts[0][1][:7].copy()))                      # duplicated points: equal distances
        pc = posed.PointClusters(parts, cell=float(rng.choice([0.004, 0.02, 0.06])))
        K = int(rng.integers(1, 5)); P = rng.uniform(-0.2, 0.2, (K, 3))
        Rs = np.array([rodrigues(rng.normal(size=3)) for _ in range(K)]); R0 = rodrigues(rng.normal(size=3))
        a = posed.path_clearance(P, Rs, R0, parts, obs, every=1 + trial % 2)
        b = posed.path_clearance_pruned(P, Rs, R0, pc, obs, every=1 + trial % 2)
        assert a[0] == b[0] and a[1] == b[1], (trial, a, b)


def test_pruned_clearance_empty_obstacles():
    pc = posed.PointClusters([("a", np.zeros((3, 3)))])
    obs = (np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)), [])
    assert posed.path_clearance_pruned(np.zeros((1, 3)), np.eye(3)[None], np.eye(3), pc, obs) == \
        posed.path_clearance(np.zeros((1, 3)), np.eye(3)[None], np.eye(3), [("a", np.zeros((3, 3)))], obs)


def _sweep_args(rng, tilt_deg, dz=0.0):
    E, obs = _scene()
    parts = _hand(rng)
    Rc = rodrigues(np.array([1.0, 0.0, 0.0]) * np.radians(tilt_deg))      # the hand (above the site) leans out of the opening (-y)
    r_c = np.array([0.0, 0.045, 0.0]); h_rel = np.array([0.0, -0.01, 0.0])
    z_carry = 1.016 + dz; z_rel = 1.016 - 0.03 + dz
    return E, Rc, r_c, 0.04, z_carry, z_rel, h_rel, parts, np.eye(3), obs


@pytest.mark.parametrize("tilt", [0.0, 30.0, 45.0, 60.0])
@pytest.mark.parametrize("lat", [0.0, 0.02, -0.03])
@pytest.mark.parametrize("dz", [-0.03, 0.0, 0.03])
def test_release_sweep_pruned_equals_plain(tilt, lat, dz):
    rng = np.random.default_rng(int(tilt) * 7 + 3)
    for c in (CtrlParams(), replace(CtrlParams(), hand_margin=0.012), replace(CtrlParams(), hand_margin=0.0, body_inside=0.005)):
        args = _sweep_args(rng, tilt, dz)
        a = T._release_goals_sweep(*args, c, lat, pruned=False)
        b = T._release_goals_sweep(*args, c, lat, pruned=True)
        assert len(a) == len(b)
        for (sa, ia), (sb, ib) in zip(a, b):
            assert np.array_equal(sa, sb) and ia == ib


def test_release_sweep_nonempty_case_covered():
    """The synthetic scene has sweeps that stop on the hand margin after some goals (the case the prune must preserve)."""
    rng = np.random.default_rng(1)
    out = [T._release_goals_sweep(*_sweep_args(rng, t, dz), CtrlParams(), pruned=False) for t in (30.0, 45.0, 60.0) for dz in (-0.03, 0.0, 0.03)]
    assert all(len(g) >= 10 for g in out)                                     # goals, then a stop
    assert all(g[-1][1]["hand_clear_mm"] >= 6.0 for g in out)
    inside = [g[-1][1]["handle_inside_mm"] for g in out]
    assert min(inside) < 5.0 < max(inside)                                    # door_margin met in some, missed in others


def test_release_goals_memo_exact_and_copied():
    T._GOALS_CACHE.clear()
    rng = np.random.default_rng(5); args = _sweep_args(rng, 45.0); c = CtrlParams()
    ref = T._release_goals_sweep(*args, c, 0.0, pruned=False)
    g1 = T._release_goals(*args, c); n = len(T._GOALS_CACHE)
    g2 = T._release_goals(*args, c)
    assert len(T._GOALS_CACHE) == n == 1
    for g in (g1, g2):
        assert len(g) == len(ref) and all(np.array_equal(s, r) and i == ri for (s, i), (r, ri) in zip(g, ref))
    if g1:
        g1[0][0][0] += 1.0; g1[0][1]["depth"] = -1                          # callers' copies do not reach the memo
        g3 = T._release_goals(*args, c)
        assert np.array_equal(g3[0][0], ref[0][0]) and g3[0][1] == ref[0][1]
    T._release_goals(*args, replace(c, hand_margin=c.hand_margin + 1e-9))   # any input change is a new key
    args2 = list(args); args2[4] = args[4] + 1e-12
    T._release_goals(*args2, c)
    assert len(T._GOALS_CACHE) == 3


@pytest.mark.parametrize("shifts", [(), (0.01, 0.02, -0.01, 0.2), (0.2, -0.2), (0.03,)])
@pytest.mark.parametrize("door", [-0.5, 0.005, 0.02, 0.5])
def test_release_goals_lazy_equals_candidates_first(shifts, door):
    rng = np.random.default_rng(11)
    for tilt, dz in ((30.0, 0.0), (45.0, 0.0), (60.0, 0.0), (60.0, 0.03)):
        args = _sweep_args(rng, tilt, dz)
        c = replace(CtrlParams(), tilt_lat_shifts=shifts, door_margin=door)
        a = T.release_candidates(*args, c)[0]
        b = T.release_goals(*args, c)
        assert len(a) == len(b) and all(np.array_equal(sa, sb) and ia == ib for (sa, ia), (sb, ib) in zip(a, b))
