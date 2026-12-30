"""Scene spread (runtime/spread.py): distance, auto floor, greedy max-min order."""
import numpy as np
import pytest

from libero_generator.runtime.spread import MaxMin, auto_floor, dist_to, nearest, spacing


def _scenes(xs):
    """One-object scenes at x (mm), y = 0."""
    return np.array([[[x / 1000, 0.0]] for x in xs])


def test_distance_is_linf_over_objects_mm():
    a = np.array([[0.0, 0.0], [0.10, 0.20]])
    b = np.array([[0.003, -0.001], [0.10, 0.212]])
    assert dist_to(b[None], a)[0] == pytest.approx(12.0)


def test_auto_floor_half_median_nn():
    # demo nearest neighbours: 10, 10, 20 (the third demo is 20 mm from the second) -> median 10 -> floor 5
    assert auto_floor(_scenes([0, 10, 30])) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        auto_floor(_scenes([0]))


def test_maxmin_order_starts_farthest_from_anchors_and_spreads():
    pool = _scenes([1, 2, 50, 51, 100, 99])
    mm = MaxMin(pool, _scenes([0]), floor_mm=5.0)
    order = []
    while (i := mm.next()) is not None:
        mm.accept(i); order.append(i)
    # 100 first (farthest from the demo at 0), then 50 (midpoint), then the rest only where >= 5 mm from all chosen
    assert order[:2] == [4, 2]
    assert 5 not in order and 3 not in order and 1 not in order   # 99 / 51 / 2 are within 5 mm of a chosen scene or the demo
    assert sorted(order) == [2, 4]
    assert 0 not in order                                        # 1 mm from the demo: below the floor


def test_reject_does_not_block_neighbours():
    pool = _scenes([103, 100, 50])
    mm = MaxMin(pool, _scenes([0]), floor_mm=5.0)
    i = mm.next(); assert i == 0
    mm.reject(i)                                   # a failed settle check: its 3 mm neighbour stays available
    assert mm.next() == 1
    mm.accept(1)
    assert mm.next() == 2


def test_floor_against_anchors_and_exhaustion():
    pool = _scenes([2, 4])
    mm = MaxMin(pool, _scenes([0, 6]), floor_mm=5.0)
    assert mm.next() is None and mm.blocked() == 2


def test_spacing():
    kept = _scenes([0, 10, 40])
    assert list(spacing(kept)) == pytest.approx([10, 10, 30])
    assert list(spacing(kept, _scenes([38]))) == pytest.approx([10, 10, 2])
    assert list(nearest(kept, np.zeros((0, 1, 2)))) == [np.inf] * 3
