"""Hanging model of a rim-held flat object (pick_and_place.place.hang_corners, G-06's plate)."""
import numpy as np

from libero_generator.primitives.pick_and_place.place import hang_corners


def _box(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def test_centre_hangs_below_site_and_slips():
    # a 137 x 138 x 19 mm plate held at its +y rim: the site 57 mm from the centre, 17 mm above it
    cor = _box((-0.0685, -0.126, -0.026), (0.0685, 0.012, -0.007))
    c0 = 0.5 * (cor.min(0) + cor.max(0))
    out, pts = hang_corners(cor, 0.015, c0[None])
    c1 = 0.5 * (out.min(0) + out.max(0))
    assert np.allclose(pts[0, :2], 0.0, atol=1e-9)                       # centre straight below the site
    assert np.isclose(pts[0, 2], -np.linalg.norm(c0[1:]) - 0.015)        # at its distance, lowered by the slip
    assert np.allclose(c1, pts[0])
    assert np.isclose(np.ptp(out[:, 0]), 0.137)                          # the extent along the pinch axis is kept
    assert np.ptp(out[:, 1]) < 0.06 and np.ptp(out[:, 2]) > 0.13          # thin across, tall: a hanging disc


def test_rect_box_dist():
    from libero_generator.skills.place_on import _rect_box_dist
    sq = lambda cx, cy, h: np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])
    assert np.isclose(_rect_box_dist(sq(0.0, 0.0, 0.01), (0.03, -0.01), (0.05, 0.01)), 0.02)          # side by side
    assert np.isclose(_rect_box_dist(sq(0.0, 0.0, 0.01), (0.04, 0.05), (0.06, 0.07)), np.hypot(0.03, 0.04))   # corner to corner
    assert _rect_box_dist(sq(0.0, 0.0, 0.01), (0.005, -0.01), (0.05, 0.01)) < 0.0                     # overlap
