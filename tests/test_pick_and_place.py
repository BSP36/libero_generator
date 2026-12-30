"""Host-side checks of pick_and_place's planning pieces and the common helpers it introduced."""
from types import SimpleNamespace

import numpy as np

from libero_generator.common.geometry import rect_hits_box, rect_hits_corners
from libero_generator.common.grasp_rim import wall_radius
from libero_generator.common.scene import Body, Scene, owner, split_large, tables_as_support
from libero_generator.common.timing import axis_limits, peak_speed
from libero_generator.primitives.pick_and_place.place import arc_path, at_progress
from libero_generator.tasks import resolve


def box_corners(c, h, yaw=0.0):
    """8 corners in common.scene.geom_world_box order of a box rotated by yaw about z."""
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return np.asarray(c, float) + (s * h) @ R.T


def test_on_goal_resolves_to_pick_and_place():
    bddl = "(define (problem p) (:goal (And (On akita_black_bowl_1 plate_1))))"
    spec = resolve(bddl)
    assert spec.primitive == "pick_and_place" and spec.args == dict(target="akita_black_bowl_1", dest="plate_1")


def test_oriented_box_test_drops_empty_bounding_box_corners():
    cor = box_corners([0, 0, 0], [0.05, 0.005, 0.01], yaw=np.pi / 4)        # thin bar along the diagonal
    lo, hi = cor.min(0), cor.max(0)
    c = np.array([0.03, -0.03]); u = np.array([1.0, 0.0])                   # a small rectangle in the empty corner
    assert rect_hits_box(c, u, 0.004, 0.004, lo, hi)                         # the axis-aligned box says hit
    assert not rect_hits_corners(c, u, 0.004, 0.004, cor)                     # the oriented box does not
    assert rect_hits_corners(np.zeros(2), u, 0.004, 0.004, cor)


def test_split_large_and_tables_as_support():
    g1, g2 = box_corners([0, 0, 0.5], [0.2, 0.02, 0.01]), box_corners([0, 0.1, 0.5], [0.2, 0.02, 0.01])
    cab = Body("cab_main", np.minimum(g1.min(0), g2.min(0)), np.maximum(g1.max(0), g2.max(0)), np.vstack([g1, g2]), [7, 8])
    tab = Body("table", np.array([-0.5, -0.6, 0.85]), np.array([0.5, 0.6, 0.9]), box_corners([0, 0, 0.875], [0.5, 0.6, 0.025]), [1])
    sc = Scene(bodies={"cab_main": cab, "table": tab}, support_z=0.0, gripper=[], site_pos=np.zeros(3), site_quat=np.r_[0, 0, 0, 1.0],
               finger_axis=np.r_[0, 1.0, 0], pad_gap=0.04, pad_center_dz=0.0, tip_dz=-0.013)
    sp = split_large(sc, max_extent=0.0)
    assert set(sp.bodies) == {"cab_main#0", "cab_main#1", "table"} and sp.bodies["cab_main#0"].exact and owner("cab_main#1") == "cab_main"
    ts = tables_as_support(sp)
    assert "table" not in ts.bodies and abs(ts.support_z - 0.9) < 1e-12


def test_axis_limits_speed_up_diagonals_only_when_enabled():
    prm = SimpleNamespace(v_max=0.013, a_max=0.0013, axis_speed=False, v_norm_cap=0.018)
    assert axis_limits(prm, [1, 1]) == (0.013, 0.0013)
    prm.axis_speed = True
    v, a = axis_limits(prm, [1, 1])
    assert abs(v - 0.018) < 1e-12 and abs(a - 0.0013 * np.sqrt(2)) < 1e-12           # capped at v_norm_cap
    assert axis_limits(prm, [1, 0]) == (0.013, 0.0013)
    P = np.c_[np.arange(5) * 0.012, np.arange(5) * 0.012]
    assert abs(peak_speed(P, prm) - 0.012) < 1e-12


def test_arc_path_is_uniform_in_arc_length():
    xy, L = arc_path(np.zeros(2), np.array([0.3, 0.0]), 0.08, 201)
    d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert L > 0.3 and np.ptp(d) < 1e-3 * d.mean() and np.allclose(xy[-1], [0.3, 0.0])
    assert np.allclose(at_progress(xy, [0.0, 1.0]), [[0, 0], [0.3, 0]])


def test_wall_radius_from_tilted_slabs():
    centre = np.zeros(2); top = 0.05
    B = SimpleNamespace(geoms=[], corners=np.zeros((0, 3)))
    cors = []
    for th in np.radians(np.arange(0, 360, 20)):                             # a flared wall: radius 0.045 at z 0.03, tilted 15 deg
        R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        tilt = np.radians(15); Ry = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
        s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * [0.003, 0.008, 0.02]
        cors.append(np.array([0.045, 0, 0.03]) @ R.T + (s @ Ry.T) @ R.T)
    B.corners = np.vstack(cors); B.geoms = list(range(len(cors)))
    r = wall_radius(B, centre, np.array([1.0, 0.0]), z_pad=0.03, top=top, band=0.05)
    assert abs(r - 0.045) < 1e-6
    r_hi = wall_radius(B, centre, np.array([1.0, 0.0]), z_pad=0.04, top=top, band=0.05)
    assert r_hi > r                                                           # the wall flares outwards with height


def _slab(centre, half, R):
    """Corners (geom_world_box order: index 4 ix + 2 iy + iz) of a box with half sizes `half` turned by R about its centre."""
    return np.array([np.asarray(centre) + R @ (np.array([sx, sy, sz]) * half) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def test_wall_flare_reads_the_slab_lean():
    from libero_generator.common.rotation import rodrigues
    from libero_generator.primitives.pick_and_place.rim_pitch import wall_flare
    # a wall slab at +x leaning outward by 15 deg (thin along x, tall along z)
    R = rodrigues([0.0, np.radians(15.0), 0.0])                 # top toward +x
    cor = _slab([0.05, 0.0, 0.02], np.array([0.0015, 0.01, 0.019]), R)
    B = Body("bowl", cor.min(0), cor.max(0), cor, [0])
    flare = wall_flare(B, np.zeros(2), np.array([1.0, 0.0]), float(cor[:, 2].max()))
    assert abs(np.degrees(flare) - 15.0) < 0.5


def test_pitch_leans_the_hand_top_away_from_the_centre():
    from libero_generator.primitives.pick_and_place.rim_pitch import pitched
    Rs = pitched(np.repeat(np.eye(3)[None], 5, 0), np.array([1.0, 0.0]), np.radians(10.0))
    assert np.allclose(Rs[0], np.eye(3))
    assert Rs[-1][0, 2] > 0.17 and abs(np.degrees(np.arccos(Rs[-1][2, 2])) - 10.0) < 1e-6   # world z leans toward +u


def test_finger_gap_follows_the_close_lead():
    from libero_generator.common.gripper import CLOSE_PROFILE, CLOSE_RATE
    from libero_generator.primitives.pick_and_place.rim_pitch import _gaps
    g = _gaps(30, 0.078, 0.008, CLOSE_PROFILE, CLOSE_RATE)
    assert g[0] == 0.078 and abs(g[-1] - 0.008) < 1e-3 and np.all(np.diff(g) <= 1e-12)


def test_vertical_law_spans_the_ramp_only_when_short():
    from libero_generator.common.params import PlanParams
    from libero_generator.common.timing import vertical_law
    prm = PlanParams()
    short, long_ = vertical_law(0.02, prm, 18.0), vertical_law(0.25, prm, 18.0)
    assert short.T == 18 and vertical_law(0.02, prm, 0.0).T < 18
    assert long_.T == vertical_law(0.25, prm, 0.0).T


def test_corner_timing_keeps_limits_duration_and_flat_speed():
    from libero_generator.primitives.pick_and_place.place import corner_timing
    L, arcs, v_arc = 0.20, ((0.014, 0.061), (0.12, 0.167)), float(np.sqrt(0.0012 * 0.03))
    for T in (20, 60):
        q = corner_timing(L, arcs, v_arc, 0.013, 0.0013, T, flat_extra=10)
        v = np.diff(q)
        assert len(q) - 1 >= T and abs(q[0]) < 1e-12 and abs(q[-1] - L) < 1e-9
        assert v.max() <= v_arc + 1e-6 and np.abs(np.diff(v)).max() <= 0.0013 + 1e-6
    hump = np.diff(corner_timing(L, arcs, v_arc, 0.013, 0.0013, 20, flat_extra=0))
    assert hump.max() > v_arc + 1e-3                                   # time-optimal: faster between the fillets


def test_corner_fillet_is_a_quarter_circle():
    from libero_generator.primitives.pick_and_place.place import _fillet
    f = _fillet(0.03)
    assert np.allclose(f[0], 0.0) and np.allclose(f[-1], 0.03) and np.allclose(np.hypot(f[:, 0] - 0.03, f[:, 1]), 0.03)


def _ring(r_in, r_out, z0, z1, n=24):
    """A cylindrical wall as n thin boxes (corners, as a Body)."""
    cors = []
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        rm = 0.5 * (r_in + r_out); c = [rm * np.cos(a), rm * np.sin(a), 0.5 * (z0 + z1)]
        cors.append(box_corners(c, [0.5 * (r_out - r_in), rm * np.pi / n, 0.5 * (z1 - z0)], yaw=a))
    C = np.vstack(cors)
    return Body("ring", C.min(0), C.max(0), C, list(range(n)))


def test_stack_pinch_band_spans_both_walls():
    from libero_generator.primitives.pick_and_place.stack import _band, _obbs, merged
    lower = _ring(0.050, 0.054, 0.00, 0.05); upper = _ring(0.044, 0.047, 0.02, 0.08)   # the upper one nested 3 mm inside
    walls = _obbs(merged(lower, [upper]))
    o, i_, g = _band(np.array([0.050, 0.0, 0.04]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), walls, 0.004)
    assert abs((0.050 + o) - 0.054) < 0.002 and abs((0.050 + i_) - 0.044) < 0.002 and abs(g - 0.010) < 0.003


def test_stack_carry_resolves_to_pick_and_place_with_the_nested_object():
    bddl = ("(define (problem p) (:goal (And (On akita_black_bowl_1 akita_black_bowl_2) "
            "(In akita_black_bowl_2 wooden_tray_1_contain_region))))")
    steps = resolve(bddl).args["steps"]
    assert [s["primitive"] for s in steps] == ["pick_and_place", "pick_and_place"]
    assert steps[1]["args"] == dict(target="akita_black_bowl_2", dest="wooden_tray_1", nested=("akita_black_bowl_1",))
    one = resolve("(define (problem p) (:goal (And (In akita_black_bowl_2 wooden_tray_1_contain_region))))")
    assert "nested" not in one.args                                          # without the stacking step: no nested object
