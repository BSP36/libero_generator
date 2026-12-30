"""Host-side checks of open_close's articulation semantics and the common posed-gripper clearance."""
import numpy as np

from libero_generator.common import posed
from libero_generator.primitives.open_close.articulation import Joint
from libero_generator.primitives.open_close.motions import arc, linear


def test_joint_semantics_decreasing_open():
    j = Joint("d", "slide", "b", np.array([0.0, -1.0, 0.0]), np.zeros(3), 0.0, open_target=-0.14, close_target=0.0, open_sign=-1)
    assert j.is_open(-0.15) and not j.is_open(-0.13)
    assert j.is_closed(0.001) and not j.is_closed(0.0)                     # strict, as the benchmark's q > min(close_ranges)


def test_obb_distance():
    c = np.array([0.0, 0.0, 0.0]); s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * [0.1, 0.02, 0.01]
    th = np.radians(30); R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    cor = c + s @ R.T
    obs = posed.obstacles(type("Sc", (), {"bodies": {"bar": type("B", (), {"geoms": [0], "corners": cor})()}})())
    d, j = posed.clearance(np.array([[0.0, 0.0, 0.05]]), obs)
    assert abs(d - 0.04) < 1e-9 and j == 0                                 # 4 cm above the 1 cm half-height box
    d, _ = posed.clearance(np.array([[0.0, 0.0, 0.0]]), obs)
    assert d == 0.0


def test_linear_and_arc_paths():
    R = np.eye(3)
    p = linear([0, 0, 0], R, [0.1, 0, 0], R, 0.01, 0.001)
    assert np.allclose(p.p[0], 0) and np.allclose(p.p[-1], [0.1, 0, 0]) and np.max(np.linalg.norm(np.diff(p.p, axis=0), axis=1)) <= 0.0101
    a = arc(np.array([0.2, 0.0, 1.0]), R, np.zeros(3), np.array([0, 0, 1.0]), np.pi / 2, 0.05, 0.005)
    assert np.allclose(a.p[-1], [0.0, 0.2, 1.0], atol=1e-9) and np.allclose(np.linalg.norm(a.p[:, :2], axis=1), 0.2)


def test_door_follow_rigid_equals_arc_and_keeps_the_corner_on_its_circle():
    from libero_generator.primitives.open_close.motions import follow
    R = np.eye(3); ax = np.array([0.0, 0.0, 1.0]); anchor = np.array([0.2, -0.15, 1.0])
    c0 = np.array([-0.05, -0.10, 1.08]); o0 = np.array([0.01, 0.02, 0.0])
    f1 = follow(c0, o0, R, anchor, ax, -1.3, 1.0, 0.035, 0.007)
    a1 = arc(c0 + o0, R, anchor, ax, -1.3, 0.035, 0.007, rotate_hand=True)
    assert np.allclose(f1.p, a1.p) and np.allclose(f1.R, a1.R)
    fh = follow(c0, o0, R, anchor, ax, -1.3, 0.5, 0.035, 0.007)
    from libero_generator.common.rotation import rodrigues
    for x, P, Rk in zip(fh.info["u"], fh.p, fh.R):                     # the hand turns by half the door angle; the corner (site - offset
        Rh = rodrigues(ax * -1.3 * x * 0.5)                             # turned with the hand) stays on its circle about the hinge
        assert np.allclose(Rk, Rh)
        cpt = P - Rh @ o0
        assert abs(np.linalg.norm((cpt - anchor)[:2]) - np.linalg.norm((c0 - anchor)[:2])) < 1e-9


def test_ray_hit_box_along_direction():
    from libero_generator.primitives.open_close.motions import ray_hit
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * [0.1, 0.01, 0.05]
    obs = posed.obstacles(type("Sc", (), {"bodies": {"front": type("B", (), {"geoms": [0], "corners": s})()}})())
    pts = np.array([[0.0, 0.20, 0.0], [0.0, 0.15, 0.04], [0.0, 0.10, 0.2]])   # the last one passes over the box
    t, j, hit = ray_hit(pts, obs, np.array([0.0, -1.0, 0.0]))
    assert j == 0 and abs(t - 0.14) < 1e-9 and np.allclose(hit, [0.0, 0.01, 0.04])
    t, j, hit = ray_hit(pts[2:], obs, np.array([0.0, -1.0, 0.0]))
    assert hit is None and j == -1 and not np.isfinite(t)


def test_pull_crosses_the_threshold_slowly_and_stops(monkeypatch):
    """open_close crossing (LIBERO-90, something in the drawer's way): the pull's path is time-warped closed-loop on the joint,
    braking toward sweep_v as the joint nears the open threshold and holding once it is past; without it the path runs as planned."""
    from types import SimpleNamespace
    from libero_generator.primitives.open_close import articulation as A
    from libero_generator.skills.articulate import PullDrawer
    R = np.eye(3)
    path = linear([0, 0, 0], R, [0.17, 0, 0], R, 0.010, 0.0008)
    J = A.Joint("d", "slide", "b", np.array([-1.0, 0.0, 0.0]), np.zeros(3), 0.0, open_target=-0.14, close_target=0.0, open_sign=-1)
    state = {"q": 0.0}
    monkeypatch.setattr(A, "joint_q", lambda env, name: state["q"])

    def run(crossing):
        ctx = SimpleNamespace(joint=J, env=None, ctrl=SimpleNamespace(release_wait=5), crossing=crossing)
        sk = PullDrawer(ctx, path, 0, 0, lambda k: 1.0, "pull_hook")
        state["q"] = 0.0; qs = []
        for k in range(400):
            if sk.update(k, None, None, None):
                break
            p0, p1, _, _ = sk.reference(k)
            state["q"] = -float(p1[0]); qs.append(state["q"])               # the drawer follows the reference exactly
            if crossing is None:
                assert np.allclose(p0, path.p[min(k, path.T)])
        return np.array(qs)
    plain = run(None)
    slow = run(dict(v=0.0015, a=0.0008, past=0.0005, dr=0.08, pred=1.0))
    k = int(np.argmax(slow < -0.14))
    assert slow[k] - slow[k - 1] > -0.003                                  # the crossing step moves the drawer by < 3 mm
    assert slow.min() > -0.1425                                            # it stops just past the threshold (no over_travel)
    assert plain.min() < -0.16                                             # the plain pull runs on to threshold + over_travel


def test_sweep_box_signed_distance():
    from libero_generator.primitives.open_close.articulation import _box_signed_distance
    th = np.radians(30); R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    c, h = np.array([1.0, 2.0, 0.5]), np.array([0.1, 0.02, 0.01])
    P = c + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.03], [0.0, 0.015, 0.0], [0.13, 0.0, 0.0]]) @ R.T
    d = _box_signed_distance(P, c, R, h)
    assert np.allclose(d, [-0.01, 0.02, -0.005, 0.03])                    # inside: depth to the nearest face; outside: distance


def test_sample_inits_sweep_rule_off_by_default():
    """--min-sweep-room-mm is opt-in: draws made without the rule must stay reproducible."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("sample_inits", Path(__file__).resolve().parents[1] / "scripts/sample_inits.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    a = mod.build_parser().parse_args(["--set", "x", "--task-ids", "S-01"])
    assert a.min_sweep_room_mm is None and a.max_drift_mm is None and not a.near_xy
    assert mod.build_parser().parse_args(["--set", "x", "--task-ids", "N-07", "--min-sweep-room-mm", "1"]).min_sweep_room_mm == 1.0
