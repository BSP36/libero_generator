"""Toppled rule (runtime/upright.py): a target that starts upright and ends >= TOPPLE_DEG (45 deg) tilted is not accepted."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from libero_generator.runtime import upright as U


def _gen():
    spec = importlib.util.spec_from_file_location("generate_mod", Path(__file__).resolve().parents[1] / "scripts/generate.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def q_axis(axis, deg, order="wxyz"):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); h = np.radians(deg) / 2
    w, v = np.cos(h), a * np.sin(h)
    return np.r_[w, v] if order == "wxyz" else np.r_[v, w]


def test_tilt_deg_orders():
    for order in ("wxyz", "xyzw"):
        assert U.tilt_deg(q_axis([0, 0, 1], 0.0, order), order) == pytest.approx(0.0, abs=1e-9)
        assert U.tilt_deg(q_axis([0, 0, 1], 137.0, order), order) == pytest.approx(0.0, abs=1e-6)   # yaw only
        for ax in ([1, 0, 0], [0, 1, 0], [1, 1, 0]):
            for d in (5.0, 30.0, 84.9, 179.0):
                assert U.tilt_deg(q_axis(ax, d, order), order) == pytest.approx(d, abs=1e-6)
    # yaw then tilt: tilt unchanged by the yaw; a non-unit quaternion is normalised
    from scipy.spatial.transform import Rotation as Rot
    r = Rot.from_euler("zx", [70.0, 40.0], degrees=True); x, y, z, w = r.as_quat()
    assert U.tilt_deg([w, x, y, z]) == pytest.approx(40.0, abs=1e-6)
    assert U.tilt_deg(3.0 * np.array([w, x, y, z])) == pytest.approx(40.0, abs=1e-6)
    # the wrong order reads a different angle (guards the obs / npz conventions)
    q = q_axis([1, 0, 0], 60.0, "wxyz")
    assert abs(U.tilt_deg(q, "xyzw") - 60.0) > 1.0


def test_check_rule_and_thresholds():
    up = q_axis([0, 0, 1], 25.0)
    names = ["mug_1", "plate_1", "book_1", "bowl_1"]
    first = [up, up, q_axis([1, 0, 0], 90.0), q_axis([0, 1, 0], 9.9)]
    last = [q_axis([1, 0, 0], 84.0), q_axis([0, 1, 0], 29.9), q_axis([1, 0, 0], 0.0), q_axis([0, 1, 0], 30.05)]
    r = U.check(names, first, last, topple_deg=30.0)
    assert not r["ok"] and r["toppled"] == ["mug_1", "bowl_1"]               # start <= 10 deg is judged (bowl at 9.9 deg, ends 30.05)
    assert r["objects"]["book_1"]["judged"] is False                          # started lying: not judged although it moved 90 deg
    assert r["objects"]["plate_1"]["judged"] and "plate_1" not in r["toppled"]   # 29.9 deg < 30
    assert r["reason"].startswith("toppled: mug_1 84.0 deg from upright (start 0.0 deg)") and ">= 30 deg" in r["reason"]
    r2 = U.check(["bowl_1"], [q_axis([0, 1, 0], 10.1)], [q_axis([0, 1, 0], 80.0)], topple_deg=30.0)
    assert r2["ok"] and r2["reason"] is None and not r2["objects"]["bowl_1"]["judged"]
    assert U.check([], [], [])["ok"]


def test_check_obs_and_targets():
    class Inner:
        objects_dict = {"red_coffee_mug_1": 0, "porcelain_mug_1": 0, "plate_1": 0}

    class Env:
        env = Inner()
    assert U.targets_of(Env(), ["microwave_1", "red_coffee_mug_1", "plate_1"]) == ["red_coffee_mug_1", "plate_1"]
    log = [dict(red_coffee_mug_1_quat=q_axis([0, 0, 1], 0.0, "xyzw"), plate_1_quat=q_axis([0, 0, 1], 0.0, "xyzw")),
           dict(red_coffee_mug_1_quat=q_axis([0, 0, 1], 3.0, "xyzw"), plate_1_quat=q_axis([0, 0, 1], 0.0, "xyzw")),
           dict(red_coffee_mug_1_quat=q_axis([1, 0, 0], 85.0, "xyzw"), plate_1_quat=q_axis([0, 0, 1], 0.0, "xyzw"))]
    r = U.check_obs(log, ["red_coffee_mug_1", "plate_1", "absent_1"])
    assert r["toppled"] == ["red_coffee_mug_1"] and set(r["objects"]) == {"red_coffee_mug_1", "plate_1"}
    assert r["objects"]["red_coffee_mug_1"]["end_deg"] == pytest.approx(85.0, abs=0.01)
    assert U.check_obs(log[:2], ["red_coffee_mug_1"])["ok"]
    assert U.check_obs(None, ["red_coffee_mug_1"])["ok"]


def test_generate_rules_toppled(monkeypatch):
    monkeypatch.setenv("LG_UPRIGHT_GATE", "on")       # the rule with the gate on (off by default: tests/test_upright_gate.py)
    g = _gen()
    ok = dict(success=True, done=True, oracle_collided=False, accepted=True, max_disp_mm=0.0, min_clearance_mm=2.0)
    upr_ok = dict(ok=True, toppled=[], objects={}, reason=None)
    # a result without the check and a non-toppled one: unchanged verdicts and flags
    for r in (ok, dict(ok, upright=upr_ok)):
        assert not g._failed(r) and g._good(r, False) and g._upright_ok(r)
        assert "toppled" not in g.qc_flags(r) and g.qc_flags(r) == g.qc_flags(ok)
    bad = dict(ok, accepted=False, upright=dict(ok=False, toppled=["red_coffee_mug_1"], objects={}, reason="toppled: x"),
               reject_reason="toppled: x")
    assert g._failed(bad) and not g._good(bad, False) and not g._good(bad, True, oracle_only=True)
    assert g.qc_flags(bad) == ["toppled"]
    # the allowance branch (LIBERO-90 contact allowances) also rejects a toppled run
    al = dict(bad, contact_allowance={"x": 1}, allowance_verdict=dict(valid=True))
    assert g._failed(al) and not g._good(al, False)
    assert not g._failed(dict(al, upright=upr_ok, accepted=True))


def test_exempt_and_policy_hooks():
    r = U.check(["book_1", "mug_1"], [q_axis([0, 0, 1], 0.0)] * 2, [q_axis([1, 0, 0], 80.0)] * 2,
                exempt={"book_1": "insert pitched_carry: planned"})
    assert r["toppled"] == ["mug_1"] and r["objects"]["book_1"]["judged"] is False and "pitched" in r["objects"]["book_1"]["exempt"]
    from libero_generator.policy_base import PrimitivePolicy
    from libero_generator.primitives.insert.policy import InsertPolicy
    from libero_generator.sequences.composer import SequencePolicy
    assert PrimitivePolicy.upright_exempt(object()) == {}
    ins = InsertPolicy.__new__(InsertPolicy); ins.target = "black_book_1"; ins.pitched = False
    assert ins.upright_exempt() == {}                                     # handle chains: judged
    ins.pitched = True
    assert set(ins.upright_exempt()) == {"black_book_1"}
    seq = SequencePolicy.__new__(SequencePolicy); seq.children = [None, ins]
    assert set(seq.upright_exempt()) == {"black_book_1"}


def test_pick_and_place_lay_hook():
    from libero_generator.primitives.pick_and_place import policy as PP
    from libero_generator.skills.place_on import LayInto, PlaceInto
    cls = next(v for k, v in vars(PP).items() if isinstance(v, type) and hasattr(v, "upright_exempt") and v.__module__ == PP.__name__)
    p = cls.__new__(cls); p.target = "ketchup_1"
    p.skills = [object(), PlaceInto.__new__(PlaceInto)]
    assert p.upright_exempt() == {}
    p.skills = [object(), LayInto.__new__(LayInto)]
    assert set(p.upright_exempt()) == {"ketchup_1"}


def test_held_at_end_exempt():
    from libero_generator.policy_base import PrimitivePolicy
    from libero_generator.primitives.insert.policy import InsertPolicy

    class P(PrimitivePolicy):
        def __init__(self, g, r):
            self.target, self.grasped_at, self.released_at = "plate_1", g, r
    assert set(P(44, None).upright_exempt()) == {"plate_1"}                 # G-06: done during the hanging carry
    assert P(44, 80).upright_exempt() == {} and P(None, None).upright_exempt() == {}
    ins = InsertPolicy.__new__(InsertPolicy); ins.target = "red_coffee_mug_1"; ins.pitched = False
    ins.grasped_at, ins.released_at = 60, 100
    assert ins.upright_exempt() == {}                                         # released inside: judged (the red mug)
    ins.released_at = None
    assert set(ins.upright_exempt()) == {"red_coffee_mug_1"}


def test_default_limit_45():
    assert U.TOPPLE_DEG == 45.0 and U.UPRIGHT_DEG == 10.0
    up = q_axis([0, 0, 1], 0.0)
    # below the limit, e.g. an object leaning in a basket / caddy at 33 - 35 deg: accepted
    for d in (33.0, 34.2, 35.1, 44.9):
        assert U.check(["o_1"], [up], [q_axis([1, 0, 0], d)])["ok"]
    # above the limit: toppled
    for d in (45.1, 49.4, 52.6, 57.0, 82.5, 87.5):
        r = U.check(["o_1"], [up], [q_axis([1, 0, 0], d)])
        assert not r["ok"] and ">= 45 deg" in r["reason"]


# ---------------------------------------------------------------- rest-axis tilt (bottles whose mesh lies in its own frame)
# Quaternions recorded in the simulator (a libero_object bottle standing on the table, wxyz): body z is horizontal at rest.
_OJ_FIRST = np.array([0.46242136, 0.46242499, 0.53494310, 0.53494442])      # R[:,1] ~ world z (stands on body y)


def _quat_axis(axis, deg):
    a = np.radians(deg) / 2.0; ax = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[np.cos(a), np.sin(a) * ax]


def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def test_rest_tilt_mesh_frame_independent():
    from libero_generator.runtime.upright import rest_tilt_deg, tilt_deg
    q0 = _OJ_FIRST / np.linalg.norm(_OJ_FIRST)
    assert tilt_deg(q0) > 85.0                                     # body z says "lying" although the bottle stands
    assert rest_tilt_deg(q0, q0) < 1e-6
    assert abs(rest_tilt_deg(q0, _qmul(_quat_axis([0, 0, 1], 70), q0))) < 1e-6      # a yaw is not a tilt
    for d in (5.0, 30.0, 90.0):
        assert abs(rest_tilt_deg(q0, _qmul(_quat_axis([1, 0, 0], d), q0)) - d) < 1e-6  # world-x tilt by d
    q = _qmul(_quat_axis([0, 1, 0], 12.0), q0)
    xyzw = lambda w: np.r_[w[1:], w[0]]                                                # noqa: E731
    assert abs(rest_tilt_deg(xyzw(q0), xyzw(q), order="xyzw") - 12.0) < 1e-6


def test_check_does_not_judge_frame_lying_meshes():
    from libero_generator.runtime.upright import check
    q0 = _OJ_FIRST / np.linalg.norm(_OJ_FIRST); lying = _qmul(_quat_axis([1, 0, 0], 88.0), q0)
    assert check(["oj"], [q0], [lying])["ok"]                       # check(): not judged (start_deg 90), passes
