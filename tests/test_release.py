"""Release tail (runtime/release.py): the planning parts and the acceptance rule (host, no simulator)."""
import numpy as np

from libero_generator.runtime import release as R


def test_rise_profile_reaches_retreat_within_limits():
    for v0 in (0.0, 0.001, 0.003, 0.006, -0.004):
        z = R.rise_profile(v0)
        v = np.diff(z)
        assert abs(z[-1] - R.RETREAT_M) < 1e-12 and z[0] == 0.0
        assert v.max() <= R.RISE_V + 1e-9 and v.min() >= -1e-6           # monotone, never above the release_rise_v
        assert abs(v[-1]) < 2e-4                                          # ends at rest
        assert abs(v[0] - float(np.clip(v0, 0, R.RISE_V))) < 2e-4         # starts at the measured upward speed


def test_release_step_of():
    a = np.zeros((10, 7)); a[:, 6] = -1
    assert R.release_step_of(a) is None
    a[3:7, 6] = 1
    assert R.release_step_of(a) == 7
    a[7:, 6] = 1
    assert R.release_step_of(a) == 10                                     # still closed at the end


def _q(deg):                                                              # w,x,y,z tilted about x
    h = np.radians(deg) / 2
    return np.array([np.cos(h), np.sin(h), 0.0, 0.0])


def test_accept_rule():
    a = np.zeros((30, 7)); a[5:20, 6] = 1; a[20:, 6] = -1
    ok = R.accept(20, 20, True, 0.0, 30, a, ["mug"], {"mug": _q(0)}, {"mug": _q(10)}, z_rise=0.025, prefix_disp_m=0.0)
    assert ok["ok"] and ok["reason"] is None and ok["release_step"] == 20 and ok["post_done_steps"] == 10 and ok["retreat_mm"] == 25.0
    assert abs(ok["final_tilt_deg"]["mug"]["body_z_deg"] - 10) < 1e-6
    assert R.accept(20, 19, True, 0.0, 30, a, [], {}, {})["reason"] == "replay_mismatch"
    assert R.accept(20, 20, False, 0.0, 30, a, [], {}, {})["reason"] == "goal_lost"
    assert R.accept(20, 20, True, 0.0015, 30, a, [], {}, {})["reason"] == "collision"
    assert R.accept(20, 20, True, 0.0008, 30, a, [], {}, {}, prefix_disp_m=0.0001)["reason"] == "displacement"
    assert R.accept(20, 20, True, 0.0008, 30, a, [], {}, {}, prefix_disp_m=0.0006)["ok"]
    top = R.accept(20, 20, True, 0.0, 30, a, ["mug"], {"mug": _q(0)}, {"mug": _q(80)})
    assert not top["ok"] and top["reason"] == "topple_final"
    assert R.accept(20, 20, True, 0.0, 30, a, ["mug"], {"mug": _q(0)}, {"mug": _q(80)}, exempt={"mug": "lay_into"})["ok"]
    both = R.accept(20, 19, False, 0.0, 30, a, [], {}, {})
    assert both["reason"] == "replay_mismatch" and len(both["reasons"]) == 2         # priority order of REASONS


def test_cut_verdict_is_the_plain_rule():
    r = dict(done_step=12, oracle_collided=False, actions=np.zeros((12, 7)))
    assert R.cut_verdict(r, 12) == (True, None)
    assert R.cut_verdict(dict(r, done_step=10), 12) == (False, "export_steps_differ")
    assert R.cut_verdict(dict(r, done_step=None), 12) == (False, "export_not_done")
    assert R.cut_verdict(dict(r, oracle_collided=True), 12) == (False, "export_collision")


def test_planned_exempt_drops_held():
    upr = dict(objects=dict(a=dict(exempt="held in the gripper at the end (never released)"), b=dict(exempt="pitched insert"), c=dict()))
    assert R.planned_exempt(upr) == {"b": "pitched insert"}
    assert R.planned_exempt(None) == {}


def test_enabled(monkeypatch):
    monkeypatch.delenv("LG_RELEASE_TAIL", raising=False); assert not R.enabled()     # off by default
    monkeypatch.setenv("LG_RELEASE_TAIL", "on"); assert R.enabled()                   # opt-in
    monkeypatch.setenv("LG_RELEASE_TAIL", "off"); assert not R.enabled()
