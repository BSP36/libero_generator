"""insert's sag-compensated handle carry: selection, the in-grip measure, the compensation
pose (puts the mug back on its plan), the compensation range rule, and that every other configuration keeps the tilted carry."""
from types import SimpleNamespace

import numpy as np
import pytest

from libero_generator.common.rotation import rodrigues
from libero_generator.primitives.insert import policy as P
from libero_generator.primitives.insert import tilted as T
from libero_generator.primitives.insert.params import CtrlParams
from libero_generator.skills.tilted_insert import SagCarry, TiltedCarry


def _ctx(target="red_coffee_mug_1", **kw):
    return SimpleNamespace(target=target, ctrl=CtrlParams(**kw))


def test_defaults():
    c = CtrlParams()
    assert c.sag_comp == "auto" and np.isclose(c.sag_window, 0.015) and c.sag_release_deg == 3.0 and c.handle_tilt > 0


@pytest.mark.parametrize("target,win,mode,active", [
    ("red_coffee_mug_1", 11.3, "auto", True),          # examples/red_mug_to_microwave_close: 11.3 mm free
    ("porcelain_mug_1", 37.9, "auto", False),          # white mug
    ("white_yellow_mug_1", 40.8, "auto", False),       # the mug of L-10
    ("chefmate_8_frypan_1", 11.0, "auto", False),      # not a mug
    ("porcelain_mug_1", 37.9, "on", True),             # forced (--set / --spec sag_comp=on)
    ("red_coffee_mug_1", 11.3, "off", False),
])
def test_select(target, win, mode, active):
    sel = T.sag_select(_ctx(target, sag_comp=mode), dict(window_mm=win))
    assert sel["active"] is active and sel["mode"] == mode


def test_select_edges():
    assert not T.sag_select(_ctx(), None)["active"]                                  # no single side opening
    assert not T.sag_select(_ctx(), dict(window_mm=15.0))["active"]                  # at the limit: off
    assert T.sag_select(_ctx(), dict(window_mm=14.99))["active"]
    assert not T.sag_select(_ctx(handle_tilt=0.0), dict(window_mm=11.3))["active"]  # vertical chain
    assert not T.sag_select(_ctx(handle_tilt=0.0, sag_comp="on"), dict(window_mm=11.3))["active"]


def _rot(axis, deg):
    a = np.asarray(axis, float); return rodrigues(a / np.linalg.norm(a) * np.radians(deg))


def _sag_state(s_deg, plan_R, plan_p, f_h, pad_h, x0, rel0):
    """The mug turned by s about the finger axis through the pad (hand frame), hand exactly at the plan: (origin, R_obj)."""
    D = _rot(f_h, s_deg)
    x = pad_h + D @ (x0 - pad_h)
    return plan_p + plan_R @ x, plan_R @ D @ rel0


def test_measure_and_pose_put_the_mug_back(monkeypatch):
    Rp = _rot([0, 1, 0], 120.0) @ _rot([0, 0, 1], 30.0)                               # a tilted hand
    pp = np.array([0.1, 0.2, 1.05])
    f_h = np.array([1.0, 0.0, 0.0]); pad_h = np.array([0.0, 0.0, -0.01])
    x0 = np.array([0.0, 0.07, -0.04]); rel0 = _rot([0.3, 0.2, 1.0], 25.0)
    sp = dict(rel0=rel0, x0=x0, f_h=f_h, pad_h=pad_h, s_lo=np.radians(-15), s_hi=np.radians(3), shift_max=0.05)
    o, Ro = _sag_state(-8.0, Rp, pp, f_h, pad_h, x0, rel0)
    ctx = SimpleNamespace(ctrl=CtrlParams(sag_ki=0.0, sag_kz=0.0, sag_rate_deg=90.0), _tb=0,
                          carry=SimpleNamespace(p=np.array([pp, pp]), R=np.array([Rp, Rp]), T=1))
    monkeypatch.setattr(T, "_body_pose", lambda c: (o.copy(), Ro.copy(), o.copy()))
    s, x_h, tilt = T.sag_measure(ctx, sp, pp, Rp)
    assert np.isclose(np.degrees(s), -8.0, atol=1e-9) and np.allclose(x_h, Rp.T @ (o - pp))
    sk = SagCarry.__new__(SagCarry); sk.ctx = ctx; sk.sp = sp; sk.k0 = 0
    sk.s_cmd = sk.s_prev = sk.I_r = sk.I_z = 0.0; sk.sh = np.zeros(3); sk.sh_prev = np.zeros(3); sk.frozen = False; sk.log = []
    sk._measure(0, pp, Rp)
    assert np.isclose(np.degrees(sk.s_cmd), -8.0, atol=1e-9)
    P1, R1 = sk._pose(pp, Rp)                                                         # the hand there: the mug on its plan
    rel = Rp.T @ Ro
    assert np.allclose(R1 @ rel, Rp @ rel0, atol=1e-12)
    assert np.allclose(P1 + R1 @ x_h, pp + Rp @ x0, atol=1e-12)
    sk.ctx.ctrl = CtrlParams(sag_ki=0.0, sag_kz=0.0, sag_rate_deg=2.0); sk.s_cmd = sk.s_prev = 0.0
    sk._measure(1, pp, Rp)                                                            # rate limit
    assert np.isclose(np.degrees(sk.s_cmd), -2.0)
    o2, Ro2 = _sag_state(-20.0, Rp, pp, f_h, pad_h, x0, rel0)                          # clipped to the checked range
    monkeypatch.setattr(T, "_body_pose", lambda c: (o2.copy(), Ro2.copy(), o2.copy()))
    sk.ctx.ctrl = CtrlParams(sag_ki=0.0, sag_kz=0.0, sag_rate_deg=90.0)
    sk._measure(2, pp, Rp)
    assert np.isclose(np.degrees(sk.s_cmd), -15.0)
    sk.frozen = True; s0 = sk.s_cmd
    sk._measure(3, pp, Rp)                                                            # frozen after the release command
    assert sk.s_cmd == s0


def test_range_rule():
    c = CtrlParams()
    ok = (0.012, 0.05)
    tab = {3.0: ok, 6.0: ok, 9.0: (0.004, 0.05), 12.0: ok}
    assert T.sag_range((0.010, 0.05), tab, c) == (6.0, "hand_margin")                # the full margin first: up to 6 deg
    assert T.sag_range((0.010, 0.05), {3.0: (0.004, 0.05), 6.0: (0.0035, 0.05), 9.0: (0.002, 0.05)}, c) == (6.0, "sag_soft_margin")
    assert T.sag_range((0.010, 0.05), {3.0: ok, 6.0: (0.005, 0.05)}, c) == (3.0, "hand_margin")
    assert T.sag_range((0.010, 0.05), {3.0: (0.001, 0.05)}, c) == (0.0, None)
    assert T.sag_range((0.010, 0.05), {3.0: ok, 6.0: (0.012, 0.001)}, c) == (3.0, "hand_margin")   # wrist links
    assert T.sag_range((0.0, 0.05), {3.0: (0.0, 0.05)}, c) == (3.0, "hand_margin (plan baseline)")  # no worse than the plan
    door = {3.0: (0.0028, 0.05), 6.0: (0.0027, 0.05), 9.0: (0.0016, 0.05)}          # a plan that passes the door at 2.9 mm
    assert T.sag_range((0.0029, 0.05), door, c) == (6.0, "hand_margin (plan baseline)")


def test_other_configurations_keep_the_tilted_carry():
    pol = P.InsertPolicy.__new__(P.InsertPolicy); pol.sag = False; pol.info = {}
    assert type(pol._tilted_carry(), ) is TiltedCarry and "sag" not in pol.info
    pol.sag = True; pol.info = {"sag": {}}
    assert type(pol._tilted_carry()) is SagCarry and pol.info["sag"]["applied"] is True
    pol.info = {"sag": {}}
    pol._vertical_carry()
    assert pol.info["sag"]["applied"] is False


def test_tilt_from_matrix():
    assert T.obj_tilt_deg(np.eye(3)) == 0.0
    assert np.isclose(T.obj_tilt_deg(_rot([1, 0, 0], 7.5)), 7.5)
