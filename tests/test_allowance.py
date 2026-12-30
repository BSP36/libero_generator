"""Contact allowance: the read-only sweep evidence, the verdict rule, LIBERO-90 scope."""
from types import SimpleNamespace

import numpy as np
import pytest

from libero_generator.primitives.open_close.params import CtrlParams
from libero_generator.runtime import suite_options
from libero_generator.runtime.allowance import oracle_name, verdict

FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

XML = """<mujoco><worldbody>
  <geom name="floor" type="plane" size="1 1 0.1"/>
  <body name="cab_drawer" pos="0 0 0.05"><joint name="slide" type="slide" axis="1 0 0" range="0 0.2"/>
    <geom name="front" type="box" size="0.01 0.1 0.03"/></body>
  <body name="cup_main" pos="0 0 0.095"><freejoint/><geom name="cup_g" type="box" size="0.01 0.01 0.015"/></body>
  <body name="bowl_main" pos="0.10 0 0.05"><freejoint/><geom name="bowl_g" type="box" size="0.02 0.02 0.02"/></body>
  <body name="far_main" pos="0.10 0.5 0.05"><freejoint/><geom name="far_g" type="box" size="0.02 0.02 0.02"/></body>
</worldbody></mujoco>"""


def _env():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    from libero_generator.primitives.open_close.articulation import Joint
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "front")
    J = Joint("slide", "slide", "cab_drawer", np.array([1.0, 0.0, 0.0]), np.zeros(3), 0.0, 0.15, 0.01, 1, [g])
    return SimpleNamespace(sim=SimpleNamespace(model=m, data=d)), J


def test_sweep_contacts_names_only_the_swept_object():
    from libero_generator.primitives.open_close.articulation import sweep_contacts
    env, J = _env()
    recs = sweep_contacts(env, J, 0.15)
    # bowl: front face at x 0.01 travels to 0.16, bowl spans 0.08..0.12 -> room 70 mm at the start, contact after 70 mm, 80 mm left;
    # the cup riding in the drawer (touching it) and the far box (outside the sweep) are not named
    assert [r["body"] for r in recs] == ["bowl_main"]
    r = recs[0]
    assert r["room_mm"] < 0 and abs(r["start_mm"] - 70.0) < 0.5
    assert abs(r["travel_at_contact"] - 0.072) < 0.0021 and abs(r["remaining"] - 0.078) < 0.0021
    assert sweep_contacts(env, J, 0.05) == []                                     # stopping 20 mm short: feasible, nothing named


def _run(**kw):
    r = dict(done=True, oracle_collided=True, object_max_disp_mm={"akita_black_bowl_1": 16.0, "plate_1": 0.0},
             collision=dict(objects={"akita_black_bowl_1": dict(touched_by={})}),
             contact_allowance=dict(bodies=["akita_black_bowl_1"], reason="fixture_sweep", robot_contact=False,
                                    measured=dict(min_clearance_other_mm=12.0, min_clearance_allowed_mm=8.0, touched_by={"cabinet_drawer": 40},
                                                  max_abs_dz_mm={"akita_black_bowl_1": 1.0}, max_tilt_deg={"akita_black_bowl_1": 3.0})))
    for k, v in kw.items():
        if k in ("measured",):
            r["contact_allowance"]["measured"].update(v)
        else:
            r[k] = v
    return r


def test_verdict_rule():
    assert verdict(dict(done=True)) is None                                       # no allowance: the plain rule applies
    assert verdict(_run())["valid"]
    assert not verdict(_run(done=False))["valid"]
    v = verdict(_run(object_max_disp_mm={"akita_black_bowl_1": 16.0, "plate_1": 0.6}))
    assert not v["valid"] and "other object moved" in v["failed"]
    v = verdict(_run(collision=dict(objects={"akita_black_bowl_1": {}, "plate_1": {}})))
    assert "oracle collision outside the allowance" in v["failed"]
    assert "clearance to another body" in verdict(_run(measured=dict(min_clearance_other_mm=-1.5)))["failed"]
    assert "robot touched the allowed body" in verdict(_run(measured=dict(touched_by={"gripper0_leftfinger": 50})))["failed"]
    assert "robot touched the allowed body" in verdict(_run(measured=dict(min_clearance_allowed_mm=-0.2)))["failed"]
    rb = _run(measured=dict(touched_by={"gripper0_leftfinger": 50}, min_clearance_allowed_mm=-3.0))
    rb["contact_allowance"]["robot_contact"] = True                               # push_blocked: the hand has to move it
    assert verdict(rb)["valid"]
    assert "allowed body lifted / knocked over" in verdict(_run(measured=dict(max_abs_dz_mm={"akita_black_bowl_1": 140.0})))["failed"]
    assert "allowed body lifted / knocked over" in verdict(_run(measured=dict(max_tilt_deg={"akita_black_bowl_1": 80.0})))["failed"]


def test_oracle_name():
    assert oracle_name("akita_black_bowl_1_main", ["akita_black_bowl_1", "plate_1"]) == "akita_black_bowl_1"
    assert oracle_name("table", ["akita_black_bowl_1"]) is None


def test_allowance_is_libero90_only():
    assert not CtrlParams().contact_allowance and not CtrlParams().push_side and CtrlParams().allow_door_v <= 0
    assert CtrlParams().w_door == 0.06
    for s in FOUR:
        c = CtrlParams(); suite_options.apply(s, SimpleNamespace(), c)
        assert not c.contact_allowance and not c.push_side and c.w_door == 0.06
    c = CtrlParams(); suite_options.apply("libero_90", SimpleNamespace(), c)
    assert c.contact_allowance and c.push_side and c.w_door == 0.03


def test_generate_layer_uses_the_verdict():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("generate", Path(__file__).resolve().parents[1] / "scripts/generate.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    r = _run(success=False, accepted=False, max_disp_mm=16.0, min_clearance_mm=8.0)
    assert not g._failed(r, True) and g._good(r, True)                            # oracle-collided, but only the allowed bowl moved
    r2 = _run(success=False, accepted=False, max_disp_mm=16.0, object_max_disp_mm={"akita_black_bowl_1": 16.0, "plate_1": 2.0})
    assert g._failed(r2, True) and not g._good(r2, True)
    plain = dict(success=False, accepted=False, oracle_collided=True, done=True, max_disp_mm=16.0)
    assert g._failed(plain, True) and g._allow_valid(plain) is None              # no allowance: unchanged
