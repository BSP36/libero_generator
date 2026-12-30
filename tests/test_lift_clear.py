"""lift_clear: a straight lift under a neighbour's flared wall is turned into a diagonal lift away from it; LIBERO-90 only."""
from types import SimpleNamespace

import numpy as np
import pytest

from libero_generator.common.params import PlanParams
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options

FOUR = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

XML = """<mujoco><worldbody>
  <geom name="floor" type="plane" size="1 1 0.1"/>
  <body name="held" pos="0 0 0.015"><freejoint/><geom name="held_g" type="box" size="0.02 0.02 0.015"/></body>
  <body name="bowl" pos="-0.03 0 0.03"><freejoint/>
    <geom name="wall" type="box" size="0.002 0.03 0.02" euler="0 40 0" pos="0.0 0 0.0"/></body>
</worldbody></mujoco>"""


def _setup():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "held_g")
    ctx = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=m, data=d)), tkey="held")
    snap = SimpleNamespace(bodies={"held": SimpleNamespace(geoms=[g])})
    z = 0.10 * (1 - np.cos(np.linspace(0, np.pi, 41))) / 2                       # 10 cm lift, then a 10 cm cruise
    p = np.r_[np.c_[np.zeros(41), np.zeros(41), z], np.c_[np.linspace(0, 0.1, 21)[1:], np.zeros(20), np.full(20, 0.1)]]
    return m, d, ctx, snap, SimpleNamespace(p=p + [0.0, 0.0, 0.015], checks={})


def test_lift_clear_shifts_away_from_the_overhang():
    from libero_generator.skills.place_on import _lift_clear
    m, d, ctx, snap, pl = _setup()
    p0 = pl.p.copy()
    _lift_clear(ctx, pl, snap, d, PP())
    lc = pl.checks["lift_clear"]
    assert lc["ok"] and lc["hit"] == ["wall"] and lc["d"][0] > 0.0                # away from the wall (+x)
    assert np.allclose(pl.p[0], p0[0]) and np.allclose(pl.p[-1], p0[-1])           # start and set-down unchanged
    assert np.allclose(pl.p[:, 2], p0[:, 2])                                       # heights unchanged


def test_lift_clear_keeps_a_free_lift():
    from libero_generator.skills.place_on import _lift_clear
    m, d, ctx, snap, pl = _setup()
    d.qpos[7] = -0.20                                                              # wall far away
    import mujoco
    mujoco.mj_forward(m, d)
    p0 = pl.p.copy()
    _lift_clear(ctx, pl, snap, d, PP())
    assert "lift_clear" not in pl.checks and np.array_equal(pl.p, p0)


def test_lift_clear_libero90_only():
    assert not PP().lift_clear
    c = PP(); suite_options.apply("libero_90", PlanParams(), c); assert c.lift_clear
    for s in FOUR:
        c = PP(); suite_options.apply(s, PlanParams(), c); assert not c.lift_clear
