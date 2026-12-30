"""bp_palm_clear (rim grasp of a bowl on a plate keeps the palm over the rim) default off, and its scope."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.skills.grasp_targets import PlaceGrasp


def _ctx(sup_h, bp):
    B = SimpleNamespace(lo=np.zeros(3), hi=np.array([0.1, 0.1, sup_h]))
    return SimpleNamespace(ctrl=replace(CtrlParams(), bp_palm_clear=bp), lift_off_support="plate_1_main",
                           scene=SimpleNamespace(bodies={"plate_1_main": B}), lift_off_info=dict(support="plate_1_main"))


def test_defaults_off():
    c = CtrlParams()
    assert c.bp_palm_clear == 0.0 and c.rim_palm_clear == 0.0


def test_palm_clear_scope():
    ctx = _ctx(0.019, 0.012); PlaceGrasp._bp_palm(ctx, "bowl")
    assert ctx.ctrl.rim_palm_clear == 0.012 and ctx.lift_off_info["bp_palm_clear_mm"] == 12.0
    ctx = _ctx(0.05, 0.012); PlaceGrasp._bp_palm(ctx, "bowl")          # a tall support (a bowl): unchanged
    assert ctx.ctrl.rim_palm_clear == 0.0 and "bp_palm_clear_mm" not in ctx.lift_off_info
    ctx = _ctx(0.019, 0.012); ctx.lift_off_support = None; PlaceGrasp._bp_palm(ctx, "bowl")
    assert ctx.ctrl.rim_palm_clear == 0.0
