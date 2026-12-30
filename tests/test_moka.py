"""moka.moka_parts on a synthetic pot (core box, two side plates, a knob on the axis, a spout on one side, a handle loop
on the other): the handle side, the knob and the lid are found from the geom boxes alone."""
import itertools

import numpy as np

from libero_generator.common.scene import Body
from libero_generator.primitives.pick_and_place.moka import moka_parts


def box(lo, hi):
    return np.array(list(itertools.product(*zip(lo, hi))), float)


def pot():
    parts = [box((-0.025, -0.025, 0.90), (0.025, 0.025, 1.033)),        # core
             box((-0.025, 0.024, 0.90), (0.025, 0.034, 1.033)),         # side plates
             box((-0.025, -0.034, 0.90), (0.025, -0.024, 1.033)),
             box((-0.006, -0.005, 1.029), (0.006, 0.005, 1.052)),       # knob
             box((-0.006, 0.030, 0.984), (0.006, 0.057, 1.033)),        # spout (+y)
             box((-0.010, -0.048, 1.005), (0.010, -0.034, 1.032)),      # handle connector (-y)
             box((-0.0066, -0.072, 1.019), (0.0066, -0.044, 1.033)),    # handle top bar
             box((-0.0066, -0.091, 0.967), (0.0066, -0.053, 1.022))]    # handle outer bar
    C = np.vstack(parts)
    return Body("moka_pot_1_main", C.min(0), C.max(0), C, list(range(len(parts))))


def test_parts():
    P = moka_parts(pot())
    assert np.allclose(P["u"], [0.0, -1.0], atol=1e-6)                   # toward the handle (the farthest geom)
    assert sorted(P["handle"]) == [5, 6, 7]                              # not the spout on the other side
    assert P["knob"] == 3
    assert 4 not in P["lid"] and {0, 3} <= set(P["lid"])                 # the knob with the body under it, not the spout
    assert abs(P["body_top"] - 1.033) < 1e-9 and abs(P["h_top"] - 1.033) < 1e-9
    assert abs(P["wall"] - 0.034) < 1e-9 and abs(P["r_out"] - 0.091) < 1e-9
