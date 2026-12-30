"""Host-side checks of insert: routing, sequence order, the enclosure model and the handle geometry."""
import numpy as np

from libero_generator.common.scene import Body
from libero_generator.primitives.insert.enclosure import enclosure_from_boxes
from libero_generator.primitives.insert.handle import handle_geometry
from libero_generator.sequences.order import plan_steps
from libero_generator.tasks.resolve import SINGLE


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _single(goal):
    return next(s for s in (rule(goal) for rule in SINGLE) if s is not None)


def test_microwave_region_routes_to_insert():
    spec = _single([["In", "white_yellow_mug_1", "microwave_1_heating_region"]])
    assert spec.primitive == "insert" and spec.args == dict(target="white_yellow_mug_1", dest="microwave_1_heating_region")
    spec = _single([["In", "black_bowl_1", "wooden_cabinet_1_top_region"]])
    assert spec.primitive == "pick_and_place" and spec.args.get("contain")          # drawers stay with pick_and_place


def test_sequence_opens_before_insert_and_closes_after():
    steps = plan_steps([["In", "white_yellow_mug_1", "microwave_1_heating_region"], ["Close", "microwave_1"]], SINGLE)
    assert [s["primitive"] for s in steps] == ["open_close", "insert", "open_close"]
    assert steps[0]["skip_if_holds"] and steps[0]["args"]["open"] and not steps[2]["args"]["open"]


def test_enclosure_finds_the_side_opening():
    # a box open toward -y: walls at x = +-0.1, back at y = 0.1, floor / ceiling at z = -0.07 / 0.07 (region frame = world)
    walls = [_box([-0.13, -0.08, -0.09], [-0.10, 0.12, 0.09]), _box([0.10, -0.08, -0.09], [0.13, 0.12, 0.09]),
             _box([-0.10, 0.10, -0.09], [0.10, 0.12, 0.09]), _box([-0.10, -0.08, -0.09], [0.10, 0.10, -0.07]),
             _box([-0.10, -0.08, 0.07], [0.10, 0.10, 0.09]),
             _box([0.06, -0.10, -0.09], [0.13, -0.08, 0.09])]                       # a strip beside the opening (control panel)
    E = enclosure_from_boxes(np.zeros(3), np.eye(3), np.array([0.12, 0.08, 0.08]), walls)
    assert E.axis == 1 and E.sign == -1 and np.allclose(E.out, [0, -1, 0])
    assert np.isclose(E.lo[1], -0.08) and np.isclose(E.hi[1], 0.10)                 # opening plane at the walls' front ends
    assert np.isclose(E.lo[0], -0.10) and np.isclose(E.hi[0], 0.10) and np.isclose(E.lo[2], -0.07) and np.isclose(E.hi[2], 0.07)


def test_handle_geometry_of_a_ring_with_a_handle():
    R, top = 0.05, 0.10
    boxes = []
    for a in np.radians(np.arange(0, 360, 20)):                                       # wall segments around (0, 0)
        c = R * np.array([np.cos(a), np.sin(a)])
        boxes.append(_box([c[0] - 0.006, c[1] - 0.006, 0.0], [c[0] + 0.006, c[1] + 0.006, top]))
    boxes.append(_box([-0.009, -0.088, 0.02], [0.009, -0.078, 0.085]))                 # handle bar toward -y
    boxes.append(_box([-0.009, -0.088, 0.072], [0.009, -0.050, 0.085]))                # handle top arm
    cor = np.vstack(boxes)
    B = Body("mug", cor.min(0), cor.max(0), cor, list(range(len(boxes))))
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = handle_geometry(B, top)
    assert np.allclose(centre, 0, atol=2e-3) and u[1] < -0.99
    assert abs(r_out - 0.088) < 2e-3 and abs(h_top - 0.085) < 1e-9 and abs(thick - 0.018) < 1e-9
    assert abs(r_wall - 0.056) < 2e-3 and abs(t_mid) < 2e-3


def test_enclosure_without_a_floor_plate_stands_on_the_floor_given():
    """The LIBERO-90 shelf's bottom compartment has no floor plate: the support height given closes it from below
    (KITCHEN_SCENE9: table 0.90, shelf walls from 0.92, middle board 0.989-0.991)."""
    pos = np.array([-0.004, -0.264, 0.934])
    shelf = [_box([0.148, -0.359, 0.92], [0.162, -0.168, 1.129]), _box([-0.169, -0.359, 0.92], [-0.155, -0.168, 1.129]),
             _box([-0.165, -0.359, 0.92], [0.162, -0.355, 1.129]), _box([-0.157, -0.356, 0.989], [0.149, -0.177, 0.991]),
             _box([-0.179, -0.359, 1.126], [0.172, -0.169, 1.131])]
    size = np.array([0.156, 0.086, 0.035])
    E0 = enclosure_from_boxes(pos, np.eye(3), size, shelf)
    E = enclosure_from_boxes(pos, np.eye(3), size, shelf, floor=0.90)
    assert np.allclose(E.out, [0, 1, 0]) and abs(pos[2] + E.lo[2] - 0.90) < 1e-9 and abs(pos[2] + E.hi[2] - 0.989) < 1e-9
    assert pos[2] + E0.lo[2] < 0.7                                                  # without it: unbounded (0.3 below the region)


def test_handle_above_the_rim_is_found_at_the_wall_top():
    """A frying pan's handle rises 16 mm above its wall: the rim is fitted at the wall top (rim_top) and the handle found."""
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    boxes = [_box([0.09 * np.cos(a) - 0.01, 0.09 * np.sin(a) - 0.01, 0.0], [0.09 * np.cos(a) + 0.01, 0.09 * np.sin(a) + 0.01, 0.042]) for a in ang]
    boxes += [_box([-0.012, 0.11, 0.03], [0.012, 0.25, 0.058])]                    # the handle, toward +y, above the wall top
    C = np.vstack(boxes)
    B = Body("pan", C.min(0), C.max(0), C, geoms=list(range(len(boxes))))
    hg = handle_geometry(B, float(C[:, 2].max()))
    assert hg is not None and np.allclose(hg[1], [0, 1], atol=1e-6) and abs(hg[3] - 0.25) < 1e-6
