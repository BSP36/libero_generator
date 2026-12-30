"""KITCHEN_SCENE3 pan root grasp (pick_and_place.pan_root, ctrl.pan_root): offset gripper parts in the height profile,
the leaned parts, the wall toward the handle without the blocks under its root, and the task-option scoping."""
from dataclasses import replace

import numpy as np

from libero_generator.common.approach import Grasp
from libero_generator.common.params import PlanParams
from libero_generator.common.profile import required_z
from libero_generator.common.scene import Body, GripperPart, Scene
from libero_generator.primitives.pick_and_place import pan_root as PR
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.runtime import suite_options

N19 = "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove"
N22 = "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it"


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cor = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return Body(name, lo, hi, cor, [0])


def _scene(bodies, parts):
    return Scene(bodies={b.name: b for b in bodies}, support_z=0.9, gripper=parts, site_pos=np.zeros(3), site_quat=np.array([0, 0, 0, 1.0]),
                 finger_axis=np.array([1.0, 0, 0]), pad_gap=0.08, pad_center_dz=0.0036, tip_dz=-0.013)


def _grasp(xy):
    return Grasp(target="pan", xy=np.asarray(xy, float), z=0.92, z_pre=0.95, finger_axis=np.array([1.0, 0, 0]), width=0.025, height=0.05,
                 top=0.95, yaw_delta=0.0)


def test_required_z_offsets():
    """A part offset along the finger axis (du) is tested where it is; parts without offsets are unchanged."""
    ob = _box("moka", [0.08, -0.01, 0.9], [0.10, 0.01, 1.05])
    centred = GripperPart("hand", 0.03, 0.1, 0.11, False, eu=0.105, ew=0.02)
    near = GripperPart("hand:+", 0.03, 0.1, 0.11, False, eu=0.01, ew=0.02, du=0.09)
    far = GripperPart("hand:-", 0.03, 0.1, 0.11, False, eu=0.01, ew=0.02, du=-0.09)
    prm = replace(PlanParams(), margin_xy=0.0, margin_z=0.0)
    assert required_z(_scene([ob], [centred]), _grasp([0, 0]), [0, 0], np.array([1.0, 0]), prm)[1] == "moka"
    assert required_z(_scene([ob], [near]), _grasp([0, 0]), [0, 0], np.array([1.0, 0]), prm)[1] == "moka"
    assert required_z(_scene([ob], [far]), _grasp([0, 0]), [0, 0], np.array([1.0, 0]), prm)[1] == ""


def test_leaned_parts_shift_the_top():
    p = GripperPart("hand", 0.03, 0.10, 0.11, False, eu=0.1, ew=0.02)
    (q,) = PR.leaned_parts([p], 1.0, 10.0)
    s = np.sin(np.radians(10.0))
    assert q.dw > 0.0 and abs(q.dw - 0.5 * (0.03 + 0.10) * s) < 2e-3        # the top moves toward +w
    assert q.z_lo < p.z_lo and q.ew > p.ew
    (r,) = PR.leaned_parts([p], -1.0, 10.0)
    assert abs(r.dw + q.dw) < 1e-12


def test_true_wall_skips_blocks_under_the_handle():
    """The wall toward the handle ends at the slabs beside the handle; a block under the handle's root (within its width) is
    straddled by the fingers and does not count (KITCHEN_SCENE3 pan: 88 mm instead of insert.handle's 116.5 mm)."""
    centre = np.array([0.0, 0.0]); u = np.array([0.0, 1.0])
    wall = [[-0.02, 0.06, 0.9], [0.02, 0.088, 0.942]]                       # slab across the handle direction, 40 mm wide
    block = [[-0.011, 0.074, 0.906], [0.011, 0.116, 0.939]]                 # under the root, within the 25 mm handle
    handle = [[-0.0125, 0.101, 0.929], [0.0125, 0.235, 0.958]]
    cor = np.vstack([_box("x", *b).corners for b in (wall, block, handle)])
    B = Body("pan", cor.min(0), cor.max(0), cor, [0, 1, 2])
    hg = (centre, u, [2], 0.235, 0.958, 0.025, 0.116, 0.0)
    assert abs(PR.true_wall(B, hg) - 0.088) < 1e-9


def test_pan_root_task_option_scope():
    assert PP().pan_root is False                                            # default: no root grasp (four suites, other tasks)
    for task in (N19, N22):
        assert suite_options.task_options("libero_90", task).get("pan_root") is True
    assert "pan_root" not in suite_options.SUITE_OPTIONS["libero_90"]
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.task_options(suite, N19) == {}
    others = [t for t, o in suite_options.TASK_OPTIONS["libero_90"].items() if o.get("pan_root")]
    assert sorted(others) == sorted([N19, N22])
