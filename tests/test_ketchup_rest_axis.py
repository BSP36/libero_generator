"""nested_rest_axis (the lean of a target on a loose support measured on its rest axis)."""
import numpy as np

from libero_generator.primitives.pick_and_place.params import CtrlParams
from libero_generator.common.rotation import rodrigues
from libero_generator.skills.grasp_targets import nested_lean_axis


def test_flag_default_off():
    assert CtrlParams().nested_rest_axis is False


def test_body_z_upright_unchanged():
    R = rodrigues(np.radians(20.0) * np.array([1.0, 0.0, 0.0]))       # a bowl leaning 20 deg in a ramekin
    z, i = nested_lean_axis(R)
    assert i == 2 and np.array_equal(z, R[:, 2])


def test_lying_mesh_frame_uses_body_y():
    # ketchup-like: the mesh lies in its frame, the init quaternion stands it up (body y vertical), 1 deg of real lean
    R = rodrigues(np.radians(1.0) * np.array([0.0, 1.0, 0.0])) @ rodrigues(np.radians(-90.0) * np.array([1.0, 0.0, 0.0]))
    assert np.degrees(np.arccos(R[2, 2])) > 85.0                        # body z reads ~90 deg although it stands
    z, i = nested_lean_axis(R)
    lean = np.degrees(np.arccos(np.clip(z[2], -1, 1)))
    assert i in (0, 1) and lean < 2.0
