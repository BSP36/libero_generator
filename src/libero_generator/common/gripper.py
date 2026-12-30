"""Measured dynamics of the Panda gripper in the evaluation environment.

Closing: after the close command the pad gap shrinks by CLOSE_PROFILE (cumulative, m) - one step of
dead time, two of ramp - then by CLOSE_RATE per step. Releasing: the object starts to fall
RELEASE_A + RELEASE_B * held pad gap [mm] steps after the open command (how far the fingers squeezed past
contact hardly matters).
"""
from __future__ import annotations

import numpy as np

CLOSE_PROFILE = (0.0, 0.0008, 0.0051, 0.0118, 0.0200, 0.0290, 0.0384)
CLOSE_RATE = 0.0094
RELEASE_A, RELEASE_B = 1.32, 0.108


def steps_to_close(travel: float, profile=CLOSE_PROFILE, rate: float = CLOSE_RATE) -> float:
    """Steps after the close command until the pad gap has shrunk by `travel` (m)."""
    prof = np.asarray(profile)
    if travel <= prof[-1]:
        return float(np.interp(travel, prof, np.arange(len(prof))))
    return float(len(prof) - 1 + (travel - prof[-1]) / rate)


def release_lag(gap_m: float, model=(RELEASE_A, RELEASE_B)) -> float:
    """Predicted steps from the open command until the held object starts to fall."""
    return float(model[0] + model[1] * gap_m * 1000.0)
