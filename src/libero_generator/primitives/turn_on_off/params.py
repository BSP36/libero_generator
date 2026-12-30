"""Execution parameters of turn_on_off (flat, so that the runner's --set key=value reaches every field)."""
from __future__ import annotations

from dataclasses import dataclass

from ...common.gripper import CLOSE_PROFILE, CLOSE_RATE


@dataclass
class CtrlParams:
    # tracking gains (common.control.Gains)
    g_rot: tuple = (0.0322, 0.0149, 0.0239)
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.50              # position feedback gain
    kr: float = 0.15
    # planning choices applied on top of common.params.PlanParams
    axis_speed: bool = True       # per-axis speed limits for the approach (with the lean below)
    level: bool = False           # approach axis straight down (off: keep the start tilt; levelling twists the hand
                                  # in the cramped pose next to the robot base)
    # gripper model (common.gripper)
    close_profile: tuple = CLOSE_PROFILE
    close_rate: float = CLOSE_RATE
    contact_after: float = 0.0    # aim pad contact this many steps after the arrival
    grip_hold: int = 1            # the turn starts this many steps after both pads touch the ridge
    align_margin: float = 0.008   # close once the ridge is inside the open fingers with this margin (offsets along the ridge are harmless)
    # turn (policy.py)
    turn_margin: float = 0.15     # turn this far beyond the threshold (rad)
    lean_deg: float = 10.0        # near the robot base, lean the hand back toward the base by up to this much (the reference leans
    lean_from: float = 0.45       # ~15 deg there): full lean at lean_full m from the base, none beyond lean_from m
    lean_full: float = 0.30
    grip_offset: float = 0.025    # grasp this far along the ridge from the hinge (pads push the ridge while turning)
    terminal_unclear: bool = True # a grasp pose inside the planning margins (no side clear: knob turned far, LIBERO-90 turn off)
                                  # is approached by a blended descent with only the last part vertical, not a sharp L
                                  # (common.params.PlanParams.terminal_unclear; no-op when the grasp is clear, as in the four suites)
    wrist_guard: bool = True      # take the other half-turn of the pinch when the preferred one plus the turn would drive joint 7
    wrist_margin: float = 0.35    # past its limit less this (rad) (LIBERO-90 turn off from 1.8 rad; four suites never switch)
    side_fallback: bool = True    # grasp on the base side of the ridge when the preferred (far) side is not clear of the fixture
                                  # (LIBERO-90 turn off: the turned ridge puts the far finger over the burner; never needed in the
                                  # four suites, whose knobs start at q = 0)
    turn_scale: float = 1.45      # planned hand rotation per knob rotation still needed (rotation lag, compliance, slip);
                                  # the goal ends the episode as soon as the threshold is crossed
    w_turn: float = 0.09          # turn cruise speed (rad/step; rotation saturates at ~0.11 rad/step)
    a_turn: float = 0.015         # turn acceleration limit (rad/step^2)
    a_turn_off: object = 0.007    # the same for a turn off (None: a_turn); only LIBERO-90 turns a knob off (N-40)
    turn_extra: float = 0.25      # if the goal has not held at the end of the turn, continue this much further (once)
    release_wait: int = 20        # steps to wait for the goal after the turn
    lift_out: bool = False        # in a sequence: lift the fingertips margin_z over the ridge before the next step moves sideways
                                  # (retreat_after; on, the four-suite L-03 changes; LIBERO-90 N-46 needs it)
    knob_perturb: tuple = (0.0, 0.0, 0.0)   # test only: the knob grasp shifted (along the ridge, across it = finger axis, z; m)
    turn_sharp_arrive: float = 0.0    # 0 = off: in a sequence with a next step, the knob approach's end retimed to a linear
                                      # fall (common.timing.sharpen_end gain)
    turn_start_lead: int = 0      # 0 = off: in a sequence with a next step, the turn starts this many steps before the predicted
                                  # pad contact (grip_settle)
    turn_rise_v: float = 0.0      # 0 = off: in a sequence with a next step, the hand starts rising at this speed (m/step) while
    turn_rise_lead: int = 8       # the turn still runs, turn_rise_lead steps before the planned turn end (speed ramped up over
    turn_rise_ramp: int = 6       # turn_rise_ramp steps, at most turn_rise_max in all); the pads slide up the ridge (17 mm overlap)
    turn_rise_max: float = 0.008  # and the next step's lift-out takes over the rise speed (composer rise_v)
    turn_rise_q: float = 0.0      # ... or earlier, once the knob has covered this fraction of the way to its threshold (0: lead only)
    turn_rise_ref: bool = False   # ... the lift-out starts from the rise's reference position (the hand lags it by ~3 mm), not the hand's
