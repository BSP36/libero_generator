"""Execution parameters of pick_and_drop: the union of its skills' parameters (flat, so that the runner's --set
key=value reaches every field). The defaults and the reasons for them live in the skill modules."""
from __future__ import annotations

from dataclasses import dataclass

from ...skills.approach_pick import ApproachPickParams, FlowParams
from ...skills.base import TrackingParams
from ...skills.grasp_targets import TopLeanParams
from ...skills.grip_settle import GripSettleParams
from ...skills.lift_arc_drop import LiftArcDropParams
from ...skills.verify_lift import VerifyLiftParams


@dataclass
class CtrlParams(FlowParams, TopLeanParams, VerifyLiftParams, LiftArcDropParams, GripSettleParams, ApproachPickParams, TrackingParams):
    lead_in_margin: float = 0.005     # lead-in (skills/lead_in.py; as pick_and_place CtrlParams): used only after a step that hands
    lead_in_tol: float = 0.0005       # over a lift-out (release_lift; no four-suite step before a pick_and_drop asks for one)
    lead_in_settle: float = 0.005
    lead_in_wait: int = 8
    lead_in_overlaps: tuple = (1.0, 0.75, 0.5, 0.25)
    release_lift: float = 0.0     # 0 = off: in a sequence, the step after this one starts with a lift-out of this much joined into
                                  # its approach (skills/lead_in.py), taking over release_rise's motion (composer: no stop between the steps)
    pace: bool = False            # scripts/generate.py episode pacing (runtime/pace.py); on for libero_90 via runtime/suite_options.py
    pace_ref: str = "scene"     # pacing reference: "scene" (the scene's reference replay) or "task" (ops/pace_reference.json;
                                  # selected with --set pace_ref=task)
    # caddy options (skills/caddy.py; default off; same fields as pick_and_place's CtrlParams):
    # an object standing in a tight fixture compartment whose top grasp is infeasible at every margin level: exposed-top grasp
    caddy_grasp: bool = False
    caddy_no_fallback: bool = False     # enclosed and no exposed-top grasp: PlanningInfeasible (needs_skill) instead of the fallback
    caddy_wall_dist: float = 0.03       # fixture walls this close to the footprint on both sides of an axis = enclosed
    caddy_pad_overlap: float = 0.010    # the pads cover at least this much of the object below its top
    caddy_fixture_margin_z: float = 0.004   # vertical margin of the hand / fingers over fixture tops (movable bodies: margin_z)
    caddy_fixture_margin_xy: float = 0.004  # horizontal margin to fixture geoms (movable bodies: margin_xy)
    caddy_apertures: tuple = (0.045, 0.040, 0.036)   # reduced pad openings tried when the full opening does not fit (m)
    caddy_width_margin: float = 0.006   # ... the object fits a reduced opening with this much spare (full opening: width_margin)
    caddy_ap_band: float = 0.0015       # ... the approach holds the pad gap within this of the aperture
    caddy_skews: tuple = (0.0, 3.0, -3.0, 6.0, -6.0)   # finger axis off the thin axis (deg)
    caddy_offsets: tuple = (0.0, 0.005, -0.005, 0.010, -0.010, 0.015, -0.015)   # grasp point along the long axis (m)
    caddy_w_overlap: float = 1.0        # cost per mm of pad overlap (negative: deeper preferred) ...
    caddy_overlap_sat: float = 0.025    # ... up to this
    caddy_w_offset: float = 0.5         # cost per mm of offset
    caddy_w_skew: float = 1.0           # cost per deg of skew
    caddy_w_aperture: float = 1.0       # cost per mm of aperture reduction
    caddy_lower: bool = False           # In(obj, compartment) that the site-box lowered release cannot fit: carry it into the real
    caddy_lower_wall: float = 0.002     # interior (skills/caddy.lowered_release), this much to spare per side
    caddy_internal_grasp: bool = False  # a hollow object enclosed by fixture walls that no exposed-top grasp fits: internal grasp
    caddy_int_wall: float = 0.004       # ... the wall's half thickness (inner radius = rim geoms' median radius - this)
    caddy_int_clear: float = 0.008      # ... closed fingers keep this from the inner wall on the way in
    caddy_int_depth: float = 0.014      # ... fingertips at least this far below the rim (m)
    caddy_int_bottom: float = 0.008     # ... the inner bottom this far above the body's lowest point
    caddy_int_floor: float = 0.010      # ... fingertips at least this far above the inner bottom
    caddy_int_axis: str = "dest"        # ... finger axis toward the destination ("dest") or along the handle ("handle")
    caddy_int_accel: float = 0.3        # ... carry acceleration scale after an internal grasp
    # end of the caddy options
    # level-release options (skills/caddylevel.py; caddy_level, cl_*; default off): level, low release into a compartment
    caddy_level: bool = False
    cl_yaw_step: float = 5.0            # yaw candidates (deg, -90..90) for the held footprint in the compartment interior
    cl_yaw_tol: float = 0.002           # ... within this of the best side clearance the smallest turn wins (m)
    cl_wall: float = 0.004              # ... at least this per side, else the plain drop
    cl_wall_margin: float = 0.002       # descent: held-body corners below the wall tops keep this from the interior box
    cl_settle: int = 2                  # ... and only from this many steps after the horizontal move's end (the hand lags ~5 mm)
    cl_margin_z: float = 0.004          # ... corners / gripper parts this far above the wall tops count as above them
    cl_clear: float = 0.005             # release with the body origin this far above the contain region's top (before done)
    cl_slow_max: int = 4                # carry reference with this many slow steps (< 1 mm) at the corner: re-planned without the move delay
    cl_level_passes: int = 2            # hand turned by the measured hanging tilt this many times (0: no levelling)
    cl_level_at: int = 12               # ... first measurement this many steps into the carry
    cl_level_ramp: int = 12             # ... each turn min-jerk over this many steps
    cl_level_gap: int = 3               # ... next measurement this many steps after a turn ends
    cl_level_max: float = 20.0          # ... total turn at most this (deg)
    cl_internal_descent: float = 1.0    # descent acceleration scale after an internal grasp (on top of caddy_int_accel; 1.0 = no scaling)
    cl_center: bool = True              # at the descent start, the measured footprint re-centred in the interior (shift of the path)
    cl_center_ramp: int = 12            # ... measured at the end of the levelling (or this many steps before the move ends), min-jerk over
                                        # this many steps, done before the body goes below the walls
    cl_center_max: float = 0.012        # ... at most this (m)
    cl_follow_v: float = 0.0            # release: keep going down this much per step while the pads open (0: the plain release rise)
    cl_follow_after: float = 2.0        # ... the rise starts this many steps after the predicted release lag
    cl_level_track: float = 0.0         # after the passes, until the release: this fraction of the residual tilt fed back per step
    cl_level_rate: float = 0.5          # ... at most this per step (deg)
    # end of the level-release options
