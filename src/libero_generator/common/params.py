"""Planning parameters shared by the motion skills (speed / acceleration limits, clearance
margins, grasp geometry, carry options). Primitives may extend them."""
from __future__ import annotations

from dataclasses import dataclass

@dataclass
class PlanParams:
    v_max: float = 0.013          # cruise speed limit, m/step
    a_max: float = 0.0013         # acceleration limit, m/step^2
    v_cap: float = 0.013          # hard cap after the variation's speed scale, m/step
    v_app: float = 0.005          # final approach speed limit, m/step
    bulge_rel_max: float = 0.0    # approach bow at most this fraction of the approach's horizontal distance (0 = off)
    w_max: float = 0.06           # rotation speed limit, rad/step
    margin_xy: float = 0.010      # horizontal clearance added to every gripper part
    margin_z: float = 0.012       # vertical clearance over every obstacle top
    floor_clear: float = 0.006    # finger tips above the support surface at the grasp
    palm_clear: float = 0.008     # palm above the object top at the grasp
    entry_tol: float = 0.004      # horizontal distance to the grasp point below which fingers may pass the object top
    open_gap: float = 0.0         # finger pad gap when fully open (0 = from the scene)
    width_margin: float = 0.012   # open gap must exceed the object width by this much
    min_overlap: float = 0.010    # fingers must reach at least this far below the object top
    comfort_xy: float = 0.015     # yaw choice: extra horizontal clearance that is still worth paying rotation for
    w_clear: float = 1.0          # yaw choice: cost per mm of that extra clearance missing
    w_clear_rim: float = 3.0      # the same for rim grasps (common.grasp_rim)
    w_offset: float = 0.4         # yaw choice: cost per mm of grasp-point offset
    w_square: float = 1.0         # yaw choice: cost per degree of misalignment with a principal axis
    raise_max: float = 0.006      # yaw choice: the grasp may go up to this much higher to clear a neighbour's top
    w_raise: float = 2.0          # ... at this cost per mm
    max_skew: float = 20.0        # elongated footprints: never close more than this many degrees off a principal axis
    fit_strip: float = 0.0        # > 0: the fit check uses the footprint's extent inside a finger strip of this half width (m)
    turn_clear_z: float | None = None  # skewed-close check skips bodies at least this far above the target's top (m; None = skips none)
    grasp_perturb: tuple = (0.0, 0.0, 0.0, 0.0)  # test only: the box grasp shifted (along the finger axis m, across m, z m, yaw deg)
    rb_grasp: tuple = (0.0, 0.0, 0.0, 0.0)  # test only: every first-contact pose shifted by (dx, dy, dz m, dyaw deg)
    rb_place: tuple = (0.0, 0.0, 0.0)  # test only: the place / release point shifted by (dx, dy, dz) m
    rb_lead: int = 10             # blend length of rb_grasp / rb_place (steps)
    rb_scope: str = "all"         # test only: "all" = rb_grasp on every first contact; "pick" = only approach_pick's
    floor_clear_low: tuple = (0.0, 0.0)  # (h, clear) m: a box lower than h keeps its fingertips `clear` above the support
    low_box_depth: tuple = ()     # (h_max, tip, tip_lo, tip_hi) m: a box lower than h_max is grasped `tip` above its bottom; () = off
    low_rim_floor: tuple = ()     # (h_max, clear) m: a rim grasp of a body lower than h_max keeps `clear` above the support; () = off
    substeps: int = 4             # constraint check resolution per step
    level: bool = True            # also remove the initial tilt (approach axis -> straight down)
    mode: str = "blend1"          # "L" sharp corner | "blend1" one min-jerk descent | "blend2" drop + approach
    timing: str = "scurve"        # horizontal time law: "scurve" | "minjerk"
    timing_v: str = "minjerk"     # vertical time law: "minjerk" | "scurve"
    carry_path: str = "arc"       # transport shape: "arc" | "profile" (one rise curve shaped by the route's height profile)
    carry_n: float = 3.0          # profile: superellipse exponent of the rise curve
    carry_power: tuple = (2.0, 3.0)  # profile: exponents of the diagonal-start family
    carry_h0_step: float = 0.005  # profile: straight-lift candidates
    carry_L_step: float = 0.005   # profile: rise-length candidates
    carry_an: float = 0.0012      # profile: lateral acceleration limit on the curve (m/step^2)
    carry_smooth: int = 5         # profile: box smoothing of the speed row (steps)
    min_lift: float = 0.03        # transport: lift at least this much above the grasp height
    tr_margin_z: float = 0.020    # transport: vertical clearance of the held object / gripper over obstacle tops
    place: str = "drop"           # "drop": stop over the destination and release | "plunge": carry the object into the goal region
    plunge_depth: object = 0.015  # plunge: body origin this far below the region top at the planned end (m), or "deep"
    plunge_wall: float = 0.005    # plunge: parts below the rim must stay this far inside the region's xy box
    twist: float = 0.0            # transport: gripper yaw follows this fraction of the hand's azimuth change about the robot base
    axis_speed: bool = False      # speed / acceleration limits per world axis instead of on the path norm
    v_norm_cap: float = 0.018     # axis_speed: cap on the path-norm speed, m/step
    v_blend: float = 0.0          # short vertical moves last at least this fraction of the overlapped horizontal ramp (0 = shortest)
    setdown_h1_min: float = 0.0   # profile place path: the straight vertical set-down is at least this long (m; 0 = off)
    setdown_blend: float = 0.0    # place lmove: the set-down lasts at least this fraction of the horizontal ramp it overlaps
    corner_tol: float = 0.0       # no timing clears the profile: accept a dip into margin_z of at most this (m; 0 = off)
    start_unclear: bool = False   # an approach starting below the height profile is checked only from where its rise clears it
    corner_r: float = 0.0         # within this horizontal distance of the grasp xy the height profile does not bind (m; 0 = off)
    fallback_no_worse: bool = False  # no descent timing clears the profile: the shortest whose margin is no worse than the sharp L's
    rise_extra: float = 0.003     # approach starting below the height profile: rise this much above its top
    terminal_unclear: bool = False  # grasp pose inside the margins: hold the profile everywhere but at the grasp xy
    yaw_neutral: object = None    # world yaw (rad) of the hand at its neutral wrist angle; when set, grasp yaws are also charged
    w_wrist: float = 0.5          # ... this cost per degree the final hand yaw is from it
