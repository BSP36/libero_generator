"""Execution parameters of insert (flat, so that the runner's --set key=value reaches every field)."""
from __future__ import annotations

from dataclasses import dataclass

from ...common.gripper import CLOSE_PROFILE, CLOSE_RATE


@dataclass
class CtrlParams:
    # tracking gains (common.control.Gains)
    g_rot: tuple = (0.0322, 0.0149, 0.0239)
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.30
    kr: float = 0.15
    close_profile: tuple = CLOSE_PROFILE
    close_rate: float = CLOSE_RATE
    grip_hold: int = 1            # the carry starts this many steps after both pads first touch the handle
    # planning choices applied on top of common.params.PlanParams
    axis_speed: bool = True
    w_max: float = 0.09
    # handle grasp (handle.py)
    handle_inset: float = 0.008   # pad centres this far inside the handle's outer edge (m)
    handle_depth: float = 0.009   # pad centres this far below the handle's top (m)
    palm_clear: float = 0.0       # hand bottom this far above the object's top at the grasp (m)
    wall_margin: float = 0.004    # fingers keep this from the object's wall (m)
    # enclosure and goal (enclosure.py)
    hand_margin: float = 0.006    # posed hand clearance to the enclosure at the goal and along the carry (m)
    carry_margin: float = 0.008   # held object clearance to every other body along the carry (m)
    floor_gap: float = 0.003      # set-down: object bottom this far above the enclosure floor when the fingers open (m)
    # carry (policy.py)
    v_insert: float = 0.030       # speed cap along the opening axis while carrying (m/step)
    release_wait: int = 4         # steps after the open command before the push-in (or the retreat)
    retreat: float = 0.03         # vertical retreat after the release when no push-in is needed (m)
    body_inside: float = 0.015    # carry goal: the body centre at least this far inside the opening plane (m)
    # push-in (pushin.py)
    door_margin: float = 0.005    # the handle ends this far inside the opening plane (m)
    push_over: float = 0.003      # push this much beyond the need (m)
    push_pitches: tuple = (30.0, 45.0, 60.0)  # tilt of the approach axis toward the opening (deg; first admissible)
    push_margin: float = 0.004    # posed clearance of the push moves to every body except the object (m)
    move_w: float = 0.09          # rotation speed of the pitched move behind the handle (rad/step)
    move_margin: float = 0.003    # posed clearance of the move behind the handle (m)
    push_below_top: float = 0.020  # contact this far below the handle's top (m)
    front_clear: float = 0.012    # pre-contact pose: lead fingertip point this far behind the handle (m)
    close_clear: float = 0.004    # the fingers close once they would clear the object by this (m)
    back_out: float = 0.010       # after the push: lead fingertip this far outside the opening plane (m)
    back_level: float = 0.040     # ... the hand vertical again this much further out (m)
    back_rise: float = 0.050      # ... and this much higher (m)
    v_contact: float = 0.006
    merge_touch: bool = True      # touch the handle and push it in one S-curve
    v_push: float = 0.010
    a_push: float = 0.0008
    # tilted handle insert (tilted.py, skills/tilted_insert.py)
    handle_tilt: float = 45.0     # smallest hand tilt about the finger axis at the grasp (deg; 0 = the vertical chain)
    tilt_max: float = 65.0        # largest tilt tried (deg)
    tilt_step: float = 5.0        # tilt grid (deg)
    tilt_max_turn: float = 30.0   # tilted only when the handle faces the opening within this (deg)
    tilt_grips: tuple = ((0.004, 0.009), (0.008, 0.009), (0.004, 0.014), (0.008, 0.014), (0.012, 0.009), (0.012, 0.014))  # (inset from the handle's outer edge, depth below its top) of the pad centre (m)
    tilt_margin: float = 0.003    # grasp / approach: hand to everything, open fingers to everything but the object (m)
    tilt_wall_margin: float = 0.003  # ... open fingers to the object's pieces other than the handle (m)
    tilt_arm_margin: float = 0.005  # ... wrist links at the grasp (m)
    tilt_pre: float = 0.040       # approach: pre-grasp pose this far back along the approach axis (m)
    tilt_v_in: float = 0.008      # ... speed of the move in (m/step)
    tilt_close_tol: float = 0.006  # close command: the hand within this of the grasp point across the approach axis (m)
    tilt_perturb: tuple = (0.0, 0.0, 0.0, 0.0)  # test only: the tilted grasp shifted (radial m, across m, z m, yaw deg)
    tilt_approach_kp: float = 0.0  # position feedback kp of the tilted approach and the hold (0 = off)
    tilt_sharp_arrive: float = 0.0  # the tilted approach's end retimed to a linear fall (sharpen_end gain; 0 = off)
    tilt_sharp_lift: float = 0.0  # the tilted carry's start retimed to a linear rise (sharpen_start gain; 0 = off)
    tilt_lift_lead: int = 0       # the tilted carry starts this many steps before the predicted pad contact (0 = off)
    tilt_contact_after: float = 0.0  # the close aims pad contact this many steps after the arrival
    tilt_close_lag: float = 0.015  # close command: the hand may still be this far back along the approach axis (m)
    tilt_blend: tuple = (1.0, 0.75, 0.5, 0.25, 0.0)  # overlap of the free move and the move in (fraction), first that keeps the margins
    tilt_carry_accel: float = 1.0  # carry: scale on a_max
    tilt_lower_blend: tuple = (1.0, 0.75, 0.5, 0.25)  # set-down joined into the carry's end: overlap fractions tried
    tilt_release_wait: int = 4    # steps after the open command before the retreat
    tilt_release_lead: int = 3    # the open command this many steps before the set-down ends
    tilt_release_gap: float = 0.003  # retreat as soon as the pad gap has grown by this (m; 0 = after tilt_release_wait)
    tilt_back: float = 0.120      # retreat: end this far outside along the opening axis (m) ...
    tilt_rise: float = 0.120      # ... and this much higher, the hand vertical again (m)
    tilt_back_axis: float = 0.040  # ... first this far back along the approach axis when the joined move does not clear (m)
    tilt_v_out: float = 0.010
    tilt_level_w: float = 0.06    # rotation speed of the levelling (rad/step)
    tilt_retreat_margin: float = 0.003
    tilt_via_rises: tuple = ()    # blocked tilted approach: via points this much over the pre-grasp pose (m); () = off
    tilt_carry_vias: tuple = ()   # blocked tilted carry: via points (m outside the release pose, m laterally); () = off
    tilt_lat_shifts: tuple = ()   # release: lateral offsets of the body centre from the interior's middle (m); () = off
    # sag-compensated handle carry (tilted.py sag_*, skills/tilted_insert.SagCarry)
    sag_comp: str = "auto"        # "auto" (a mug whose free height is below sag_window) | "on" | "off"
    sag_window: float = 0.015     # auto: free height (interior - object) below which the sag carry runs (m)
    sag_check_deg: tuple = (3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0)  # compensations checked at the carry start (deg)
    sag_neg_deg: float = 3.0      # ... and this much the other way (deg)
    sag_soft_margin: float = 0.003  # fallback hand margin of that check when none keeps hand_margin (m)
    sag_base_tol: float = 0.001   # ... the compensated path may read this much less than the plan (m)
    sag_gain: float = 1.0         # compensation = gain x the measured rotation of the mug in the grip
    sag_rate_deg: float = 2.0     # largest change of the compensation per step (deg)
    sag_shift_max: float = 0.015  # cap of the hand shift that keeps the mug's origin on the plan (m)
    sag_ki: float = 0.3           # integral gain on the mug's orientation error about the finger axis
    sag_int_max_deg: float = 10.0  # cap of that integral (deg)
    sag_kz: float = 0.2           # integral gain on the mug's height error
    sag_int_max_z: float = 0.006  # cap of that integral (m)
    sag_kr: float = 0.30          # rotation feedback gain during the sag carry (0 = the chain's kr)
    sag_kp: float = 0.0           # position feedback gain during the sag carry (0 = the chain's kp)
    sag_carry_accel: float = 0.6  # the sag carry's acceleration scale
    sag_release_deg: float = 3.0  # open only once the mug is within this of upright (deg) ...
    sag_release_wait: int = 20    # ... or after this many steps at the set-down
    # pitched insert of an object without a handle (pitched.py)
    fine_scene: str = "auto"      # its top grasp (skills.grasp_targets.TopGrasp): planning scene
    margin_levels: tuple = (1.0, 0.6, 0.3)
    contact_after: float = 0.0
    pan_insets: tuple = (0.020, 0.040, 0.060, 0.080, 0.100)  # raised handle: grip this far inside its outer end (m)
    pan_a_max: float = 0.0007     # acceleration limit of a pan's episode once its handle grasp is chosen (m/step^2)
    pitch_angles: tuple = (45.0, 47.5, 50.0, 52.5, 55.0, 57.5, 60.0, 65.0, 70.0, 80.0, 90.0)  # pitch toward the opening (deg; first admissible)
    pitch_depth: float = 0.010    # release: the object's origin this far inside the region's open side (m) ...
    pitch_min_depth: float = 0.008  # ... reduced down to this when the hand would come too close to the fixture (m)
    pitch_lat_margin: float = 0.030  # ... laterally nearest its start, this far inside the region's sides (m)
    pitch_floor_gap: float = 0.006  # ... the held object this far over the compartment's floor and under its ceiling (m)
    pitch_z_search: float = 0.060  # ... raised up to this much over the lowest admissible height (m)
    pitch_held_margin: float = 0.004  # held object to the shelf (m)
    pitch_obj_margin: float = 0.015  # held object and hand to every other body along the path (m)
    pitch_arm_margin: float = 0.010  # wrist links along the path (m)
    pitch_lat_n: int = 7          # lateral release positions tried over the region
    pitch_lift: float = 0.030     # path: lift at least this much before the turn / move (m) ...
    pitch_lift_clear: float = 0.010  # ... no horizontal move or turn before the site rose this much (m)
    pitch_w: float = 0.040        # turn / pitch speed (rad/step)
    pitch_v_in: float = 0.008     # straight-in speed (m/step)
    pitch_a_max: float = 0.0007   # acceleration limit of the whole pitched chain (m/step^2)
    pitch_timing: str = "scurve"  # time law of the path's moves: "scurve" | "minjerk"
    pitch_blend: tuple = (1.0, 0.75, 0.5, 0.25, 0.0)  # overlaps of lift / move / in (fractions), the largest that keeps the margins
    pitch_rises: tuple = (0.0, 0.04, 0.08, 0.12, 0.16)  # via point this much over the pre-insert pose (m)
    # shelf side-grasp option (skills/shelf_place.py; off by default)
    shelf_place: bool = False     # a rim object into an open compartment with the side grasp
    shelf_level_place: bool = False  # with shelf_place, any object without a handle by the level pinch
    stacked_preshape: bool = False  # read by approach_pick: the side grasp's partial opening
    # still-run removal options (skills/quality.py; off by default)
    q_handle_gate: float = 0.0    # close gate: a handle grasp counts as aligned up to this far off along the handle (m; 0 = off)
    q_handle_margin: float = 0.008  # ... and up to half the free opening less this across it (m)
