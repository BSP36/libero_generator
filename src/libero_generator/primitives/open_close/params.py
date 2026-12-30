"""Execution parameters of open_close (flat, so that the runner's --set key=value reaches every field)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CtrlParams:
    # tracking gains (common.control.Gains)
    g_rot: tuple = (0.0322, 0.0149, 0.0239)
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.40
    kr: float = 0.15
    rot_kr: float = -1.0          # > 0: rotation feedback gain of this primitive's tracker instead of kr
    # planning choices applied on top of common.params.PlanParams
    axis_speed: bool = True
    w_max: float = 0.09           # rotation speed limit of the approach (rad/step)
    margin: float = 0.010         # posed clearance of the approach (m)
    # drawer pull: "hook" (closed fingers, hand pitched, tip behind the bar) | "slot" (a finger dropped into the slot
    # behind the bar) | "press" (closed fingertips on the bar top) | "pinch" (pads on the bar's top and bottom faces)
    pull_mode: str = "auto"       # "auto": "slot" where its pull keeps slot_margin, else "hook"; or one of the modes
    slot_margin: float = 0.001    # slot: approach clearance (m)
    slot_close: bool = False      # slot: close on the bar before the pull (False: the open rear finger drags the bar)
    pinch_hold: int = 6           # pinch: steps at the bar while the fingers close
    pinch_lead: int = 4           # pinch: close command this many steps before the hold starts
    pitch_choices: tuple = (45.0,)  # hook: tilt of the approach axis toward the cabinet (deg; first admissible)
    slot_play: float = -1.0       # hook: free play required on both sides of the inserted tip in the slot (m; -1 = off)
    contact_margin: float = -1.0  # hook: clearance of the contact moves to every box but the target drawer (m; -1 = recorded only)
    front_clear: float = 0.03     # pre-contact pose: fingertips this far in front of the handle / door (m)
    over_z: float = 0.004         # hook: tip this far above the bar top when moving over it (m)
    hook_depth: float = 0.007     # hook: planned lowest tip point this far below the bar top (m)
    edge_behind: float = -0.004   # hook: lowest tip point this far behind the bar's back face (m; negative: on the bar top)
    pull_dz: float = -0.006       # hook: the pull also moves this much vertically (m; negative: down)
    press_depth: float = 0.005    # press: fingertips this far below the bar top (m)
    v_contact: float = 0.006      # speed of the moves into contact (m/step)
    v_pull: float = 0.010         # pull / push speed (m/step)
    a_pull: float = 0.0008        # pull / push acceleration (m/step^2)
    over_travel: float = 0.030    # move the joint this far beyond the threshold (m for slides, rad for hinges)
    # drawer pull with something standing in front of the drawer (off by default)
    sweep_slow: bool = False      # the pull brakes near the threshold when the free room ahead of the drawer is below sweep_room
    sweep_room: float = 0.04      # m
    sweep_v: float = 0.0015       # path speed the pull brakes to (m/step)
    sweep_past: float = 0.0005    # the pull stops this far beyond the threshold (m)
    sweep_dr: float = 0.08        # largest change of the time-warp rate per step
    sweep_pred: float = 1.0       # brake on the joint distance expected after the step (minus this x the last step's joint change)
    # contact allowance (runtime/allowance.py; off by default)
    contact_allowance: bool = False
    allow_carried: float = 0.0005  # sweep: objects this close to the moving part at the start ride on / in it and are skipped (m)
    allow_push_gap: float = 0.010  # push_blocked: the blocking object's points this close in front of the bar's face (m)
    allow_v: float = 0.0015       # speed of the fixture's part through the contact zone (m/step)
    allow_lead: float = 0.010     # the slow zone starts this far before the first contact (m)
    allow_entry_pitches: tuple = (0.0, 10.0, 20.0)  # push_blocked: pitch of the entry between the bar and the object (deg)
    allow_repitch_after: tuple = (0.04, 0.06)  # ... held for this much of the push, then turned to a push_pitches pitch (m)
    allow_repitch_v: float = 0.004  # ... at this site speed (m/step)
    allow_door_v: float = 0.0     # the same for a hinged door's close (m/step; <= 0: the door push keeps its speed)
    # drawer close with an object standing in front of the bar (off by default)
    push_side: bool = False       # pitched fingertip pushes at offsets along the bar, the last push family tried
    push_side_step: float = 0.005  # offsets along the bar from its centre in this step (m)
    # drawer push
    push_pitches: tuple = (30.0, 40.0, 50.0, 60.0)  # tilt of the approach axis toward the cabinet (deg; first admissible)
    push_yaws: tuple = ("bar",)   # hand yaw candidates in order: "bar" (finger axis along the bar) | "keep" (as the hand arrives)
    contact_margin_push: float = 0.004  # posed clearance of the push to every box except the target drawer (m)
    push_palm: str = "top"        # vertical hand pushing the front, tried first for "top" (the highest drawer) | "all" | "off"
    push_over: bool = True        # no admissible push_pitches pose: pitched fingertips on the front panel above the bar
    approach_budget: int = 1500   # posed path checks the approach's rise search may spend (0 = unlimited)
    ray_lifts: tuple = (0.01, 0.02, 0.03, 0.05, 0.08)  # palm / over pushes: a start within the margin first lifts by the smallest that clears (m)
    ray_lift_hold: int = 6        # ... after this many steps at rest
    gap_pitches: tuple = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)  # push_over: pitches of the fingers lowered between the object and the bar (deg)
    gap_out: float = 0.003        # ... this far in front of the contact (m)
    gap_rise: float = 0.05        # ... from this far above (m)
    open_lifts: tuple = (0.01, 0.02, 0.03, 0.05, 0.08)  # ray_lifts for an Open whose start is within the margin (m)
    wrist_turn_max: float = 60.0  # slot pull: a yaw turn above this picks the half-turn keeping joint 7 nearer wrist_mid (deg)
    wrist_mid: float = 0.0        # rad
    slot_front_in: float = 0.04   # slot pull from a start within the margin: approach to this far out, then straight in (m; 0 = off)
    ray_v_touch: float = 0.003    # palm / over pushes: speed at the contact (m/step; 0 = one S-curve)
    ray_level_w: float = 0.035    # palm / gap / over pushes: levelling rate after them (rad/step; 0 = the composer's)
    ray_v_approach: float = -1.0  # palm / gap / over pushes: approach cruise speed (m/step; -1 = v_max)
    lift_join: tuple = (1.0, 0.5, 0.25)  # lift from a blocked start + approach joined, overlaps tried; () = off
    ray_level_lift: float = 0.05  # palm / gap / over pushes: the levelling moves the hand this far up and away (m; 0 = off)
    zy_bar_lift: float = 0.0      # the same after a pitched bar push (m; 0 = off)
    wn_hold_open: float = 0.0     # ray_lift_hold is skipped when the pads are already this far apart (m; 0 = off)
    slot_turn_hook: bool = True   # pull_mode auto: a slot pull that needs a yaw turn above wrist_turn_max takes the hook instead
    push_ray_over: float = 0.010  # palm / over pushes: joint distance beyond the close threshold (m)
    # door push
    door_yaw: str = "neutral"     # "neutral" (finger axis along the door) | "keep" (as the hand arrives)
    door_frac: float = 0.45       # contact point along the door from the hinge (fraction of its width)
    w_door: float = 0.06          # angular speed (rad/step)
    door_front_clear: float = 0.03  # pre-contact pose: fingers this far in front of the door (m)
    door_accel: float = 0.2       # angular acceleration as a fraction of w_door per step
    # door open (mode open_door)
    door_open_w: float = 0.035    # opening arc angular speed (rad/step)
    door_open_press: float = 0.010  # planned this far into the handle's face (m)
    door_open_over: float = 0.12  # planned beyond the open threshold (rad)
    door_open_a_max: float = 0.0009  # approach acceleration limit (m/step^2; 0 = PlanParams.a_max)
    door_open_v_contact: float = 0.004  # speed of the move onto the handle (m/step)
    door_open_accel: float = 0.07  # arc acceleration as a fraction of door_open_w per step
    door_open_blend_move: float = 0.0  # overlap of the move onto the handle and the push
    door_open_press_ramp: int = 16  # > 0: the press builds up over this many steps of the push
    door_open_touch_gap: float = 0.003  # ... the move onto the handle ends at rest this far short of the face (m)
    door_open_zclear: float = 0.006  # the hand box this far above the door's top (m)
    door_open_finger_deg: float = 90.0  # finger axis angle from along the door (0) toward across it (90) (deg)
    door_open_yaw_follow: float = 0.5  # hand yaw turn as a fraction of the door's (1 = rigid with the door)
    door_open_tilt_deg: float = 8.0  # hand tilt about the site in the last part of the push (deg)
    door_open_tilt_from: float = 0.5  # ... from this fraction of the arc on
    door_open_tilt_rise: float = 0.006  # ... rising this much (m)
    door_open_tclear: float = 0.010  # every part below the door's top this far outside its front plane (m)
    door_open_clear: float = 0.03  # pre-contact pose: this far beyond the handle face along the door (m)
    release_wait: int = 15        # steps
    # joining the moves (no stop between the approach, the move into contact and the pull / push)
    blend_modes: tuple = ("pull_hook", "push_drawer", "push_door", "pull_slot", "open_door")  # modes whose moves are joined
    blend_approach: float = 0.5   # overlap approach -> first contact move (fraction of the shorter)
    blend_contact: float = 0.5    # overlap between the contact moves
    blend_move: float = 1.0       # overlap last contact move -> pull / push
    slot_tip_depth: float = 0.012  # slot pull: fingertips this far below the bar top at the bottom of the drop (m)
    blend_rest: float = 0.003     # at most this much of the approach still to go when the hand reaches the bar (m)
    retime_modes: tuple = ("push_door",)  # modes whose joined path runs with one speed law at the push speed
    w_approach: tuple = (("push_drawer", 0.06),)  # ((mode, rad/step), ...): a mode's approach rotation speed instead of w_max
    v_approach: float = -1.0      # joined modes: approach cruise speed (m/step; -1 = v_max)
    blend_tol: float = 0.0005     # the joined path may come this much closer to the other boxes than the chain did (m)
    blend_skip_start_touch: float = 0.0  # bodies this close to the hand at the start are left out of the blend guard (m; 0 = off)
    blend_closing_fingers: bool = False  # a join is accepted only when it reaches the drawer after the fingers are predicted closed
    blend_open_gap: float = 0.080  # fully open pad gap assumed by blend_closing_fingers (m)
    tail_approach_margin: float = 0.013  # tail-in of a levelling: the approach planned from its end keeps this (m)
    tail_margin: float = 0.005    # tail-in (skills/tail_in.py): open-hand clearance before the joined path leaves the move (m)
    tail_tol: float = 0.0005      # ... tolerance on it (m)
    tail_overlaps: tuple = (1.0, 0.75, 0.5, 0.25)  # ... overlap fractions tried
    tail_rot_direct: float = 0.0  # > 0: a levelling and the approach's turn become one turn when that saves more than this (rad)
    tail_rot_level_w: float = 0.07  # ... levelling rate after a palm / gap / over push with tail_rot_direct (rad/step)
    # grasp-open of a hinged door (microwave.py; default off)
    mw_grasp_open: bool = False   # Open(hinged door): pinch the handle bar and swing the door rigidly (mode open_door_grasp)
    mw_open_clear: float = 0.07   # pre-contact pose this far out from the bar along the door's normal (m)
    mw_open_v_contact: float = 0.008  # speed of the straight move onto the bar (m/step)
    mw_open_finger_sign: int = 0  # finger axis +radial (1) / -radial (-1) / the smaller turn from the start (0)
    mw_open_pitch: float = 40.0   # approach axis pitched down from the horizontal (deg)
    mw_open_depth: float = 0.0    # pad centre this far behind the bar's depth centre (m)
    mw_open_hold: int = 0         # steps at the bar before the arc starts
    mw_open_lead: int = 6         # the close command this many steps before the hand reaches the bar
    mw_open_w: float = 0.055      # arc angular speed (rad/step)
    mw_open_accel: float = 0.12   # arc acceleration as a fraction of mw_open_w per step
    mw_open_over: float = 0.27    # planned beyond the open threshold (rad)
    mw_open_release: int = 2      # steps holding still while the fingers open at the end of the arc
    mw_open_back: float = 0.03    # then back out along the door's normal this far (m) ...
    mw_open_back_rise: float = 0.01  # ... rising this much (m)
    mw_open_v_back: float = 0.008  # ... at this speed (m/step)
    mw_open_home: bool = True     # after backing out: over the door's top to a pose in front of the opening
    mw_home_radial: float = 0.10  # ... that pose: this far from the hinge along the closed door (m)
    mw_home_out: float = 0.10     # ... this far out from the closed door's front (m)
    mw_home_dz: float = 0.06      # ... at least this much above the bar's grip height (m)
    mw_home_up: float = 0.05      # ... and this much above the door's top (m)
    mw_home_w: float = 0.12       # ... rotation speed of that move (rad/step)
    mw_home_v: float = 0.018      # ... its speed (m/step)
    mw_home_blend: float = 0.5    # ... overlap of the rise and the move over (fraction of the shorter)
    mw_home_face: bool = False    # ... that pose faces the opening level instead of the grasp's start orientation
    mw_back_keep_tilt: bool = False  # with mw_open_home off, the composer does not level the hand after the back-off
    mw_home_low: bool = False     # ... that pose at the bar's grip height + mw_home_dz, not over the door's top
    mw_open_a_scale: float = 1.0  # acceleration scale of the contact move and the home move
    mw_sweep_min: float = 0.0     # infeasible when the door's sweep leaves less room than this to a movable object (m; <= -1 = off)
    # close-push options (closepush.py; default off)
    cp_graze: float = 0.0         # > 0: skip a push whose contact distance changes with the hand this much higher or lower (m)
    cp_graze_tol: float = 0.003   # ... changes by more than this (m)
    rc_graze: float = 0.0         # turned cabinet (push direction more than rc_deg off the world axes): grazing band (m; 0 = off)
    rc_deg: float = 5.0           # deg
    rc_shift: float = 0.0         # turned cabinet: the contact moves this far along the bar toward the robot's base (m; 0 = off)
    rc_stall_n: int = 0           # turned cabinet: a push whose drawer and hand have stopped for this many steps ends there (0 = off)
    rc_over: float = 0.0          # turned cabinet: a pull is planned this much further than over_travel (m; 0 = off)
    cp_wrist: bool = False        # pitched bar push: the half-turn keeping joint 7 nearer wrist_mid
    # hook wrist half-turn (hookwrist.py; default off)
    oc_hook_wrist: bool = False   # hook pull: plan both half-turns of the hand's yaw and take the one with the larger joint-7 margin
    oc_wrist_margin: float = 0.6  # joint-7 margin below which the other half-turn is considered (rad)
