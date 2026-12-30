"""Execution parameters of pick_and_place (flat, so that the runner's --set key=value reaches every field).
Kept separate from pick_and_drop's so that the two primitives are tuned independently."""
from __future__ import annotations

from dataclasses import dataclass

from ...common.gripper import CLOSE_PROFILE, CLOSE_RATE, RELEASE_A, RELEASE_B
from ...skills.approach_pick import FlowParams
from ...skills.bridge import BridgeParams


@dataclass
class CtrlParams(BridgeParams, FlowParams):
    # tracking gains (common.control.Gains)
    g_rot: tuple = (0.0322, 0.0149, 0.0239)
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.30
    kr: float = 0.15
    rot_kr: float = -1.0          # > 0: rotation feedback gain of the tracker instead of kr
    rot_kr_w_lo: float = 0.0      # > 0: rot_kr only while the planned turn rate stays at most this (rad/step)
    rot_kr_w_hi: float = 0.028    # plain kr from this turn rate on (rad/step), linear between
    rot_kr_hold: int = 15         # window of the planned turn rate (steps)
    rot_kr_rate: float = 0.2      # largest change of the gain per step
    # gripper models (common.gripper)
    close_profile: tuple = CLOSE_PROFILE
    close_rate: float = CLOSE_RATE
    release_model: tuple | None = (RELEASE_A, RELEASE_B)
    contact_after: float = 0.0    # aim pad contact this many steps after the arrival
    grip_hold: int = 1            # the place move starts this many steps after both pads first touch the object
    # planning options applied on top of common.params.PlanParams
    axis_speed: bool = True       # per-axis speed limits (common.timing.axis_limits)
    v_blend: float = 1.0          # short vertical moves last at least this fraction of the horizontal ramp they overlap
    w_max: float = 0.09           # rotation speed limit, rad/step
    split_extent: float = 0.0     # clearance scene: split bodies wider than this into geom boxes (0 = every multi-geom body)
    slice_tilted: float = 0.005   # clearance scene: cut tilted boxes so each slice's top is within this of its real height (0 = off)
    fixture_margin_xy: float | None = 0.005  # clearance scene: horizontal margin to fixtures (None = margin_xy)
    refine_hand: bool = True      # clearance scene: hand from its mesh in two height bands (common.scene.refine_hand)
    margin_levels: tuple = (1.0, 0.6, 0.3)  # scale on margin_xy / margin_z, tried in order until a grasp is admissible
    # grasp choice and rim grasp
    grasp: str = "auto"           # "auto" (box grasp when it fits, else rim) | "box" | "rim"
    rim_depth: float = 0.021      # pad centres this far below the rim (m)
    rim_palm_clear: float = 0.0   # palm this far above the rim (m)
    rim_depth_var: tuple = (-0.002, 0.003)  # varied plans: rim_depth offset range (m)
    rim_raise_max: float = 0.006  # the grasp may go up to this much higher before the margins shrink (m)
    rim_w_raise: float = 2.0      # cost per mm of that raise
    grasp_dz_var: tuple = (-0.005, 0.005)  # varied plans: box grasp height offset range (m)
    grasp_var_overlap: float = 0.015  # ... raised only while the fingers reach this far below the object top (m)
    rim_radius_bias: float = 0.0  # site this much outside the rim geoms' median radius (m)
    rim_w_reach: float = 0.5      # cost per mm of extra reach from the robot base
    rim_reach_soft: float = 0.82  # rim points farther than this from the robot base (m) cost rim_w_far per mm
    rim_w_far: float = 5.0
    rim_lean_deg: float = 8.5     # lean the hand's top toward the robot base by up to this much (deg; 0 = off)
    rim_lean_by: str = "elbow"    # what sets the lean: "elbow" (rim_lean_q4) | "dist" (rim_lean_from .. rim_lean_full)
    rim_lean_from: float = 0.70   # "dist": no lean up to this distance from the base (m)
    rim_lean_full: float = 0.80   # "dist": full lean from this distance on (m)
    rim_fold_q4: float | None = -2.7  # elbow angle (rad) past which the rim angle is chosen again (None = off)
    rim_fold_w_reach: float = -0.5  # ... with this cost per mm of reach beyond the centre
    rim_fold_gain: float = 0.15   # ... kept when the elbow opens by this much (rad)
    rim_lean_q4: tuple = (-0.6, -0.3)  # "elbow": elbow joint angles (rad) between which the lean goes from none to full
    rim_lean_back: float = 0.09   # "elbow": also lean fully when the carry heads this far back toward the base (m; 0 = off)
    rim_lean_back_q4: float = -1.2  # ... and the solved elbow is above this (rad)
    rim_carry_axis_speed: bool = True  # per-axis speed limits while carrying (False: path-norm limits)
    rim_snap_normals: bool = False  # only at the wall segments' face normals
    rim_handle_clear: float = 35.0  # body with a handle: rim points within this angle of the handle are skipped (deg)
    rim_handle_offsets: tuple = (0.0,)  # ... finger-axis offsets from the radial direction tried (deg)
    rim_w_offset: float = 0.3     # ... cost per degree of offset
    rim_oblique_mesh: bool = False  # ... the oblique finger check with the fingers' collision meshes instead of their boxes
    rim_turn_relief: tuple = ()   # (deg, w): a wrist turn above deg chooses the rim angle again with w_clear_rim = w; () = off
    rim_handle_w_rot: float = 1.0  # body with a handle: weight of the wrist turn in the rim-angle cost
    stacked_rim_bias: float = -0.0015  # target nested in a loose object: pads this far outward (m; negative = inward)
    nested_tilt: bool = False     # nested target: hand pitched to the wall's flare and rolled toward the target's lean
    nested_pitch_frac: float = 0.67  # ... pitch = flare x this
    nested_roll_frac: float = 0.6  # ... roll = lean x this
    nested_tilt_max: float = 12.0  # ... both capped at this (deg)
    nested_lift_h: float = 0.0    # ... the first part of the lift along the target's own axis (m; 0 = vertical)
    nested_unroll: float = 0.0    # ... the hand turned back by this fraction of the lean after the lift
    nested_unroll_steps: int = 20  # ... over this many steps
    nested_rest_axis: bool = False  # ... the lean measured on the body axis closest to world z instead of body z
    stacked_contact_after: int = 6  # nested target: pad contact this many steps after the arrival
    rim_sag_deg: float = 20.0     # tilt of the held object about the grip assumed for the carry clearance (deg)
    rim_sag_max_drop: float | None = None  # cap on the drop of the held object's far end that the sag implies (m; None = off)
    # rim grasp pitched to the wall's flare (rim_pitch.py)
    rim_pitch: bool = True
    rim_pitch_frac: float = 1.0   # pitch = min(frac x flare, rim_pitch_max)
    rim_pitch_max: float = 12.0   # deg
    rim_pitch_step: float = 2.0   # pitch grid (deg)
    rim_pitch_clear: float = 0.005  # 3-D clearance of the open gripper to every other body (m)
    rim_pitch_floor: float = 0.004  # lowest gripper point above the support (m)
    # place (place.py)
    press: float = 0.004          # 'touch': planned held-object bottom this far below the landing surface (m)
    region_table_top: bool = False  # On(obj, table region): the landing surface is the table top under the goal
    region_press: float | None = None  # ... planned held-object bottom this far below it (m; None = press)
    region_setdown_blend: float = 0.0  # ... PlanParams.setdown_blend of that set-down (0 = off)
    goal_zone: float = 0.010      # radius around the goal inside which the held object may go below the destination's top (m)
    start_zone: float = 0.012     # radius around the start inside which nothing is required (m)
    dest_margin: float = 0.004    # gripper parts over the destination inside the goal zone (m)
    support_margin_z: float | None = 0.008  # clearance over a table outside the start zone (m; None = tr_margin_z)
    dest_near_margin: float | None = 0.008  # clearance over the destination outside the goal zone (m; None = tr_margin_z)
    place_path: str = "corner"    # "lmove" (lift / move / set-down) | "profile" (shaped by the requirement profile) | "corner" (filleted L)
    place_lift_raises: tuple = ()  # extra cruise heights tried for a lift-move-set-down place (m)
    place_raise_cost: float = 2.0  # ... each cm of raise counted as this many steps
    place_raise_after: int = 5    # ... only when the unraised move starts this many steps into the lift
    corner_radius: float = 0.03   # corner: fillet radius (m)
    corner_lift: float = 0.055    # corner: only for a lift up to this (m) ...
    corner_dist: float = 0.15     # ... and a horizontal distance up to this (m)
    corner_flat_extra: int = 10   # corner: one constant speed over the whole path while it costs at most this many steps
    corner_an: float = 0.0012     # corner: lateral acceleration limit in the fillets (m/step^2)
    profile_an: float = 0.0012    # profile: lateral acceleration limit on the rise / fall curves (m/step^2)
    profile_flat_extra: int = 10  # profile: one constant speed over the whole carry while it costs at most this many steps
    lmove_raises: tuple = ()      # lmove: cruise raises also searched (m)
    profile_apex: float = 0.0     # profile: blend width where the rise and fall curves meet below the cruise (m)
    profile_resample: float = 0.0  # profile: arc-length spacing of the time-law grid (m; 0 = off)
    profile_resample_h: float = 0.0  # ... only for a held object at least this tall (m)
    speed_scale: float = 0.95     # nominal speed scale on v_max, a_max, v_app
    speed_var: tuple = (0.97, 1.03)  # variation speed scale range on top of it
    pace: bool = False            # episode pacing (runtime/pace.py)
    pace_ref: str = "scene"       # pacing reference: "scene" | "task" (ops/pace_reference.json)
    corner_sag_deg: object = None  # corner: held-object tilt for the corner clearance (deg; None = the carry sag less corner_sag_relief)
    corner_sag_relief: float = 2.0  # corner: degrees taken off the carry sag for the corner clearance
    route_bows: tuple = (0.04, 0.08)  # lateral bows compared with the straight line (m)
    route_gain: int = 3           # a route bow must save more than this many steps
    tall_carry_scale: float = 1.0  # speed scale of the whole step for a tall target (1.0 = off)
    tall_carry_h: float = 0.12    # ... a target at least this tall (m)
    route_gain_scaled: bool = False  # each larger bow must save route_gain more than the next smaller one
    route_prefer: object = None   # the task's route family "straight" / "bow" (None: route_gain alone; runtime/strategy.py)
    # carry a stack of nested objects (stack.py)
    stack_deg_step: float = 15.0  # rim angle grid (deg)
    stack_leans: tuple = (0.0, 10.0, 20.0, 30.0)  # hand lean, top toward the stack's centre (deg)
    stack_pad_half: float = 0.008  # pads' half height (m)
    stack_pad_overlap: float = 0.008  # the outer pad reaches at least this far below the lower rim (m)
    stack_gap_margin: float = 0.010  # the pinch + this must fit the open gripper (m)
    stack_palm_clear: float = 0.003  # palm to the stack at the grasp (m)
    stack_margin: float = 0.010   # whole gripper to every other body along the approach (m)
    stack_w_reach: float = 0.5    # cost per mm of reach beyond the stack's centre
    stack_w_lean: float = 0.5     # cost per deg of lean
    stack_w_path: float = 0.1     # cost per mm from the hand's start
    stack_keep: bool = False      # first candidate: the hand's current orientation, straight move
    stack_direct: bool = False    # one straight move from the start to the stack grasp when it keeps the margins
    stack_direct_v: float = 1.0   # ... its speed scale
    stack_direct_a: float = 1.0   # ... its acceleration scale
    stack_tail_margin: float = 0.005  # tail-in join: open-hand clearance to every body but the stack (m)
    stack_tail_tol: float = 0.0005  # ... tolerance on it (m)
    stack_tail_overlaps: tuple = (1.0, 0.75, 0.5, 0.25)  # ... overlap fractions tried
    # lay a tall object into a drawer (lay.py)
    lay_a_max: float = 0.0005     # acceleration limit of a step that lays its object down (m/step^2; 0 = off)
    lay_tall: bool = True         # In(obj, drawer): plan the lay when the standing object's origin is above the region top
    lay_fit: float = 0.003        # ... less this (m)
    lay_degs: tuple = (55.0, 65.0, 45.0)  # pitch candidates at the release (deg)
    lay_wall: float = 0.010       # the object's far end this far inside the region at the release (m)
    lay_wall_near: float = 0.005  # the fallen object's other end at least this far inside the region (m)
    lay_end_clear: float = 0.006  # clearance of the release pose (m)
    lay_drop: float = 0.030       # release with the object's lowest point this far over the floor (m)
    lay_margin: float = 0.008     # posed clearance of the carry (m)
    lay_lift_min: float = 0.02    # cruise this much above the higher of the grasp and the release (m)
    lay_lift_step: float = 0.015  # ... raised in these steps until clear (m)
    lay_lift_n: int = 12          # ... at most this many times
    lay_w: float = 0.06           # pitch speed limit during the move (rad/step)
    lay_blend: float = 0.8        # overlap of lift / move / descent (fraction of the shorter)
    # In(obj, drawer): goal search, drop, slide and wedge modes
    contain_grid: tuple = (13, 13)  # candidate set-down spots inside the region box (x, y)
    contain_margin_levels: tuple = (1.0, 0.6, 0.3)  # margin scales tried for a touch set-down before a drop
    contain_low_drop: bool = True  # no touch spot: drop at the spot needing the lowest height (False: the region centre)
    contain_mode: str = "auto"    # 'auto' ('slide' for a barely open drawer, else 'drop') | 'drop' | 'slide'
    contain_near_open: float = 0.0035  # 'auto': 'slide' when the drawer is open less than this past its open threshold (m)
    near_slide_margin: float = 0.001  # ... slide clearance of that case (m)
    near_slide_rise_max: float = 0.10  # ... and how far its final pose may be raised (m)
    slide_gap: float = 0.008      # slide: held object's bottom this far above the drawer floor at the release (m)
    slide_grid: tuple = (21, 25)  # slide: final poses searched over the region box (x, y)
    slide_rise_max: float = 0.04  # slide: the final pose may be raised this much over slide_gap (m)
    slide_land_margin: float = 0.002  # slide: the held object's footprint this far inside the region box at the final pose (m)
    slide_margin: float = 0.003   # slide: 3-D clearance along the slide (m)
    slide_margin_final: float = 0.002  # slide: 3-D clearance at the final pose and for the retreat (m)
    slide_s_max: float = 0.10     # slide: largest outward offset of the entry from the final pose (m)
    slide_h_max: float = 0.10     # slide: largest height of the entry over the final pose (m)
    slide_up_max: float = 0.25    # slide: the entry is at most this far below the column-admitted height (m)
    slide_v: float = 0.005        # slide: peak speed (m/step)
    slide_join: tuple = ()        # slide: overlap fractions tried to join the carry's end and the slide; () = off
    place_shift: tuple = (0.0, 0.0)  # test only: the final approach shifted by (dx, dy) (m)
    place_shift_lead: int = 15    # ... blended in over this many steps
    slide_axis_tol: float = 5.0   # slide: the finger axis within this of the drawer's width direction (deg)
    slide_sag_deg: float | None = 5.5  # slide: tilt allowance of the rim-held object (deg; None = rim_sag_deg)
    contain_wedge: str = ""       # destination regions where the object is set down by the wedge plan (comma-separated; "all"; "" = off)
    wedge_fallback: str = "drop"  # wedge: mode used when no wedge plan fits (set by policy._contain_mode)
    wedge_m_foot: float = 0.010   # wedge: the held object's foot at least this far inside the front panel's inner face (m)
    wedge_m_rim: float = 0.0      # wedge: the rim this far inside the pushed panel at the set-down (m)
    wedge_lim: float = 0.002      # wedge: the push is at most the drawer's remaining travel minus this (m)
    wedge_h: float = 0.012        # wedge: at the entry the held object's bottom is at least this far over the panel top (m)
    wedge_v: float = 0.002        # wedge: speed of the descent (m/step)
    wedge_round: float = 0.12     # wedge: the corner from the carry into the descent is rounded over this much of each (m)
    wedge_join_v: float = 0.008   # wedge: the joined time law starts where the carry has slowed to this (m/step)
    wedge_alat: float = 0.0015    # wedge: lateral acceleration limit in that corner (m/step^2)
    wedge_a: float = 0.0008       # wedge: acceleration of the joined time law (m/step^2)
    wedge_smooth: int = 2         # wedge: half window of the progress smoothing (steps)
    wedge_blur: float = 1.5       # wedge: Gaussian blur of the joined positions (sigma in steps; 0 = off)
    wedge_rise_max: float = 0.02  # wedge: the set-down may be raised this much over slide_gap (m)
    wedge_step: float = 0.003     # wedge: candidate spacing along the drawer's axis (m)
    wedge_push_max: float = 1.0   # wedge: largest share of the push made by going down on the panel's top edge
    wedge_pushes: tuple = ()      # wedge: explicit outward pushes tried (m)
    wedge_slack_ok: float = 0.002  # wedge: ... when the straight descent leaves less than this slack (m)
    wedge_corner: float = 0.008   # wedge: corner radius of the descent path (m)
    wedge_stall_n: int = 2        # wedge: released early once the hand has stalled for this many steps
    wedge_stall_v: float = 0.0007  # ... stalled = moving less than this (m/step; 0 = off)
    wedge_stall_h: float = 0.03   # ... within this of the set-down (m)
    wedge_hand_over: bool = False  # wedge: hand the lift-out over to the next step's approach
    wedge_lift: float = 0.07      # wedge: lift-out after the release in a sequence (m)
    contain_drop_ok: float = 0.06  # a smaller margin level is taken only when its lowest drop is within this (m)
    contain_inset: float = 0.0    # the goal at least this far inside the region's two side walls (m; 0 = off)
    contain_reach: float = 0.0    # > 0: a spot is also admitted when the object's origin gets this far below the region top (m)
    region_inset: float = 0.15    # occupied region destination: candidate points this fraction inside the region's half sizes
    region_margin: float = 0.010  # ... the held object's footprint keeps this from the objects already there (m)
    contain_drop3d: bool = False  # In(obj, fixture region), rim grasp, low drop: the fixture checked in 3-D (contain3d.py)
    contain_drop3d_margin: float = 0.010  # ... clearance kept from the fixture (m)
    contain_drop3d_gain: float = 0.010  # ... taken only when its drop is this much lower than the column model's (m)
    contain_drop3d_sag: float | None = None  # ... tilt allowance of the held object (deg; None = the carry's)
    # rim-held flat object (hangs from the pinch; place.hang_corners)
    rim_hang_flat: float = 0.25   # applies to a rim-held object with height / smallest width below this (0 = off)
    rim_hang_slip: float = 0.015  # the rim's slide through the pads to its lip (m)
    press_hang: float | None = None  # 'touch' press for a hanging object (m; None = press)
    rim_hang_near: float = 0.020  # a taller neighbour this close to the hanging object's box at the grasp: slide away first (m)
    rim_hang_away: float = 0.025  # ... by this much (m)
    rim_hang_away_T: int = 8      # ... over this many steps
    rim_hang_clear: float = 0.035  # empty table region: the hanging footprint keeps this from every other body (m)
    rim_hang_clear_min: float = 0.018  # measured clearance after the lift below this: run not accepted (m)
    rim_hang_inset: float = 0.008  # candidate spots this far inside the region's edges (m)
    # landing nearest the object's start on a fixture site
    near_sites: tuple = ("wooden_cabinet_1_top_side",)  # sites where the object lands nearest its start instead of at the site centre
    near_grasps: tuple = ("rim",)  # ... only for these grasp kinds
    near_inset: float = 0.030     # ... the origin this far inside the site box (m)
    near_edge: float = 0.015      # ... the held footprint this far inside the destination body's top (m)
    # moka pot grasp (moka.py)
    moka_grasp: str = "top"       # "top" (the lid's knob) | "handle" | "handle2" | "off"
    moka_bodies: tuple = ("moka_pot",)  # bodies whose name contains one of these get the moka grasp
    moka_handle_frac: float = 0.4  # handle: pads at this fraction of the admissible radial range
    moka_handle_frac_var: float = 0.15  # handle: varied plans, +- this fraction
    moka_handle_inset: float = 0.008  # handle: pad centres at most this far inside the handle's outer edge (m)
    moka_wall_margin: float = 0.004  # handle: fingers this far from the body's wall (m)
    moka_handle_depth: float = 0.010  # handle: pad centres this far below the handle's top (m)
    moka_palm_clear: float = 0.0  # palm over the grasped part's top at the grasp (m)
    moka_tip_clear: float = 0.002  # top: fingertips this far over the lid (m)
    moka_knob_depth: float = 0.0  # top: pad centres at least this far below the knob's top (m)
    moka_top_axis: str = "min_turn"  # top: finger axis "across" the handle, or "min_turn" (along it when the wrist turns less)
    moka_close_slack: float = 0.0  # top, along: finger reach planned as closed to the knob plus this (m)
    moka_self_margin_xy: float = 0.005  # top, along: horizontal margin of the fingers to the pot's other parts (m)
    moka_h2_frac: float = 0.0     # handle2 (moka.plan_handle2): pads at this fraction of the admissible radial range
    moka_h2_frac_step: float = 0.1  # handle2: step of that fraction
    moka_h2_self_margin: float = 0.006  # handle2: fingers this far from the pot's wall (m)
    moka_h2_depth: float = 0.010  # handle2: pad centres this far under the handle's local top (m)
    moka_h2_leans: tuple = (0.0,)  # handle2: outward leans of the hand's top tried in order (deg)
    moka_h2_slice_dz: float = 0.008  # handle2: height of the hand model's slices (m)
    moka_h2_path_margin: float = 0.003  # handle2: posed path clearance of a leaned candidate (m)
    moka_h2_no_edge: bool = True  # handle2: reject radii where the pads meet a wider geom with their edge only
    moka_h2_place_dz: float = 0.0  # handle2: > 0, the set-down models the leaned hand as z slices of this height (m; 0 = off)
    moka_h2_relevel: bool = False  # handle2 carry: turn the hand by the hanging pot's measured tilt
    moka_h2_relevel_at: int = 10  # ... measured this many steps into the carry
    moka_h2_relevel_ramp: int = 15  # ... applied over this many steps
    moka_h2_relevel_max: float = 20.0  # ... at most this (deg)
    moka_h2_app_no_worse: bool = False  # handle2 approach: PlanParams.fallback_no_worse
    moka_perturb: tuple = (0.0, 0.0, 0.0, 0.0)  # test only: grasp shifted (radial m, tangential m, z m, yaw deg; handle frame)
    fixture_dest_split: float = 0.015  # a fixture whose box top is this far above the landing surface is checked geom by geom (m; 0 = off)
    # packing several objects onto one region
    pack_offset: float = 0.75     # the first object goes this fraction of the half size off-centre toward its start
    pack_diagonal: float = 0.65   # ... or this fraction of the half sizes along the region's diagonal (0 = pack_offset)
    pack_order: bool = True       # the spots are chosen so that no carry passes over a placed object
    pack_clear: float = 0.020     # ... a carry passes over an object when its line comes within both footprint radii + this (m)
    # release
    release_window: float = 0.015  # 'drop': the release lead applies once within this distance of the set-down pose (m)
    release_wait: int = 30        # steps to wait for the goal after opening
    release_rise: float = 0.0     # 'drop': the hand rises up to this much once the object is predicted free (m; 0 = off)
    release_rise_v: float = 0.004  # ... cruise speed of that rise (m/step)
    release_rise_ramp: int = 4    # ... its ramp-up (steps)
    release_rise_delay: float = 0.0  # ... extra delay after the release lag (steps)
    release_rise_touch: float = 0.0  # > 0: 'touch' set-downs too, once the pad gap has grown by this (m)
    release_lift: float = 0.0     # the next sequence step joins a lift-out of this much into its approach (m; 0 = off)
    drop_release_near: float = 0.0  # 'drop': the open command also fires within this distance of the set-down plan's end (m; 0 = off)
    drop_free_h: float = 0.0      # 'drop': open once the predicted clearance to the support is at most this (m; 0 = off)
    drop_free: bool = False       # ... on with any drop_free_h
    drop_free_slow_v: float = 0.0  # ... after the open command the reference keeps descending at least this fast (m/step; 0 = off)
    drop_free_through: float = 0.004  # ... down to this far below the plan's end (m)
    drop_free_touch: bool = False  # ... also for a 'touch' set-down
    drop_free_hmax: float = 0.013  # ... only while the measured clearance is at most this (m)
    drop_free_scan: float = 0.04  # ... measured only within this height above the set-down end (m)
    place_through: float = 0.0    # 'drop': keep descending to this far below the planned end until the object touches (m; 0 = off)
    place_through_v: float = 0.005  # ... at least this fast (m/step)
    land_correct: bool = True     # at the set-down start, shift the rest of the path so the object's origin lands on the goal
    land_correct_max: float = 0.02  # ... by at most this much (m)
    # stability-aware set-down on an object destination (skills/support.py)
    support_goal: bool = False    # the held object's bottom footprint centre (not its origin) on the destination's flat-area centre
    support_spread: float = 0.0   # varied plans: seeded footprint offset up to this radius (m)
    support_margin: float = 0.008  # footprint-to-rim margin the chosen spot must keep (m)
    support_on_margin: float = 0.010  # the origin stays within LIBERO's 3 cm On tolerance minus this (m)
    support_rim_tol: float = 0.001  # the flat area ends where the surface rises this much above its centre (m)
    support_outline: bool = False  # also keep the whole held object inside the destination's outline
    support_overhang: float = 0.0  # ... allowed overhang of the outline (m)
    support_min_off: float = 0.0  # ... only for held objects whose footprint centre is at least this far off their origin (m)
    touch_open: bool = True       # 'touch': open the gripper once the held object touches the destination
    # tall set-down
    tall_setdown_h: float = 0.0   # held objects at least this tall are set down by 'touch' (m; 0 = off)
    tall_open_lead: float | None = None  # open this many steps (plus the release lag) before the predicted contact (None = off)
    tall_press: float | None = None  # 'touch' press for such objects (m; None = press)
    tall_open_h: float = 0.03     # ... the open fires only within this height of the planned contact (m)
    tall_open_dz: float = 0.0     # test only: the contact height the open trigger believes, raised by this (m)
    tall_contact_v: float | None = None  # the final descent re-timed to pass the contact height at this speed (m/step; None = off)
    tall_contact_a: float = 0.0013  # ... its acceleration (m/step^2)
    tall_contact_xy: float = 0.004  # ... the contact is reached with at most this xy travel of the plan left (m)
    tall_vertical_h: float = 0.0  # profile place path: straight vertical set-down at least this long (m; 0 = the planner's choice)
    # rim grasp on an elevated flat support, tried only when no grasp is admissible at any margin level
    rim_on_support: bool = True   # the body the target stands on becomes the floor of the rim grasp
    rim_support_pad: float = 0.015  # ... its top must cover the target's footprint + this (m)
    rim_support_part: bool = True  # ... a fixture's collision geom part may serve when no whole body qualifies
    support_floor_clear: float = 0.003  # ... fingertips this far above the support's top (m)
    support_pitch_min: float = 6.0  # ... a pitch below this (deg) is retried with the grasp raised
    support_pitch_raise: tuple = (0.002, 0.004, 0.006, 0.008)  # ... by these (m)
    support_accel: float = 0.5    # ... the episode's a_max scaled by this
    support_accel_approach: float | None = None  # ... the approach's a_max scaled by this instead (None = support_accel)
    # grasp under an overhang (under.py), tried only when no grasp is admissible at any margin level
    under_grasp: bool = True
    under_margin: float = 0.003   # posed (3-D) clearance of the gripper at the grasp and along the slide (m)
    under_slides: tuple = (0.02, 0.03, 0.045)  # pre-pose this far beside the grasp along the rim's tangent (m) ...
    under_rise: float = 0.05      # ... and this much higher (m)
    under_down_step: float = 0.005  # a slide that passes a finger over the rim is shortened in these steps (m; None = off)
    under_v: float = 0.006        # speed of the slide in / out (m/step)
    under_exit_margin: float = 0.003  # slide out: held object clearance to every other body along the exit (m)
    under_exit_rise: float = 0.04  # ... the hand must be able to rise this much at its end (m)
    lead_in_margin: float = 0.005  # lead-in (skills/lead_in.py): hand clearance from which the joined path may leave the lift (m)
    lead_in_tol: float = 0.0005   # ... tolerance on it (m)
    lead_in_settle: float = 0.005  # ... planned once every scene joint moves slower than this (m/s or rad/s) ...
    lead_in_wait: int = 8         # ... or after this many lift steps
    lead_in_overlaps: tuple = (1.0, 0.75, 0.5, 0.25)  # ... overlap fractions tried
    under_outs: tuple = (0.0, 0.005, 0.010, 0.015, 0.020)  # site this far outward of the wall, the smallest that clears (m)
    under_out_w: float = 0.5      # cost per mm outward
    under_dzs: tuple = (0.0, 0.007, 0.014)  # this much above the lowest grasp height (m)
    under_dz_w: float = 0.5       # cost per mm higher
    under_reach: str = "profile"  # pre-pose reachable from above: "profile" (height profile) | "posed" (the gripper along the vertical)
    under_reach_h: float = 0.15   # ... checked this far up (m)
    under_dirs: int = 5           # number of slide directions
    under_wall_half: float = 0.004  # the rim's half thickness (m)
    under_rim_margin: float = 0.002  # the fingers' clearance to the rim on the way down and along the slide (m)
    under_arm_margin: float = 0.003  # the wrist links keep this to the scene at the grasp (m; None = off)
    rim_arm_margin: float | None = 0.003  # rim pitch: the wrist links keep this to the scene at the pitched grasp (m; None = off)
    rim_arm_nominal_depth: bool = False  # a pitched rim grasp failing rim_arm_margin on the approach is re-planned at the nominal depth
    rim_arm_tries: int = 3        # ... then at up to this many other rim angles
    under_arm_contacts: bool = True  # wrist clearance measured by mj_collision instead of mj_geomDistance
    under_arm_tries: int = 40     # candidates checked in cost order
    under_blend: tuple = (1.0, 1.0)  # approach -> down, down -> slide overlaps (fraction of the shorter piece); () = rest-to-rest
    under_blend_tol: float = 0.0005
    exit_blend: tuple = (1.0, 0.75, 0.5, 0.25)  # slide out -> carry overlaps (skills/slide_out.py); () = rest-to-rest
    under_exit_scales: tuple = (1.0, 1.33, 1.67, 2.0, 2.5)  # exit length / slide length candidates
    under_exit_column: float = 0.005  # the held object rising straight up from the exit's end keeps this to every other body (m) ...
    under_exit_column_h: float = 0.15  # ... over this rise (m)
    under_dzs_extra: tuple = (0.021, 0.028, 0.035)  # second pass of under_dzs when every height fails the wrist check (m)
    box_strip_fit: bool = False   # no box grasp admissible at any margin level: strip-fit search with a levelled mesh hand
    box_strip_skew: float = 35.0  # ... up to this far off the footprint's axes (deg)
    box_strip_half: float = 0.016  # ... half width of the fingers' strip (m)
    box_strip_turn_z: float | None = None  # ... PlanParams.turn_clear_z of the skewed close (m; None = every body)
    box_strip_asym: bool = True   # ... hand bands with their own extent on either side of the site
    under_box: bool = True        # box grasp under an overhang (under_box.py)
    under_box_clear: float = 0.008  # ... fingertips this far above the object's top on the slide over it (m)
    under_box_slides: tuple = (0.03, 0.05, 0.07, 0.09)  # ... pre-pose this far from the grasp (m)
    under_box_low: bool = False   # under_box low entry: descent beside the grasp at the grasp height, level slide in
    under_box_low_play: float = 0.003  # ... the open fingers keep this to the object's sides (m)
    under_box_low_db: float = 0.003  # ... finger-axis offsets in these steps (m)
    under_box_low_slides: tuple = (0.02, 0.04, 0.06, 0.09, 0.12, 0.15, 0.18)  # ... offsets across the finger axis (m)
    under_box_low_reach: float = 0.002  # ... the arm must reach the pre-pose this closely (m)
    under_box_level: bool = False  # under_box once more with the hand modelled in levelled, off-centre bands from its mesh
    under_box_level_first: bool = False  # ... tried right after the plain under_box
    lift_clear: bool = False      # the place's lift is checked in 3-D and goes diagonally away from what a straight lift would hit
    lift_clear_shifts: tuple = (0.005, 0.0075, 0.010, 0.0125, 0.015, 0.020, 0.025, 0.030)  # ... shifts tried, smallest first (m)
    lift_clear_slope: float = 1.0  # ... the shift is complete when the hand has risen this many times the shift
    lift_clear_margin: float = 0.001  # ... pairs apart by this at the grasp keep it (m)
    lift_clear_above: float = 0.010  # ... the shift is blended out once the held object's bottom is this far above what it cleared (m)
    lift_clear_turns: tuple = (0.0, 30.0, -30.0, 60.0, -60.0)  # ... directions around the away direction (deg)
    # target resting on / in a movable object (skills/lift_off.py)
    lift_off: bool = True         # the carry waits for the grip and the hand rises straight up until the object clears its support
    lift_off_nested_min: float = 0.002  # applies when the target's bottom is at least this far below the support's top (m)
    lift_off_margin: float = 0.006  # held object's lowest point this far above the support's top before any sideways move (m)
    lift_off_blend: float = 0.015  # the path's own horizontal motion / rotation is blended in over this much more rise (m)
    lift_off_xy_tol: float = 0.001  # a planned path within this of the straight lift is kept unchanged (m)
    lift_off_rot_tol: float = 1.0  # ... and within this rotation (deg)
    lift_off_hold: int = 2        # both pads on the object for more than this many steps before the lift
    lift_off_column: float = 0.03  # under grasp: hand column checked this far above the clear height for the slide-out skip (m)
    lift_off_column_margin: float = 0.005  # ... the hand keeps this from every body but the target / support (m)
    lift_off_wait: int = 60       # a target still moving at the start: the hand waits at most this many steps
    lift_off_settle_v: float = 0.004  # ... until it has moved slower than this (m/s)
    lift_off_settle_w: float = 0.03  # ... and turned slower than this (rad/s)
    under_box_cs_da: float = 0.010  # grid search under_box.plan_box_cspace: step across the finger axis (m)
    under_box_cs_ds: float = 0.003  # ... along it (m)
    under_box_cs_dz: float = 0.004  # ... up (m)
    under_box_cs_a_max: float = 0.16  # ... extent across (m)
    under_box_cs_s_max: float = 0.06  # ... along (m)
    under_box_cs_z_max: float = 0.20  # ... up (m)
    under_box_cs_target: float = 0.002  # ... the open fingers keep this from the object (m)
    under_box_cs_floor: float = 0.003  # ... the fingertips this far above the support (m)
    under_box_cs_max_cells: int = 30000
    under_exit_lift: float = 0.004  # the slide out rises this much (m)
    tilt_exit_lens: tuple = ()    # slide out after a tilted grasp: exit lengths along the grasp's rim direction (m); () = off
    tilt_exit_lifts: tuple = ()   # ... each also rising this much along the exit (m; () = under_exit_lift)
    # tilted rim grasp from outside an overhang (under_tilt.py)
    under_tilt: bool = False      # tried first when a rim object has something overhanging its footprint
    tilt_overhang_h: float = 0.25  # overhang: a body box whose bottom is less than this above the object's top (m)
    tilt_overhang_xy: float = 0.05  # ... over the object's footprint grown by this (m)
    tilt_keep_turn_deg: float | None = 30.0  # skipped when the ordinary rim grasp turns the wrist at most this (deg; None = always tilt)
    tilt_margin: float = 0.003    # 3-D clearance of hand and fingers to every other body and the support along the approach (m)
    tilt_fixture_margin: float | None = None  # a second pass with this margin to the fixtures only (m; None = off)
    tilt_arm_margin: float = 0.003  # wrist-link clearance at the pre-pose, half-way down and at the grasp (m)
    tilt_yaws: tuple = (0.0, -15.0, 15.0, -30.0, 30.0)  # finger axis offset from the radial direction (deg)
    tilt_max_yaw: float = 45.0    # only grasps that turn the wrist at most this much (deg)
    tilt_tilts: tuple = (0.0, 5.0, 10.0, 15.0, 20.0)  # tilt about the rim tangent (deg, + = the hand's top away from the centre)
    tilt_dzs: tuple = (0.0, 0.005, 0.010, 0.015)  # grasp raised by this much (m)
    tilt_elevs: tuple = (90.0, 60.0, 45.0)  # down move into the grasp: elevation angle (deg; 90 = vertical) ...
    tilt_rises: tuple = (0.06,)   # ... height of its start above the grasp (m)
    tilt_dirs: tuple = (0.0,)     # ... coming from the rim direction turned by this (deg)
    tilt_slides: tuple = (0.0, 0.01, 0.02, 0.03)  # ... after a level slide in of this length along the rim direction (m)
    tilt_slide_blend: float = 0.5  # ... joined with this overlap (fraction of the shorter piece)
    tilt_w_slide: float = 0.2     # cost per mm of level slide
    tilt_L_blend: tuple = (0.75, 0.5, 0.25)  # approach when the straight line fails: over, then down, joined with these overlaps
    tilt_L_up: tuple = (0.0, 0.025)  # ... the over move this much above the start's height (m)
    tilt_out: tuple = (0.04, 0.07)  # last resort: over to a point this far beyond the pre-pose along the rim direction, down, then in (m)
    tilt_w_tilt: float = 1.0      # cost per deg of tilt
    tilt_rolls: tuple = (0.0,)    # roll about the finger axis (deg); (0.0,) = off
    tilt_w_roll: float = 1.0      # cost per deg of roll
    tilt_box_max: float = 5.0     # box grasps: tilt at most this (deg)
    tilt_box_offs: tuple = (0.0, 0.005, 0.010, 0.015)  # box grasps: site moved this far from the approach side along the finger axis (m)
    tilt_box_off_clear: float = 0.003  # ... the near finger keeps this from the box face (m)
    tilt_w_off: float = 0.3       # cost per mm of offset
    tilt_w_dz: float = 0.5        # cost per mm of raise
    tilt_w_rise: float = 0.1      # cost per mm of rise
    tilt_w_dir: float = 0.2       # cost per deg of direction off the rim direction
    tilt_w_elev: float = 0.1      # cost per deg below vertical
    tilt_budget: int = 1500       # down moves checked at most
    tilt_tries: int = 40          # candidates passing the down move that are checked further
    # stacked options (stacked.py; all off by default)
    stacked_support3d: bool = False  # no grasp at the full margins on a movable support: search without the support, then check it in 3-D
    stacked_tries: int = 40       # ... rim angles tried at most per margin level
    stacked_low_h: float = 0.030  # ... a target lower than this takes its own bottom as the grasp's floor (m)
    stacked_low_local: float = 0.035  # ... taken from its geoms within this of the grasp point (m)
    stacked_support_margin: float = 0.006  # ... 3-D clearance of fingers and hand to the support (m)
    stacked_pitch_clear: float = 0.0025  # ... 3-D clearance of the rim flare pitch of such a grasp (m)
    stacked_preshape: bool = False  # grasp with the hand opened only part way
    stacked_levels: tuple = (1.0, 0.6)  # margin levels tried by the stacked retries, in order
    stacked_rim_raise_max: float = 0.020  # support3d: a rim pinch up to this much higher than its nominal height (m)
    stacked_inner_margin: float = 0.003  # pre-shape grasp: 3-D clearance of fingers and hand to every other geom (m)
    stacked_plate: bool = False   # a plate is pinched across a rim slab with the hand pitched (stacked.plate_pinch)
    stacked_plate_pitches: tuple = (70.0, 60.0, 50.0, 45.0)  # ... hand pitch about the rim tangent (deg)
    stacked_plate_inset: float = 0.010  # ... pinch this far in from the slab's outer end (m)
    stacked_plate_insert: float = 0.05  # ... straight insertion along the approach axis from this far back (m)
    stacked_plate_v: float = 0.004  # ... insertion speed (m/step)
    stacked_plate_floor: float = 0.002  # ... every hand / finger point this far above the support plane (m)
    stacked_plate_tries: int = 60  # ... candidates checked at most
    stacked_target_clear: float = 0.0  # inner grasp: open fingers / hand this far from the box itself (m; 0 = off)
    stacked_inner_no_fallback: bool = False  # no inner grasp: PlanningInfeasible instead of the column search
    stacked_inner_offsets: tuple = (0.0,)  # inner grasp: pinch points along the box's long axis toward its high end (m)
    stacked_face_pitch: bool = False  # inner grasp: hand turned so the closing axis follows a leaning box's faces
    stacked_unload: float = 0.0   # slow lift: hand moved this far along the support's horizontal push on the held box (m)
    stacked_unload_min_n: float = 0.5  # ... only when that push is at least this (N)
    stacked_pad_up: float = 0.0   # inner grasp: pads' centre this far above the box's mid-height (m)
    stacked_inner_short: bool = False  # inner grasp: finger axis across the box's short horizontal side only
    stacked_inner_first: bool = False  # a box lying in a movable support: the inner grasp before the column search
    stacked_pad_band: bool = True  # inner grasp: grasp height from the box's local top / bottom at the grasp line
    stacked_slow_lift: float = 0.0  # after a stacked grasp: the first rise at most this fast (m/step; 0 = off) ...
    stacked_slow_clear: float = 0.010  # ... until the held object's bottom is this far over the support's top (m)
    stacked_close_tol: float = 0.001  # a stacked grasp closes only once the hand is this close (xy) to the grasp point (m)
    stacked_close_wait: int = 12  # ... waiting at most this many steps after the planned arrival
    # still-run removal options (skills/stillfix.py; all off by default)
    sf_stall_v: float = 0.0       # approach_pick: close once the hand moved less than this on 2 steps after the arrival (m/step; 0 = off)
    sf_stall_xy: float = 0.015    # ... and is within this of the grasp point (m, xy)
    sf_gate_boost: float = 0.0    # stacked close gate: reference pushed past the grasp point by this x the xy error (0 = off)
    sf_gate_cap: float = 0.006    # ... at most this far (m)
    sf_settle_win: int = 0        # lift_off start wait: rest judged on the pose change over this many steps (0 = off)
    sf_settle_d: float = 0.0005   # ... moved less than this (m)
    sf_settle_deg: float = 0.5    # ... turned less than this (deg)
    # box-on-a-plate grasp options (creamcheese.py; off by default)
    cc_plate_box: bool = False    # a box on a low movable support, no grasp at the full margins: 3-D checked grasp at its centre of mass
    cc_clear: float = 0.003       # ... 3-D clearance of fingers / hand to every other geom (m)
    cc_raise_max: float = 0.006   # ... grasp up to this much higher than the ordinary low-box height (m)
    cc_support_h: float = 0.030   # ... support at most this tall (m)
    cc_max_lean_deg: float = 3.0  # ... the box's side faces within this of vertical (deg)
    cc_contact_after: float = -2.0  # ... pad contact this many steps after the arrival (negative: before)
    cc_first: bool = False        # ... tried even when the ordinary grasp is feasible
    # 10-step still-run options (skills/stills10.py; all off by default)
    s10_lag_cap: float = 0.0      # approach_pick close trigger: the hand's z lag counts at most this many steps (0 = off)
    s10_loose_ca: float = 99.0    # loose-support grasp: pad contact at most this many steps after the arrival (99 = off)
    s10_gate_pred: bool = False   # stacked close gate: pass once the xy error predicted at pad contact is within the tolerance
    s10_gate_decay: float = 0.9   # ... largest per-step decay ratio accepted
    s10_gate_tol: float = 0.0     # ... tolerance of the predicted error (m; 0 = stacked_close_tol)
    s10_gate_rate: float = 0.0    # ... fixed decay ratio after the planned arrival (0 = the measured ratio)
    s10_gate_stall: float = 0.0   # ... or pass once the hand moved less than this on 2 steps after the arrival (m/step; 0 = off)
    # other still-run options (all off by default)
    wn_reach_xy: float = 0.0      # close gate: a box grasp on its vertical descent counts as aligned up to this far off (m, xy; 0 = off)
    q_handle_gate: float = 0.0    # close gate: a vertical handle grasp counts as aligned up to this far off along the handle (m; 0 = off)
    q_handle_margin: float = 0.008  # ... and up to half the free opening less this across it (m)
    ps_rim_lead: float = 0.0      # close trigger: a rim grasp of a low object fires this many steps earlier (0 = off)
    ps_rim_lift: float = 0.0      # ... sharp_lift gain for those grasps (0 = the common sharp_lift)
    ps_rim_arrive: float = 0.0    # ... sharp_arrive gain for those grasps (0 = the common sharp_arrive)
    bp_palm_clear: float = 0.0    # target on a low movable support: the palm at least this far above the rim (m; 0 = off)
    bp_support_h: float = 0.03    # ... support height limit (m)
    stacked_preshape_min_gap: float = 0.045  # pre-shape: narrowest opening tried (m)
    stacked_preshape_slack: float = 0.005  # pre-shape: the opening must exceed the object's width by this (m)
    # rim grasp of an object lying in an open drawer (drawer.py)
    drawer_grasp: bool = True     # tried first when the target rests on a drawer
    drawer_no_fallback: bool = False  # no drawer grasp: PlanningInfeasible instead of the column-model grasps
    # caddy options (skills/caddy.py; default off)
    caddy_grasp: bool = False     # enclosed object, ordinary grasp infeasible: the box grasp on its exposed top
    caddy_no_fallback: bool = False  # enclosed and no exposed-top grasp: PlanningInfeasible instead of the fallback
    caddy_wall_dist: float = 0.03  # fixture walls this close to the footprint on both sides of an axis = enclosed (m)
    caddy_pad_overlap: float = 0.010  # the pads cover at least this much of the object below its top (m)
    caddy_fixture_margin_z: float = 0.004  # vertical margin of the hand / fingers over fixture tops (m)
    caddy_fixture_margin_xy: float = 0.004  # horizontal margin to fixture geoms (m)
    caddy_apertures: tuple = (0.045, 0.040, 0.036)  # reduced pad openings tried when the full opening does not fit (m)
    caddy_width_margin: float = 0.006  # ... the object fits a reduced opening with this much spare (m)
    caddy_ap_band: float = 0.0015  # ... the approach holds the pad gap within this of the aperture (m)
    caddy_skews: tuple = (0.0, 3.0, -3.0, 6.0, -6.0)  # finger axis off the thin axis (deg)
    caddy_offsets: tuple = (0.0, 0.005, -0.005, 0.010, -0.010, 0.015, -0.015)  # grasp point along the long axis (m)
    caddy_w_overlap: float = 1.0  # cost per mm of pad overlap ...
    caddy_overlap_sat: float = 0.025  # ... up to this (m)
    caddy_w_offset: float = 0.5   # cost per mm of offset
    caddy_w_skew: float = 1.0     # cost per deg of skew
    caddy_w_aperture: float = 1.0  # cost per mm of aperture reduction
    caddy_internal_grasp: bool = False  # a hollow enclosed object that no exposed-top grasp fits: internal grasp
    caddy_int_wall: float = 0.004  # ... the wall's half thickness (m)
    caddy_int_clear: float = 0.008  # ... closed fingers keep this from the inner wall on the way in (m)
    caddy_int_depth: float = 0.014  # ... fingertips at least this far below the rim (m)
    caddy_int_bottom: float = 0.008  # ... the inner bottom this far above the body's lowest point (m)
    caddy_int_floor: float = 0.010  # ... fingertips at least this far above the inner bottom (m)
    caddy_int_axis: str = "dest"  # ... finger axis toward the destination ("dest") or along the handle ("handle")
    caddy_int_accel: float = 0.3  # ... carry acceleration scale after an internal grasp
    # frying pan: a handle that rises above the rim is pinched across (skills.grasp_targets.PlaceGrasp._pan)
    pan_grasp: bool = True
    pan_insets: tuple = (0.020, 0.040, 0.060, 0.080, 0.100)  # pad centre this far inside the handle's outer end, the first that fits (m)
    pan_skews: tuple = ()         # finger axis this far off the handle's normal (deg); () = off
    pan_skew_extra: float = 0.020  # ... extra margin of those grips (m)
    pan_root: bool = False        # the handle gripped at its root (pan_root.py), before the raised-handle grasp
    pan_root_margins: tuple = ((0.010, 0.012), (0.008, 0.010), (0.006, 0.008), (0.005, 0.006))  # (margin_xy, margin_z) tried in order (m)
    pan_root_leans: tuple = (0.0, 5.0, 10.0, 15.0, 20.0)  # hand's top leaned toward the pan's centre about the finger axis (deg)
    pan_root_path_margin: float = 0.003  # a leaned approach keeps this from every other body (m)
    pan_root_wall_margin: float = 0.004  # fingers this far outside the wall (m)
    pan_root_step: float = 0.004  # grip radius candidates outward in these steps (m) ...
    pan_root_span: float = 0.024  # ... up to this much further out (m)
    pan_root_depth: float = 0.018  # pad centres this far below the handle's local top (m)
    pan_root_floor_clear: float = 0.005  # fingertips this far over the support at the grasp (m)
    pan_root_keep: float = 0.05   # handle slices further than this beyond the grip are obstacles, not the target (m)
    pan_root_band_u: float = 0.02  # hand model: mesh cells this long along the finger axis (m)
    pan_rim: bool = True          # no handle grip at full margins: the pan's wall (rim grasp) before the box grasp
    pan_a_max: float = 0.0007     # acceleration limit of a pan's episode once its handle grasp is chosen (m/step^2)
    pan_depth: float = 0.009      # pad centres this far below the handle's top (m)
    pan_palm_clear: float = 0.0   # hand bottom this far above the object's top (m)
    pan_wall_margin: float = 0.004  # fingers keep this from the pan's wall (m)
    # drawer grasp search (drawer.py)
    drawer_margin: float = 0.003  # 3-D clearance of hand and fingers to every other body along the approach (m)
    drawer_arm_margin: float = 0.003  # wrist-link clearance at the pre-pose and at the grasp (m)
    drawer_yaws: tuple = (0.0, -10.0, 10.0, -20.0, 20.0)  # finger axis offset from the radial direction (deg)
    drawer_tilts: tuple = (0.0, -4.0, 4.0, -8.0, 8.0, -12.0, 12.0)  # tilt about the rim tangent at the grasp (deg, + = top away from the centre)
    drawer_tilts_pre: tuple = (0.0, -4.0, 4.0, -8.0, 8.0, -12.0, 12.0)  # ... at the pre-pose above the grasp (deg)
    drawer_rises: tuple = (0.04, 0.06, 0.09, 0.12)  # pre-pose this far above the grasp, the lowest that passes (m)
    drawer_approach: str = "line"  # to the pre-pose: "line" (straight, joined into the down move) | "plan" (common.approach)
    drawer_target_tol: float = 0.001  # the hand keeps the upright grasp's clearance to the target minus this (m)
    drawer_target_shift: float = 0.005  # ... also with the hand this far toward the object's centre (m)
    drawer_lag: int = 4           # the joined path is also checked with its horizontal position this many steps late
    drawer_v: float = 0.008       # speed of the down move into the grasp (m/step)
    drawer_w_tilt: float = 2.0    # cost per deg of tilt at the grasp
    drawer_w_tilt_pre: float = 0.5  # cost per deg of tilt at the pre-pose
    drawer_w_rise: float = 0.2    # cost per mm of pre-pose rise
    drawer_blend: tuple = (1.0, 0.75, 0.5, 0.25, 0.0)  # approach -> down overlap (fraction of the shorter piece), the largest that passes
    drawer_near: float = 0.45     # only geom boxes within this of the target's centre are checked (m)
    drawer_carry: bool = True     # after a drawer grasp: the drawer's fixture checked in 3-D in the place plan
    drawer_carry_margin: float = 0.01  # ... held object and hand keep this from it (m)
    drawer_carry_grid: int = 2    # ... held object: n x n x n points per geom box
    drawer_carry_every: int = 4   # ... evaluated at every n-th route point
    drawer_carry_hmax: float = 0.3  # ... searched from this far above the start (m) ...
    drawer_carry_hmin: float = 0.25  # ... down to this far below it (m)
    drawer_curve: bool = True     # ... the place path as one curve: lift, arc, cruise, arc, set-down (drawer.carry_curve)
    drawer_curve_radii: tuple = (0.15, 0.12, 0.10, 0.08, 0.06, 0.04)  # ... arc radii tried (m)
    drawer_curve_hmax: float = 0.2  # ... cruise at most this far above the grasp (m)
    drawer_curve_T: str = "free"  # ... timing: "free" (shortest within the limits) | "place" (at least the place plan's duration)
    drawer_tries: int = 40        # candidates checked in cost order
    # drawer interior options (drawer_interior.py, common.enclosure)
    drawer_interior: bool = False  # an object in an open drawer is grasped only with both fingers inside the drawer's interior
    drawer_inside_margin: float = 0.003  # fingers (and hand parts below the rim) this far inside the interior's walls / floor (m)
    drawer_yaws_wide: tuple = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -45.0, 45.0, -60.0, 60.0)  # drawer_yaws used with the flag (deg)
    drawer_rim_clear: float = 0.004  # raised grasp: hand bottom this far above the interior's rim (m)
    drawer_min_pinch: float = 0.008  # raised grasp: the pads overlap the object's top band by at least this (m)
    drawer_w_raise: float = 0.3   # cost per mm of raise
    drawer_gate: bool = True      # no drawer rim grasp: the ordinary grasp is accepted only with the fingers inside the interior
    drawer_gate_clear: float = 0.001  # ... and the open gripper keeps this from every other body along its plan (m)
    drawer_setdown: bool = False  # In(obj, drawer), no touch spot: the low drop keeps the object's footprint inside the drawer's interior
    drawer_setdown_margin: float = 0.006  # ... footprint this far inside the interior's walls (m)
    drawer_setdown_inset: float = 0.003  # ... origin this far inside LIBERO's region box (m)
    drawer_turn: bool = False     # In(obj, drawer): a second place plan with the wrist turned in the carry (drawer_turn.py)
    drawer_turn_min_deg: float = 0.0  # ... only when the turn is at least this (deg)
    drawer_turn_margin: float = 0.004  # ... release pose: turned hand + held object keep this from every other body (m)
    drawer_turn_inside: float = 0.002  # ... and their points below the interior's rim this far inside it (m)
    drawer_turn_path_margin: float = 0.004  # ... the whole carry keeps this (m)
    drawer_turn_raises: tuple = (0.0, 0.03, 0.06, 0.10, 0.15, 0.20)  # ... cruise raised by these until the carry clears (m)
    drawer_turn_v_down: float = 0.006  # ... lowering speed (m/step)
    drawer_turn_blends: tuple = ((0.6, 0.4), (0.6, 0.15), (0.4, 0.0))  # ... lift / move / lower overlaps (fraction of the shorter piece)
    drawer_turn_gain: float = 0.02  # ... taken only when its drop is at least this much lower than the plain plan's (m)
    drawer_turn_hang: bool = True  # ... a rim-held flat object modelled hanging from the pinch (place.hang_corners)
    drawer_turn_land: bool = False  # ... prefer spots where the hanging plate, fallen flat, lands inside the region
    drawer_turn_land_margin: float = 0.0  # ... its disc this far inside (m)
    drawer_turn_grid: tuple = (7, 5)  # ... object spots tried in LIBERO's region box
    drawer_turn_zsearch: float = 0.12  # ... release searched from this far above the plain cruise downward (m)
    drawer_drop_max: float = 0.0  # a place plan dropping the object more than this into the drawer is infeasible (m; 0 = off)
    drawer_turn_start_zone: float = 0.03  # ... the first part of the carry, this long, is not checked (m)
    # failure remedies (runtime/failure_judge.py REMEDIES)
    hang_hold: int = 0            # rim-hung flat object: its release waits this many steps after it is due (0 = off)
    support_geomless_skip: bool = False  # support_goal on a body without collision geoms of its own: the plain goal, no error
    hang_region_room: bool = False  # rim-hung flat object onto an occupied table region: the landing spot with the most room
    hang_touch_spot: bool = False  # ... a spot the place plan can set the hanging object down on (skills/triage_fail.py)
    hang_clear_skip_dest: bool = False  # rim_hang_clear_min leaves out the destination object
    hang_touch_room: float = 0.080  # ... preferred modelled room of that spot (m)
    region_off_occupants: bool = False  # occupied table region: the held footprint keeps region_margin from every occupant's box
    region_occ_overlap: bool = False  # a region's occupants include raised bodies whose box only overlaps the region
    hang_rim_under: bool = False  # the hang model also for a flat object taken with the 'rim_under' grasp
    # side grasp into an enclosure (shelf.py; off by default)
    shelf_side: bool = False      # the hand's approach axis rolled about the finger axis toward a side opening
    shelf_rolls: tuple = (0.0, 15.0, 30.0, 45.0, 51.0, 57.0, 63.0, 68.0, 79.0, 90.0)  # roll of the approach axis from the vertical (deg)
    shelf_frame_deg: float = 20.0  # a target tilted more than this has its rim / box found in its own frame (deg)
    shelf_relevel: float = 1.0    # ... and is turned upright by this fraction of its tilt during the exit
    shelf_tilts: tuple = (0.0,)   # rim: tilt about the rim tangent (deg; the hand's top outward)
    shelf_w_tilt: float = 0.2     # cost per deg of tilt
    shelf_rim_step: int = 5       # rim angle grid (deg)
    shelf_rim_slack: float = 0.0  # rim: finger points this little below the rim count as passing over it (m)
    shelf_depths: tuple = (0.004, 0.007, 0.010, 0.014)  # rim: pad centre this far below the rim (m)
    shelf_box_clear: float = 0.012  # box: the open gripper exceeds the box width along the finger axis by at least this (m)
    shelf_box_inset: float = 0.020  # box: pad centre this far inside the end that faces the approach (m)
    shelf_box_fracs: tuple = (0.5, 0.4, 0.6, 0.3, 0.7)  # box: pad centre height as a fraction of the object's height
    shelf_box_top_in: float = 0.012  # box: pad centre at least this far below the object's top (m)
    shelf_ins: tuple = (0.10, 0.06, 0.04, 0.025, 0.015)  # last move along the approach axis (m) ...
    shelf_straight_min: float = 0.06  # ... this long or longer is the whole entry; shorter gets a level slide in before it (m)
    shelf_entry_dirs: tuple = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0)  # level slide: direction off the approach's (deg)
    shelf_entry_lens: tuple = (0.06, 0.10, 0.14)  # level slide length (m)
    shelf_entry_blend: float = 0.5  # overlap of the level slide into the last move
    shelf_margin: float = 0.006   # hand / open fingers to every other body and the support (m) ...
    shelf_margin_min: float = 0.004  # ... a second pass with this one when the first finds nothing (m)
    shelf_target_clear: float = 0.001  # hand (not the fingers) to the target (m)
    shelf_arm_margin: float = 0.003  # wrist-link clearance at the pre-pose, half-way and the grasp (m)
    shelf_ik_tol: float = 0.004   # inverse kinematics position error allowed at the pre-pose and the grasp (m)
    shelf_v: float = 0.004        # straight approach speed (m/step)
    shelf_L_up: tuple = (0.04,)   # "L" approach: over the pre-pose this much above the higher end first (m)
    shelf_blend: tuple = (0.0, 0.3)  # overlap of the approach into the straight move (fraction of the shorter)
    shelf_carry_scale: float = 0.6  # speed / acceleration scale of the carry after a side grasp
    shelf_exit_outs: tuple = (0.06, 0.10, 0.14, 0.18)  # exit: level move out of the opening after the entry reversed (m)
    shelf_exit_lifts: tuple = (0.0, 0.006, 0.012)  # ... the whole exit this much higher than the entry (m)
    shelf_exit_dirs: tuple = (0.0, 30.0, -30.0, 60.0, -60.0)  # ... the level move out turned this much from the entry's (deg)
    shelf_exit_margin: float = 0.004  # ... hand and held object to every other body (m)
    shelf_exit_rise: float = 0.06  # ... from its end the held object can rise this much (m)
    shelf_no_fallback: bool = False  # no side grasp either: PlanningInfeasible instead of the ordinary infeasible grasp
    shelf_need_exit: bool = True  # a candidate without a checked exit is rejected
    shelf_budget_s: float = 150.0  # planning time budget of plan_side (s)
    shelf_place_depths: tuple = (0.015, 0.025, 0.040, 0.060)  # place: object origin this far inside the region's open side (m)
    shelf_place_lat: tuple = (0.0, 0.03, -0.03)  # ... and this far sideways from the region's centre line (m)
    shelf_place_floor: float = 0.003  # ... its bottom this far over the interior's floor at the release (m)
    shelf_place_obj_clear: float = 0.003  # ... the object there this far from every other body (m)
    shelf_place_budget_s: float = 420.0  # place: planning time budget (s)
    shelf_place_gap_pref: float = 0.057  # place: the pre-shaped opening tried first (m)
    shelf_place_goal_keys: int = 6  # place: stop the goal search once this many grasp kinds have a goal
    shelf_place_cruise: tuple = (0.04, 0.08, 0.14)  # transfer: cruise this much above the higher end (m)
    shelf_near: float = 0.30      # pose checks against the boxes within this of the target's centre (m)
    shelf_tries: int = 12         # candidates past the pose / arm checks tried for the joined approach
    shelf_w_roll: float = 0.2     # cost per deg of roll
    shelf_w_turn: float = 0.1     # cost per deg of the hand's total rotation from the start
    shelf_w_depth: float = 0.5    # cost per mm of rim depth off shelf_depth_pref ...
    shelf_depth_pref: float = 0.010  # ... the preferred pad depth below the rim (m)
    shelf_w_frac: float = 0.2     # cost per % of box height off the middle
    # level pinch through a shelf opening (shelf_level.py; default off)
    shelf_level: bool = False     # with shelf_side, the level pinch is tried before the rolled grasps
    shelf_level_step: float = 10.0  # approach directions every this many deg
    shelf_level_ray: float = 0.13  # ... a direction is open when its ray out of the object is free for this long (m)
    shelf_level_wall_up: float = 0.003  # ... of bodies rising at least this much over the ray (m)
    shelf_level_open: bool = False  # level pinch also with nothing over the object
    shelf_level_encl: float = 0.12  # the enclosure is the body whose board is at most this far over the object's top (m)
    shelf_level_ray_clear: float = 0.012  # ... the ray clears every other body by this (m)
    shelf_level_fracs: tuple = (0.5, 0.65, 0.8, 0.9)  # pad height as a fraction of the object's height ...
    shelf_level_zmax: float = 0.06  # ... at most this far above its bottom (m) ...
    shelf_level_floor: float = 0.012  # ... at least this far above it (m)
    shelf_level_top_in: float = 0.004  # ... and at least this far below its top (m)
    shelf_level_clear: float = 0.008  # the open gripper exceeds the object's width across the approach by at least this (m)
    shelf_level_pitch: tuple = (0.0, 10.0, 20.0, 30.0)  # approach tilted down this much from the level (deg)
    shelf_level_ins: tuple = (0.24, 0.20, 0.16, 0.12, 0.08)  # straight entry along the approach (m)
    shelf_level_cost0: float = -100.0  # cost offset (negative: before every rolled candidate)
    shelf_level_w_off: float = 0.3  # cost per deg off the free fan's centre
    shelf_level_w_pitch: float = 0.5  # cost per deg of pitch
    shelf_level_w_frac: float = 2.0  # cost per pad-height rank
    shelf_level_width_slack: float = 0.008  # pinch widths up to this much over the narrowest one of the open fan (m) ...
    shelf_level_w_width: float = 1.0  # ... at this cost per mm
    shelf_level_inset: float = 0.022  # a deep object is also pinched this far behind its front face (m) ...
    shelf_level_w_near: float = 3.0  # ... at this extra cost
    shelf_level_close_d: float = 0.025  # close command allowed within this of the grasp on the entry line (m)
    shelf_level_close_lat: float = 0.012  # ... and within this of the entry line (m)
    shelf_level_carry_scale: float = 1.0  # carry speed scale after a level pinch
    shelf_level_exit_lifts: tuple = (0.015, 0.012, 0.010, 0.006, 0.003)  # exit: the object lifted off its floor by this first (m)
    shelf_level_exit_v: float = 0.008  # exit speed (m/step)
    shelf_level_v: float = 0.007  # straight entry speed (m/step)
    shelf_level_jlim: float = 0.25  # IK at the grasp keeps every arm joint this far from its limit (rad)
    shelf_level_join: bool = False  # the level pinch's exit blended into the carry (slide_out._join_carry)
    shelf_level_join_blends: tuple = (0.3, 0.2, 0.12)  # ... overlaps tried (fraction of the shorter of exit / carry)
    shelf_level_setdown: bool = False  # set-down after a level pinch with the wrist turned about the vertical (level_setdown.py)
    shelf_level_sd_turns: tuple = (0.0, 30.0, -30.0, 60.0, -60.0)  # ... turns tried around "approach pointing away from the robot" (deg)
    shelf_level_sd_spot: float = 0.02  # ... object spots: the plain plan's one and 8 around it at this distance (m)
    shelf_level_sd_margin: float = 0.004  # ... release: posed hand + held object keep this from every other body (m)
    shelf_level_sd_side_margin: float = 0.015  # ... and this from every other body but the table (m)
    shelf_level_sd_path_margin: float = 0.010  # ... the whole turned carry keeps this from every body but the table (m)
    shelf_level_sd_raises: tuple = (0.0, 0.03, 0.06, 0.10)  # ... cruise raised by these until the carry clears (m)
    shelf_level_sd_tries: int = 8  # ... (turn, spot) releases tried for a clear carry, the lowest first
    shelf_level_sd_start_zone: float = 0.04  # ... the first part of the carry, this long, is not checked (m)
    shelf_level_sd_v_down: float = 0.008  # ... lowering speed (m/step)
    shelf_level_sd_blends: tuple = ((0.6, 0.5), (0.6, 0.3), (0.4, 0.15))  # ... lift / move / lower overlaps (fraction of the shorter piece)
    shelf_level_sd_gain: float = 0.005  # ... taken only when its release is at least this much lower than the plain plan's (m)
    shelf_level_stall_n: int = 0  # drop release after a level pinch: open once the hand has stalled this many steps (0 = off)
    shelf_level_stall_v: float = 0.001  # ... stalled = moving less than this per step (m)
    shelf_level_stall_d: float = 0.03  # ... within this of the plan's end (m)
    shelf_level_arm_n: int = 8    # the arm's links are checked at this many points of the joined approach
    # microwave take-out by the handle (microwave_take.py; default off)
    mw_take_handle: bool = False  # handle candidates in shelf.prepare (kind 'rim_side')
    mw_take_rolls: tuple = (45.0, 30.0, 60.0, 75.0, 90.0)  # approach axis rolled from the vertical toward the object's centre (deg)
    mw_take_insets: tuple = (0.005, 0.008)  # pad centre this far inside the handle's outer edge (m)
    mw_take_zfracs: tuple = (0.5, 0.7, 0.3)  # ... at these fractions of the handle's height
    mw_take_roll_pref: float = 45.0  # preferred roll (deg)
    mw_take_w_roll: float = 0.2   # cost per deg off the preferred roll
    mw_take_w_frac: float = 0.1   # cost per % of handle height off the middle
    mw_take_skews: tuple = (0.0,)  # finger axis turned about the approach axis (deg); (0.0,) = no skew
    mw_take_w_skew: float = 0.1   # cost per deg of skew
    mw_take_exit_lifts: tuple = (0.006, 0.010, 0.003)  # level-first exit: straight up this much first (m)
    mw_take_lift_lead: int = 3    # the slide-out starts this many steps before the predicted pad contact (0 = off)
    # handle place (skills/handle_place.py; default off)
    mw_handle_place: bool = False  # On(handle-held object, table region): rigid carry turning the hand about the vertical
    mw_hp_turns: tuple = tuple(float(x) for x in range(-120, 121, 15))  # candidate turns of the hand about the vertical (deg)
    mw_hp_grid: int = 5           # landing spots: grid x grid in the region
    mw_hp_inset: float = 0.015    # object origin this far inside the region's edges (m)
    mw_hp_floor: float = 0.004    # held object's bottom this far over the surface at the release (m)
    mw_hp_in: float = 0.05        # vertical way in: from this far above the set-down pose (m)
    mw_hp_back: float = 0.07      # way out: back along the horizontal approach direction this far (m) ...
    mw_hp_up: float = 0.05        # ... then up this much (m)
    mw_hp_margin: float = 0.010   # hand mesh / held object clearance to every other body at the goal, way in, way out (m)
    mw_hp_w_turn: float = 0.04    # cost per deg of turn
    mw_hp_w_off: float = 25.0     # cost per m of the spot off the region centre
    mw_hp_w_room: float = 60.0    # bonus per m of hand room at the goal ...
    mw_hp_room_cap: float = 0.04  # ... capped at this (m)
    mw_hp_v_in: float = 0.006     # way in / out speed (m/step)
    mw_hp_direct: bool = False    # try one straight move to the way in's top before the up-over-down transfer
    mw_hp_direct_lifts: tuple = (0.0, 0.03, 0.06)  # ... straight (0) or straight up this much first (m)
    mw_hp_a_scale: float = 1.0    # acceleration scale of the handle_place moves
    mw_hp_keep: int = 4           # feasible plans collected, the one with the fewest carry steps taken ...
    mw_hp_w_cost_steps: float = 2.0  # ... counting each unit of cost as this many steps
    mw_hp_arm_samples: int = 6    # wrist links checked at this many poses along the carry ...
    mw_hp_arm_margin: float = 0.004  # ... keeping this from every other body (m)
    mw_hp_direct_max_turn: float = 60.0  # the straight carry only for turns up to this (deg)
    mw_hp_v: float = 0.0          # > 0: transfer speed instead of the run's v_max (m/step)
    mw_hp_ik_tries: int = 80      # candidates given to the IK / arm checks, cheapest first
    mw_take_exit_v: float = 0.0   # > 0: speed of the handle take-out's exit instead of under_v (m/step)
    mw_hp_ik_iters: int = 300     # IK iterations
    # tilted plate insert (plateins.py; default off)
    plateins: bool = False        # In(flat rim-held object, drawer) with an opening shorter than the plate: the tilted insert
    plateins_slack: float = 0.005  # ... applies when the opening is shorter than the plate + this (m)
    plateins_over_h: float = 0.10  # ... overhang = a box over the interior whose bottom is within this above the rim (m)
    plateins_tilt: float = 55.0   # ... the plate's tilt in the pinch (deg, far side down)
    plateins_tilt_band: float = 3.0  # ... also checked at the tilt +- this (deg)
    plateins_hang_deg: float = 75.0  # ... the hanging tilt while the wrist turns (deg)
    plateins_slip: float = 0.015  # ... the rim's slide through the pads along the plate's radius (m)
    plateins_pitch: float = 25.0  # ... hand pitch (deg, its far end up)
    plateins_depths: tuple = (0.003, 0.006, 0.009, 0.012, 0.015, 0.018, 0.022, 0.026, 0.030, 0.035, 0.040)  # ... far edge from the back wall (m)
    plateins_floor_gap: float = 0.006  # ... far edge this high above the floor at the release (m)
    plateins_land_margin: float = 0.002  # ... flat landing this far inside the front wall preferred (m)
    plateins_plate_margin: float = 0.003  # ... plate clearance at the nominal tilt (m)
    plateins_margin: float = 0.004  # ... hand clearance, and the plate's during the turn (m)
    plateins_in_len: float = 0.10  # ... oblique insertion length (m)
    plateins_in_deg: float | None = None  # ... insertion direction below horizontal (deg; None = the plate's tilt)
    plateins_in_v: float = 0.005  # ... insertion speed (m/step)
    plateins_raises: tuple = (0.0, 0.03, 0.06, 0.10)  # ... cruise raised by these until the path clears (m)
    plateins_blends: tuple = ((0.6, 0.4), (0.3, 0.4), (0.3, 0.7), (0.0, 0.4), (0.0, 0.7), (0.0, 0.15), (0.4, 0.0))  # ... lift-move / move-insert overlaps
    plateins_still_v: float = 0.0015  # ... the joined reference may not stay slower than this (m/step) ...
    plateins_still_max: int = 4   # ... for more than this many steps
    plateins_start_zone: float = 0.03  # ... the first part of the carry, this long, is not checked (m)
    plateins_plate_lift: float = 0.10  # ... the plate models are checked once the hand is this far above its start (m)
    plateins_turn_max: float = 200.0  # ... wrist turn limit (deg)
    plateins_q7_max: float = 2.75  # ... joint 7 estimate kept within this (rad)
    plateins_release_near: float = 0.025  # ... release once the reference ahead is within this of the end (m; 0 = the lag-led release)
    plateins_lean_ok: bool = False  # a plate placed by plateins may end leaning in the drawer (exempt from the toppled rule)
