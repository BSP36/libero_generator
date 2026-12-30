"""Execution-parameter defaults scoped to a benchmark suite (applied by scripts/generate.py before --set overrides).

The four-suite skills (libero_spatial / object / goal / 10) must keep their behaviour; an option that is wanted for
LIBERO-90 but changes a four-suite episode is switched on here, per suite.
A key is applied to the primitive's execution parameters when they have the field, and for a sequence to every step
that has it (SequenceParams.child)."""
from __future__ import annotations

SUITE_OPTIONS: dict[str, dict] = {
    # lift_out: turn_on_off lifts the hand out after the turn, so that the next approach does not turn the knob back.
    # pace: pick_and_place / pick_and_drop generate an episode that is far shorter but jerkier than its reference once more
    #   with a lower acceleration limit (runtime/pace.py, applied by scripts/generate.py).
    # top_dest_split: pick_and_drop's top grasp next to its destination falls back to a split / shifted grasp when nothing fits
    #   (TopGrasp._dest_split).
    # sweep_slow: open_close pulls a drawer with something standing in its way slowly across the open threshold and stops there.
    # under_tilt: pick_and_place takes a rim under an overhang with a tilted grasp from outside it.
    # rim_arm_nominal_depth: a varied (deeper) rim grasp that leaves the wrist in the cabinet is planned again at the nominal
    #   depth.
    # blend_skip_start_touch (m): open_close's blend guard leaves out the bodies within this distance of the hand at the
    #   step's start (the object the previous step just released).
    # blend_closing_fingers: a join after a release is accepted only when it reaches the drawer after the fingers are predicted
    #   closed.
    # tail_rot_direct (rad): a levelling handed over to an open_close's approach and that approach's own turn are made as one
    #   turn when that saves more than this.
    # approach_bridge ("lead_in"), lead_in_at_release: after the knob's lift-out the lift starts with the release command and the
    #   speed dip where the lift meets the next approach is bridged by a quintic (skills/bridge.py).
    # under_box_low: a box under an overhang whose descent is blocked: the hand goes down beside the grasp and slides in level
    #   (after under_box and under_tilt fail).
    # rim_handle_offsets (deg): rim grasp of a body with a handle (a mug): the finger axis may also be oblique to the wall by
    #   these angles. rim_handle_w_rot: weight of the wrist turn in the rim-angle cost of such a body (default 1.0).
    # lower_a_max_shallow (m/step^2): acceleration limit of a pick_and_drop into a shallow lowered compartment, instead of
    #   lower_a_max.
    # rot_kr: the tracker's rotation feedback gain for pick_and_place / pick_and_drop / open_close, standalone and as sequence
    #   steps (insert, turn_on_off and the composer's transitions keep 0.15).
    #   rot_kr_w_lo (rad/step), rot_kr_hold (steps): pick_and_place / pick_and_drop use rot_kr only until the plan turns faster
    #   than rot_kr_w_lo, then the plain gain for rot_kr_hold steps (1000: the rest of the step).
    # top_strip_fit: when pick_and_drop's neighbour-bound top grasp fits at no margin level, the fit is checked on the fingers'
    #   strip with up to 35 deg skew (TopGrasp._strip_fit).
    # under_box_level: under_box with the hand's levelled, off-centre mesh bands, after every other under-box variant failed.
    #   under_box_level_first: its over-slide right after the plain under_box, before under_tilt and the low entry.
    # lift_clear: the place's lift is checked in 3-D against every geom; a straight lift that would hit a geom it does not touch
    #   at the grasp goes diagonally away from it.
    # rim_oblique_mesh: the oblique mug grasp is checked with the fingers' meshes instead of their boxes.
    # contain_drop3d: a place into a drawer with no set-down spot (the low drop) checks the spot and the place plan against the
    #   fixture in 3-D (contain3d.py).
    # rim_sag_max_drop (m): the most a rim-held object's assumed sag may drop its far end.
    # lmove_raises (m): the lift-move-set-down is also searched with the cruise raised by each of these; a shorter plan with a
    #   lower plan_score is kept.
    # profile_resample (m): grid of the profile path's time law. profile_apex (m): width of the smooth minimum that joins the
    #   rise and fall curves below a raised cruise.
    # region_table_top: a table region's landing surface is the table top under the goal (LIBERO-90's table regions have their
    #   site below the table top); when the region's centre admits no touch, the nearest point of the region (15 % inset) that
    #   does, else the plain drop. region_press (m): the object's planned bottom this far below the surface at the end of the
    #   descent. region_setdown_blend: the descent lasts at least this many horizontal ramps.
    # contact_allowance: open_close in a scene whose goal itself needs contact with one object names that object
    #   (runtime/allowance.py); the fixture's motion slows through the contact and the validity layer (scripts/generate.py)
    #   exempts exactly that object.
    # push_side: a drawer close whose every push family is blocked by an object in front of the bar pushes the bar off-centre,
    #   where the object's round side leaves room.
    # w_door (rad/step): angular speed of the door close (default 0.06).
    "libero_90": {"lift_out": True, "pace": True, "top_dest_split": True, "sweep_slow": True, "under_tilt": True,
                  "rim_arm_nominal_depth": True, "blend_skip_start_touch": 0.002, "blend_closing_fingers": True,
                  "tail_rot_direct": 0.1, "approach_bridge": ('lead_in',), "lead_in_at_release": True,
                  "under_box_low": True,
                  "rim_handle_offsets": (0.0, -30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0),
                  "rim_handle_w_rot": 2.0, "lower_a_max_shallow": 0.00065, "rot_kr": 0.8, "rot_kr_w_lo": 0.014,
                  "rot_kr_hold": 1000, "top_strip_fit": True, "under_box_level": True, "under_box_level_first": True,
                  "lift_clear": True, "rim_oblique_mesh": True, "contain_drop3d": True, "rim_sag_max_drop": 0.06,
                  "lmove_raises": (0.005, 0.01, 0.02), "profile_resample": 0.0005, "profile_apex": 0.01,
                  "region_table_top": True, "region_press": 0.002, "region_setdown_blend": 2.0,
                  "contact_allowance": True, "push_side": True, "w_door": 0.03},
}


def _knob_candidates(args: dict) -> str:
    """Turn on: candidates of the turn acceleration a_turn; turn off: of a_turn_off."""
    return "a_turn=0.015,0.010,0.007" if args.get("on", True) else "a_turn_off=0.007,0.005"


def _open_close_candidates(args: dict) -> str:
    """Candidates of the tracker's rotation feedback (open_close CtrlParams.rot_kr): the plain gain first, then 0.8."""
    return "rot_kr=-1,0.8"


# scripts/generate.py DEFAULT_CANDIDATES (kept in step with it: the sequence candidates below extend that set)
_DEFAULT_PATHS = (("carry_path", ("arc", "profile")), ("place_path", ("corner", "profile")))


def _sequence_candidates(args: dict) -> str | None:
    """Put-in-and-close (pick_and_place contain into a drawer, then Close of the same region) and stack-and-carry (a
    pick_and_place step with `nested`): the default path candidates once with rot_kr and once with the plain gain. Every other
    sequence keeps the default set (None)."""
    steps = list(args.get("steps") or ())
    hit = any(s.get("primitive") == "pick_and_place" and (s.get("args") or {}).get("contain")
              and any(t.get("primitive") == "open_close" and (t.get("args") or {}).get("open") is False
                      and (t.get("args") or {}).get("target") == s["args"].get("dest") for t in steps[i + 1:])
              for i, s in enumerate(steps))
    hit = hit or any(s.get("primitive") == "pick_and_place" and (s.get("args") or {}).get("nested") for s in steps)
    if not hit:
        return None
    kr = ("0.8", "-1")
    cols = [f"{k}={','.join(v * len(kr))}" for k, v in _DEFAULT_PATHS]
    return ";".join(cols + ["rot_kr=" + ",".join(x for x in kr for _ in _DEFAULT_PATHS[0][1])])


# per-episode candidates (scripts/generate.py --candidates; the best by the five metrics is kept) replacing the default set
# (whose keys a standalone turn_on_off / open_close does not have: its two candidates are the same run)
SUITE_CANDIDATES: dict[str, dict] = {
    "libero_90": {"turn_on_off": _knob_candidates, "open_close": _open_close_candidates, "sequence": _sequence_candidates},
}

# refinement (scripts/generate.py run_refine): after the episode (and its fail retries) is generated, it is generated once more per
# entry with these execution parameters added (same variation seed, same selected candidate; a sequence passes them to its steps)
# and the variant replaces it when it is valid, no worse on the safety numbers and better on the five-metric score (the geometric
# mean of the five metrics, no reference). The variants lean the approach's and the carry's speed bells toward the grasp
# stop (FlowParams.skew_approach / skew_carry, common.timing.skew_retime); the sequence variant also levels the hand faster
# after a pitched drawer push (open_close ray_level_w).
SKEW = {"skew_approach": 0.15, "skew_carry": 0.15}
SUITE_REFINE: dict[str, dict] = {
    "libero_90": {"pick_and_place": [SKEW], "pick_and_drop": [SKEW], "sequence": [dict(SKEW, ray_level_w=0.06)]},
}


# refinement keep rule with a jerk guard: a variant is kept only when its mean EE jerk is also not higher than the current
# best's. On for libero_90; the four suites have no refinement.
SUITE_REFINE_JERK_GUARD: dict[str, bool] = {"libero_90": True}


def refine_jerk_guard(suite: str) -> bool:
    """Does the suite's refinement require the mean jerk not to rise (SUITE_REFINE_JERK_GUARD)?"""
    return bool(SUITE_REFINE_JERK_GUARD.get(suite, False))


# refinement keep rule with a steps cap, per task (the acceptance box of runtime/strategy.py: steps ratio <= 1.1): a variant
# whose steps ratio (the run's five_ratio on a dataset scene, else against the task's frozen pacing reference,
# runtime/pace.task_ratios) is above the cap is kept only when it is not longer than the current best.
TASK_REFINE_STEPS_MAX: dict[str, dict[str, float]] = {
    "libero_90": {"LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket": 1.1},   # N-55
}


def refine_steps_max(suite: str, task_name: str) -> float | None:
    """The task's steps-ratio cap for kept refinements (None: no cap; every task without an entry, and the four suites)."""
    return TASK_REFINE_STEPS_MAX.get(suite, {}).get(task_name)


def refine(suite: str, primitive: str) -> list:
    """The refinement variants of a suite's primitive (empty: none)."""
    return [dict(v) for v in SUITE_REFINE.get(suite, {}).get(primitive, [])]


# per-task execution parameters on top of the suite's (scripts/generate.py applies them after SUITE_OPTIONS, before --set):
# keys as in SUITE_OPTIONS.
# a_max (m/step^2): a lower acceleration limit for tasks whose mean EE jerk is above their reference's (the per-task steps ratio
# stays <= 1.1). bulge_rel_max: the seeded variation's approach bow as a fraction of the approach's horizontal distance, at
# most. a_pull: the slot pull's own acceleration.
TASK_OPTIONS: dict[str, dict[str, dict]] = {
    "libero_90": {
        "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet": {"a_max": 0.0010},                          # N-01
        "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet": {"a_max": 0.0006, "a_pull": 0.0004},          # N-08
        "KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate": {"a_max": 0.0009, "bulge_rel_max": 0.15},   # N-13
        "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate": {"a_max": 0.0009, "bulge_rel_max": 0.15},  # N-14
        "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove": {"a_max": 0.0008},                                # N-20
        # N-27: flow, sharp_arrive / sharp_lift: the grasp as a V, with no grip hold. contain_inset (m): the bottle goes in at
        # least this far from the drawer's side walls. contain_reach (m): a spot without a touch set-down is taken when the
        # object's origin gets this far below the region top during the descent. contain_near_open 0: the drop in every scene,
        # never the slide mode, so that the task has one strategy. Candidate family and route: ops/strategy_pref.json.
        "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet": {"a_max": 0.00075, "bulge_rel_max": 0.15,
                                                                                   "flow": True, "sharp_arrive": 1.0,
                                                                                   "sharp_lift": 1.0, "contain_inset": 0.06,
                                                                                   "contain_reach": 0.01,
                                                                                   "contain_near_open": 0.0},
        # N-46: the pan carry may cruise 2 or 4 cm higher when that starts the move earlier in the lift (place_lift_raises); the
        # pan at pan_a_max, the knob step at a_max, no grip hold (flow)
        "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it": {"place_lift_raises": (0.02, 0.04), "pan_a_max": 0.0006,
                                                                          "flow": True, "a_max": 0.0011},
        # N-24: the hook's moves into contact at v_contact (m/step), joined fully (blend_contact 1.0)
        "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer": {"v_contact": 0.004, "blend_contact": 1.0,
                                                                                         "a_max": 0.0011},
        "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack": {"a_max": 0.0006, "bulge_rel_max": 0.15},  # N-28
        "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove": {"a_max": 0.0008},                         # N-39
        # N-48: the box grasp as a V (flow, sharp_arrive / sharp_lift), the approach 1.3x slower (approach_stretch) with its
        # speed bell leaning late (skew_approach)
        "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket": {"flow": True, "sharp_arrive": 1.0,
                                                                                     "sharp_lift": 1.0, "approach_stretch": 1.3,
                                                                                     "skew_approach": 0.3, "a_max": 0.0011},
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate": {"a_max": 0.0008},                           # N-73
        # drop_release_near (m): on a drop to a table region the open command also fires once the set-down plan is within this
        # distance of its end. N-38 keeps the drop in every scene (region_table_top off), so that the task has one strategy.
        "KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate": {"drop_release_near": 0.005,              # N-38
                                                                         "region_table_top": False},
        "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy": {"drop_release_near": 0.005},  # N-85

        # N-70 / N-71: the drop in every scene, so that each task has one strategy. The route families of N-35 / N-39 / N-70 /
        # N-71 (straight) and N-86 (bow) are in ops/strategy_pref.json (route).
        "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate": {"region_table_top": False},     # N-70
        "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate": {"region_table_top": False},    # N-71

        # pan_root: the KITCHEN_SCENE3 frying pan is gripped at the root of its handle instead of by its far rim
        # (pick_and_place/pan_root.py); the rim grasp stays the fallback when no root grip keeps the margins.
        # place_lift_raises (m): the cruise may be this much higher than required when that shortens the plan.
        "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove": {"pan_root": True, "place_lift_raises": (0.02, 0.04)},                 # N-19
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it": {"pan_root": True, "place_lift_raises": (0.02, 0.04)},  # N-22

        # LIVING_ROOM_SCENE5 mugs onto the plates: place_lift_raises as above; v_max (m/step) flattens the approach's speed bell.
        "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate": {"place_lift_raises": (0.02, 0.04), "a_max": 0.0010},  # N-66
        "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate": {"place_lift_raises": (0.02, 0.04), "v_max": 0.011},  # N-69
    },
}


def task_options(suite: str, task_name: str) -> dict:
    """The task's own execution-parameter overrides (empty for every task without an entry, and for the four suites)."""
    return dict(TASK_OPTIONS.get(suite, {}).get(task_name, {}))


# runner options (scripts/generate.py), per suite. retry_strict: the fail-retry (and the choice among candidates) also treats a run
# that moved a non-target object more than STRICT_DISP_MM or came closer than STRICT_CLEARANCE_MM as failed, not only a failure or
# an oracle collision (the strict validity rule). The four suites keep the oracle-only rule.
# rot_kr_fallback: an attempt with the raised rotation feedback (rot_kr > 0) that is not a valid demonstration (goal missed, oracle
# collision, or the stricter rule: a non-target object moved > STRICT_DISP_MM or a clearance < STRICT_CLEARANCE_MM) is generated
# once more with the SAME variation seed and the plain gain kr before a fail-retry moves on to a new seed
RUN_OPTIONS: dict[str, dict] = {
    "libero_90": {"retry_strict": True, "rot_kr_fallback": True},
}
STRICT_DISP_MM = 0.5
STRICT_CLEARANCE_MM = -1.0


def run_option(suite: str, key: str, default=None):
    return RUN_OPTIONS.get(suite, {}).get(key, default)


def strict_bad(r: dict) -> bool:
    """The strict validity rule, beyond the oracle's rule: max non-target displacement > STRICT_DISP_MM or min clearance <
    STRICT_CLEARANCE_MM."""
    return (r.get("max_disp_mm") or 0.0) > STRICT_DISP_MM or (r.get("min_clearance_mm") or 0.0) < STRICT_CLEARANCE_MM


def rot_kr_active(ctrl) -> bool:
    """Does this primitive (or any step of this sequence) run with the raised rotation feedback rot_kr?"""
    child = getattr(ctrl, "child", None) or {}
    return getattr(ctrl, "rot_kr", -1.0) > 0 or child.get("rot_kr", -1.0) > 0


def plain_kr(ctrl):
    """A copy of ctrl with rot_kr switched off (the tracker uses kr), for itself and for a sequence's steps."""
    import copy
    c = copy.deepcopy(ctrl)
    if hasattr(c, "rot_kr"):
        c.rot_kr = -1.0
    child = getattr(c, "child", None)
    if child is not None and "rot_kr" in child:
        child["rot_kr"] = -1.0
    return c


# candidate selection (scripts/generate.py run_candidates): keep the task's preferred candidate family (runtime/strategy.py,
# ops/strategy_pref.json) unless it is invalid or breaks the acceptance box defined there; tol: its score may exceed the best by
# at most this (None: any). route_prefer: the task's route family (straight / bow) in the place planner, for the tasks whose
# table entry is active (ops/strategy_pref.json route.active). LIBERO-90 only: one path family per task across scenes for
# imitation learning.
SUITE_STRATEGY: dict[str, dict] = {
    "libero_90": {"cand_prefer": True, "cand_prefer_tol": None, "route_prefer": True},
}


def strategy(suite: str) -> dict:
    """The suite's candidate-selection options (empty: the score rule alone)."""
    return dict(SUITE_STRATEGY.get(suite, {}))


def candidates(suite: str, primitive: str, args: dict) -> str | None:
    f = SUITE_CANDIDATES.get(suite, {}).get(primitive)
    return f(args) if f else None


def apply(suite: str, prm, ctrl) -> dict:
    """Set the suite's options on prm / ctrl in place; returns what was applied."""
    return _apply(SUITE_OPTIONS.get(suite, {}), prm, ctrl)


def apply_task_options(suite: str, task_name: str, prm, ctrl) -> dict:
    """Set the task's options (TASK_OPTIONS) on prm / ctrl in place, after the suite's; returns what was applied."""
    return _apply(task_options(suite, task_name), prm, ctrl)

def apply_task(suite: str, task_name: str, prm, ctrl) -> dict:
    """Set the task's strategy options (runtime/strategy.task_options: the route family, when the suite's route_prefer is on)
    on prm / ctrl in place, after the suite's options; returns what was applied (empty for the four suites)."""
    from . import strategy as _strategy
    return _apply(_strategy.task_options(suite, task_name, strategy(suite)), prm, ctrl)


def _apply(opts: dict, prm, ctrl) -> dict:
    done = {}
    for k, v in opts.items():
        tgts = [t for t in (prm, ctrl) if hasattr(t, k)]
        for t in tgts:
            setattr(t, k, v)
        if not tgts and hasattr(ctrl, "child"):
            ctrl.child[k] = v
        if tgts or hasattr(ctrl, "child"):
            done[k] = v
    return done
