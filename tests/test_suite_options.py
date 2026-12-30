"""Suite-scoped execution defaults: LIBERO-90 only, never the four suites."""
from libero_generator.common.params import PlanParams
from libero_generator.primitives.turn_on_off import CtrlParams
from libero_generator.primitives.pick_and_place.params import CtrlParams as PP
from libero_generator.primitives.open_close.params import CtrlParams as OC
from libero_generator.runtime import suite_options
from libero_generator.sequences import SequenceParams


def test_four_suites_untouched():
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        prm, ctrl, seq = PlanParams(), CtrlParams(), SequenceParams()
        assert suite_options.apply(suite, prm, ctrl) == {} and suite_options.apply(suite, prm, seq) == {}
        assert prm == PlanParams() and ctrl == CtrlParams() and seq.child == {}
        pp = PP(); assert suite_options.apply(suite, PlanParams(), pp) == {} and pp == PP()
        oc = OC(); assert suite_options.apply(suite, PlanParams(), oc) == {} and oc == OC()


def test_libero90_lift_out():
    ctrl, seq = CtrlParams(), SequenceParams()
    assert not ctrl.lift_out
    suite_options.apply("libero_90", PlanParams(), ctrl); suite_options.apply("libero_90", PlanParams(), seq)
    assert ctrl.lift_out and seq.child.get("lift_out") is True


def test_libero90_one_mechanism_holds_every_option():
    """All LIBERO-90 options live in the one SUITE_OPTIONS entry (knob lift-out, pacing, open_close, drawer grasps)."""
    opts = suite_options.SUITE_OPTIONS["libero_90"]
    for k in ("lift_out", "pace", "top_dest_split", "sweep_slow", "under_tilt", "rim_arm_nominal_depth"):
        assert opts.get(k) is True
    assert opts.get("blend_skip_start_touch") == 0.002 and OC().blend_skip_start_touch == 0.0
    oc = OC(); suite_options.apply("libero_90", PlanParams(), oc); assert oc.blend_skip_start_touch == 0.002
    assert set(suite_options.SUITE_OPTIONS) == {"libero_90"}


def test_candidates_scoped():
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.candidates(suite, "turn_on_off", dict(on=True)) is None
    assert suite_options.candidates("libero_90", "sequence", {}) is None
    assert "a_turn=" in suite_options.candidates("libero_90", "turn_on_off", dict(on=True))
    assert "a_turn_off=" in suite_options.candidates("libero_90", "turn_on_off", dict(on=False))
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.candidates(suite, "open_close", dict(open=True)) is None
    assert suite_options.candidates("libero_90", "open_close", dict(open=True)).startswith("rot_kr=-1,")


def test_libero90_tail_rot_direct():
    """open_close's one-turn tail join and rotation feedback are off by default (four suites) and on for libero_90 only."""
    assert OC().tail_rot_direct == 0.0 and OC().rot_kr < 0
    oc, seq = OC(), SequenceParams()
    suite_options.apply("libero_90", PlanParams(), oc); suite_options.apply("libero_90", PlanParams(), seq)
    assert oc.tail_rot_direct > 0 and seq.child.get("tail_rot_direct") == oc.tail_rot_direct


def test_libero90_under_tilt():
    ctrl, seq = PP(), SequenceParams()
    assert not ctrl.under_tilt
    suite_options.apply("libero_90", PlanParams(), ctrl); suite_options.apply("libero_90", PlanParams(), seq)
    assert ctrl.under_tilt and seq.child.get("under_tilt") is True
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        c2 = PP(); suite_options.apply(suite, PlanParams(), c2)
        assert not c2.under_tilt


def test_libero90_pan_lead_in():
    """The lift-out starts with the release and its dip is bridged, LIBERO-90 only (the composer field on the sequence,
    the bridge on pick_and_place, via the sequence's child dict)."""
    seq = SequenceParams(); pp = PP()
    suite_options.apply("libero_90", PlanParams(), seq); suite_options.apply("libero_90", PlanParams(), pp)
    assert seq.lead_in_at_release is True and seq.child.get("approach_bridge") == ("lead_in",)
    assert pp.approach_bridge == ("lead_in",) and PP().approach_bridge == () and SequenceParams().lead_in_at_release is False


def test_exported_reference_libero_90_only():
    """The reference from the reference dataset's exported sequences is scoped to LIBERO-90; the four suites keep theirs."""
    from libero_generator.runtime import sources
    assert sources.EXPORTED_REFERENCE_SUITES == ("libero_90",)
    assert not {"libero_spatial", "libero_object", "libero_goal", "libero_10"} & set(sources.EXPORTED_REFERENCE_SUITES)


def test_libero90_under_box_low():
    """under_box low entry: on for LIBERO-90 only, off by default and for the four suites."""
    assert not PP().under_box_low
    c = PP(); suite_options.apply("libero_90", PlanParams(), c); assert c.under_box_low
    seq = SequenceParams(); suite_options.apply("libero_90", PlanParams(), seq); assert seq.child.get("under_box_low") is True
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        c2 = PP(); suite_options.apply(suite, PlanParams(), c2)
        assert not c2.under_box_low


def test_libero90_place_lift_raises():
    from libero_generator.primitives.pick_and_place import CtrlParams as PPCtrl
    from libero_generator.primitives.pick_and_place.place import plan_place
    import inspect
    assert inspect.signature(plan_place).parameters["lift_raises"].default == ()
    c = PPCtrl()
    assert c.place_lift_raises == ()
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        c = PPCtrl(); suite_options.apply(suite, PlanParams(), c); assert c.place_lift_raises == ()
    # suite-wide off for libero_90 as well;
    # per-task TASK_OPTIONS entries may switch it on
    c, seq = PPCtrl(), SequenceParams()
    suite_options.apply("libero_90", PlanParams(), c); suite_options.apply("libero_90", PlanParams(), seq)
    assert c.place_lift_raises == () and "place_lift_raises" not in seq.child


def test_rot_kr_scoped():
    """The tracker's rotation feedback gain rot_kr: off (kr) by default and for the four suites, 0.8 for libero_90 on
    pick_and_place / pick_and_drop / open_close and on a sequence's steps; insert / turn_on_off and the composer keep kr."""
    from libero_generator.primitives.pick_and_drop.params import CtrlParams as PD
    from libero_generator.primitives.insert.params import CtrlParams as INS
    for cls in (PP, PD, OC):
        assert cls().rot_kr < 0
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for cls in (PP, PD, OC):
            c = cls(); suite_options.apply(suite, PlanParams(), c); assert c.rot_kr < 0
        seq = SequenceParams(); suite_options.apply(suite, PlanParams(), seq); assert "rot_kr" not in seq.child
    for cls in (PP, PD, OC):
        c = cls(); suite_options.apply("libero_90", PlanParams(), c); assert c.rot_kr == 0.8 and c.kr == 0.15
    for cls in (CtrlParams, INS):
        c = cls(); suite_options.apply("libero_90", PlanParams(), c); assert not hasattr(c, "rot_kr") and c.kr == cls().kr
    seq = SequenceParams(); suite_options.apply("libero_90", PlanParams(), seq)
    assert seq.child.get("rot_kr") == 0.8 and seq.kr == 0.15 and not hasattr(seq, "rot_kr")


def test_rot_kr_tracker_gain():
    """The policy's tracker takes rot_kr when it is > 0, kr otherwise (default behaviour unchanged)."""
    from dataclasses import replace
    from libero_generator.policy_base import PrimitivePolicy

    class P(PrimitivePolicy):
        def _reset(self): pass
    assert P(None, PlanParams(), PP(), render=None).tracker.g.kr == 0.15
    assert P(None, PlanParams(), replace(PP(), rot_kr=0.8), render=None).tracker.g.kr == 0.8
    assert P(None, PlanParams(), CtrlParams(), render=None).tracker.g.kr == CtrlParams().kr


def test_rot_kr_schedule_scoped():
    """The planned-turn schedule of rot_kr (rot_kr_w_lo) is on for libero_90's pick_and_place / pick_and_drop (and their sequence
    steps) only; open_close keeps the constant rot_kr; the four suites get neither."""
    from libero_generator.primitives.pick_and_drop.params import CtrlParams as PD
    for cls in (PP, PD):
        assert cls().rot_kr_w_lo == 0.0
        c = cls(); suite_options.apply("libero_90", PlanParams(), c); assert c.rot_kr_w_lo > 0
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            c = cls(); suite_options.apply(suite, PlanParams(), c); assert c.rot_kr_w_lo == 0.0
        c = cls(); suite_options.apply("libero_90", PlanParams(), c); assert c.rot_kr_hold >= 1000   # kr for the rest of the step
    oc = OC(); suite_options.apply("libero_90", PlanParams(), oc); assert not hasattr(oc, "rot_kr_w_lo")
    seq = SequenceParams(); suite_options.apply("libero_90", PlanParams(), seq); assert seq.child.get("rot_kr_w_lo", 0) > 0


def test_rot_kr_schedule():
    """rot_kr while the reference does not turn; kr after a planned turn faster than rot_kr_w_hi, back to rot_kr after the hold."""
    from dataclasses import replace
    import numpy as np
    from libero_generator.common.rotation import rodrigues
    from libero_generator.policy_base import PrimitivePolicy

    class P(PrimitivePolicy):
        def _reset(self): pass
    c = replace(PP(), rot_kr=0.8, rot_kr_w_lo=0.014, rot_kr_hold=15)
    p = P(None, PlanParams(), c, render=None)
    I = np.eye(3); turn = rodrigues(np.array([0.0, 0.0, 0.05]))
    p._schedule_kr(I, I); assert p.tracker.g.kr == 0.8
    for _ in range(30):
        p._schedule_kr(I, turn)
    assert abs(p.tracker.g.kr - 0.15) < 1e-3
    for _ in range(c.rot_kr_hold):
        p._schedule_kr(I, I)
    assert abs(p.tracker.g.kr - 0.15) < 1e-3                   # still within the hold
    for _ in range(60):
        p._schedule_kr(I, I)
    assert p.tracker.g.kr == 0.8
    assert not P(None, PlanParams(), replace(PP(), rot_kr=0.8), render=None)._kr_sched


def test_refine_and_open_close_candidates_scoped():
    """The refinement variants and the open_close candidates are LIBERO-90 only."""
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        for prim in ("pick_and_place", "pick_and_drop", "sequence", "open_close", "insert", "turn_on_off"):
            assert suite_options.refine(suite, prim) == []
        assert suite_options.candidates(suite, "open_close", dict(open=False)) is None
    v = suite_options.refine("libero_90", "pick_and_place")
    assert v == [{"skew_approach": 0.15, "skew_carry": 0.15}] and suite_options.refine("libero_90", "pick_and_drop") == v
    assert suite_options.refine("libero_90", "sequence")[0]["ray_level_w"] == 0.06
    assert suite_options.refine("libero_90", "open_close") == []
    # no 6 mm/step touch candidate (jerk); the libero_90 open_close candidates are the rot_kr pair
    assert "ray_v_touch" not in suite_options.candidates("libero_90", "open_close", dict(open=False))
    assert OC().ray_v_touch == 0.003
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.refine_jerk_guard(suite) is False
    assert suite_options.refine_jerk_guard("libero_90") is True          # a kept refinement never raises the mean jerk
    v[0]["skew_carry"] = 1.0
    assert suite_options.refine("libero_90", "pick_and_place")[0]["skew_carry"] == 0.15   # callers get copies

def test_rot_kr_fallback_scoped():
    """The plain-kr rerun of an invalid rot_kr attempt is a LIBERO-90 run option only."""
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.run_option(suite, "rot_kr_fallback", False) is False
    assert suite_options.run_option("libero_90", "rot_kr_fallback", False) is True


def test_rot_kr_fallback_plain_kr():
    pp, seq, oc = PP(), SequenceParams(), OC()
    assert not suite_options.rot_kr_active(pp) and not suite_options.rot_kr_active(seq)
    for c in (pp, seq, oc):
        suite_options.apply("libero_90", PlanParams(), c)
    assert suite_options.rot_kr_active(pp) and suite_options.rot_kr_active(seq) and suite_options.rot_kr_active(oc)
    for c in (pp, seq, oc):
        k = suite_options.plain_kr(c)
        assert not suite_options.rot_kr_active(k) and suite_options.rot_kr_active(c)   # a copy; the original keeps rot_kr
    k = suite_options.plain_kr(pp)
    assert k.rot_kr_w_lo == pp.rot_kr_w_lo and k.kr == pp.kr                           # nothing else changes
    assert suite_options.plain_kr(seq).child["lift_out"] is True


def test_strict_bad():
    assert not suite_options.strict_bad(dict(max_disp_mm=0.5, min_clearance_mm=-1.0))
    assert suite_options.strict_bad(dict(max_disp_mm=0.51, min_clearance_mm=0.0))
    assert suite_options.strict_bad(dict(max_disp_mm=0.0, min_clearance_mm=-1.01))
    assert not suite_options.strict_bad({})


def test_sequence_rot_kr_candidates():
    """Put-in-and-close sequences (LIBERO-90 N-04/05/06) try the default path candidates with rot_kr and with plain kr; any other
    sequence, and every four-suite sequence, keeps the default set."""
    put = dict(primitive="pick_and_place", args=dict(target="butter_1", dest="d_top_region", contain=True))
    close = dict(primitive="open_close", args=dict(target="d_top_region", open=False))
    opn = dict(primitive="open_close", args=dict(target="d_top_region", open=True))
    c = suite_options.candidates("libero_90", "sequence", dict(steps=[opn, put, close]))
    assert c == "carry_path=arc,profile,arc,profile;place_path=corner,profile,corner,profile;rot_kr=0.8,0.8,-1,-1"
    assert suite_options.candidates("libero_90", "sequence", dict(steps=[opn, put])) is None
    assert suite_options.candidates("libero_90", "sequence", dict(steps=[close, put])) is None      # close before the put (N-02 shape)
    other = dict(close, args=dict(target="other_region", open=False))
    assert suite_options.candidates("libero_90", "sequence", dict(steps=[put, other])) is None
    stack = [dict(primitive="pick_and_place", args=dict(target="bowl_1", dest="bowl_2")),
             dict(primitive="pick_and_place", args=dict(target="bowl_2", dest="tray_1_contain_region", nested=("bowl_1",)))]
    assert suite_options.candidates("libero_90", "sequence", dict(steps=stack)) == c                  # stack-and-carry (N-64 / N-65)
    assert suite_options.candidates("libero_90", "sequence", dict(steps=stack[:1])) is None
    assert suite_options.candidates("libero_10", "sequence", dict(steps=stack)) is None
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert suite_options.candidates(suite, "sequence", dict(steps=[opn, put, close])) is None


def test_sequence_candidates_extend_the_default_set():
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "scripts" / "generate.py").read_text()
    default = re.search(r'^DEFAULT_CANDIDATES = "([^"]+)"', src, re.M).group(1)
    assert default == ";".join(f"{k}={','.join(v)}" for k, v in suite_options._DEFAULT_PATHS)
