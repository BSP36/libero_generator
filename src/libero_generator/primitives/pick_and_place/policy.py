"""pick_and_place: pick an object and set it down on a destination so that LIBERO's On(obj, X) holds.

A chain of skills (skills/, docs/skills.md): approach_pick with the grasp target PlaceGrasp -> grip_settle ->
slide_out (only after a grasp under an overhang) -> a place skill chosen by the place plan from a fresh snapshot:
low_carry_place, lift_move_place or place_into. Release when the held object touches the destination ('touch') or led by
the predicted release lag ('drop'). Phase labels: approach, hold, exit, place, release, done.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import scene as S
from ...common.approach import plan_summary
from ...common.params import PlanParams
from ...common.variation import Variation, scaled
from ...skills.approach_pick import ApproachPick
from ...skills.base import SkillChain
from ...skills.grasp_targets import PlaceGrasp
from ...skills.grip_settle import GripSettle
from ...skills.place_on import PlaceSkill, place_factory, resolve_destination  # noqa: F401  (resolve_destination: re-exported)
from ...skills.lift_off import skip_slide_out
from ...skills.slide_out import SlideOut
from .params import CtrlParams
from .place import place_summary


class PickAndPlacePolicy(SkillChain):
    name = "pick_and_place"
    CHAIN = "approach_pick[box | rim | under | drawer | moka_top | moka_handle | moka_handle2 | stack] -> grip_settle -> (slide_out) -> low_carry_place | lift_move_place | place_into | lay_into"
    lead_in_ok = True                       # a sequence may hand over a lift-out to join into the approach (skills/lead_in.py)
    finish_phases = ("release", "done")     # in a sequence the step ends once the object is set down (On / In can hold earlier)

    @property
    def retreat_after(self) -> float:
        """release_lift: the next sequence step starts with this lift-out joined into its approach (0: off); after a
        wedge set-down (contain_wedge) at least wedge_lift: the hand is low in the drawer (L-04: a close approach planned
        from there sweeps into the wine bottle)."""
        h = float(getattr(self.ctrl, "release_lift", 0.0) or 0.0)
        if ((getattr(self, "dest_info", None) or {}).get("wedge") or {}).get("used"):
            h = max(h, float(getattr(self.ctrl, "wedge_lift", 0.0) or 0.0))
        return h

    @property
    def level_own(self) -> bool:
        """After a wedge set-down the composer runs the levelling (its wedge_lift rise) itself instead of handing it to the next
        step: a close approach blended into it moves the hand out of the drawer while still low and drags the bowl along
        (L-04)."""
        return self.keep_lift and not getattr(self.ctrl, "wedge_hand_over", False)

    @property
    def keep_lift(self) -> bool:
        """After a wedge set-down the composer keeps the wedge_lift lift-out (also from rest)."""
        return bool(((getattr(self, "dest_info", None) or {}).get("wedge") or {}).get("used")) and getattr(self.ctrl, "wedge_lift", 0.0) > 0

    @property
    def level_lift_hint(self):
        """The composer's levelling move after the release (None: its own level_rise straight up): after a wedge set-down
        wedge_lift straight up, the hand being low in the drawer (L-04: a close approach planned from 30 mm over the
        release sweeps into the wine bottle)."""
        if ((getattr(self, "dest_info", None) or {}).get("wedge") or {}).get("used") and getattr(self.ctrl, "wedge_lift", 0.0) > 0:
            return (0.0, 0.0, float(self.ctrl.wedge_lift))
        return None

    @property
    def rise_v(self) -> float:
        """Upward reference speed of the running release rise (m/step; 0 when none): the composer hands it over."""
        return float(getattr(self, "_rise_v", 0.0) or 0.0)

    def __init__(self, env, target: str, dest: str | None = None, prm: PlanParams = PlanParams(), ctrl: CtrlParams = CtrlParams(),
                 variation: Variation = Variation(), render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand"),
                 pack: bool = False, contain: bool = False, pack_next: tuple = (), nested: tuple = ()):
        self.target, self.dest = target, dest
        self.nested = tuple(nested)         # objects resting nested in the target, carried with it (stack.py; LIBERO-90 N-64/65)
        self.contain = contain              # In(obj, fixture region): inside the region's box, on the moving body (drawer)
        self.pack = pack                    # more objects will follow onto the same region: use its near half
        self.pack_next = tuple(pack_next)   # ... those later objects (order-aware packing, place_on._pack_goal)
        self.var = replace(variation, speed=tuple(ctrl.speed_var)).draw()   # narrower speed jitter
        prm = replace(prm, axis_speed=ctrl.axis_speed, w_max=ctrl.w_max, v_blend=ctrl.v_blend)       # this primitive's planning choices
        prm = scaled(prm, ctrl.speed_scale)                                # nominal speed (v_max, a_max, v_app)
        super().__init__(env, prm, ctrl, render, cameras)

    def _reset(self):
        super()._reset()
        self.dest_info = None; self.grasp_kind = None; self.margin_level = None
        self.dest_p0 = None; self.dest_shift = 0.0; self.obj_p0 = None; self.grasp_push = None; self.place_margin_level = 1.0
        self.under_info = None; self.drawer = None; self.drawer_info = None; self.stacked_on = None; self.pitch_deg = 0.0; self.pitch_info = None; self.lean_deg = 0.0; self.lean_info = None
        self.landed_at = None; self.release_pred = None; self.pre_place = None; self.moka_info = None; self.pan_root_info = None; self.support_floor = None; self.rim_tilt_info = None
        if hasattr(self, "_prm0"):                                     # undo the support-grasp acceleration of a previous scene
            self.prm = self._prm0
        if hasattr(self, "_ctrl0"):                                    # undo the careful-grasp override of a previous scene
            self.ctrl = self._ctrl0
        if hasattr(self, "_ctrl_auto"):                                # ... and the contain-mode choice
            self.ctrl = self._ctrl_auto
        self.contain_auto = None
        self.touch_keys = None; self.stack_info = None; self.stack_tail = None; self.rim_fold = None
        self.lift_off_support = None; self.lift_off_info = None; self.lift_off_settle = None
        self.shelf_info = None; self.handle_place_info = None                                         # side-grasp records

    def _target_height(self) -> float:
        from ...common import scene as S
        snap = S.snapshot(self.env.sim); B = snap.bodies[S.find_body(snap, self.target)]
        return float(B.hi[2] - B.lo[2])

    nested_tail_in_ok = True                # a stack carry (nested objects) takes the composer's levelling as a tail-in (skills/tail_in.py)

    def setup(self, obs):
        c = self.ctrl
        if c.tall_carry_scale < 1.0:                                   # a tall target (G-10's bottle) slower over the whole
            base = self.__dict__.setdefault("_prm_base", self.prm)     # step; the
            self.prm = scaled(base, c.tall_carry_scale) if self._target_height() >= c.tall_carry_h else base
            self._prm0 = self.prm                                      # grasp's own a_max overrides start from it
        if self.contain and c.lay_tall and c.lay_a_max > 0 and self.dest:  # a lay into a drawer (lay.py, LIBERO-90 N-33): gentler ramps
            from .lay import lay_expected                                   # for the whole step
            if lay_expected(self.env, self.target, self.dest, c):
                self.prm = replace(self.prm, a_max=min(self.prm.a_max, c.lay_a_max))
        tail = getattr(self, "tail_in", None)
        if tail is None or not self.nested or hasattr(self.env, "_real"):
            return super().setup(obs)
        self._setup_tail(obs, tail)

    def _setup_tail(self, obs, tail):
        """A stack carry after the stacking step (LIBERO-90 N-64/65): the composer hands its levelling over as a tail; the stack
        grasp is planned from the levelled pose (on a posed copy of the state, skills/tail_in.py) and its approach is blended
        into the levelling (no hold between the release and the approach)."""
        from ...common import posed
        from ...common.paths import Path
        from ...common.rotation import quat_xyzw_to_mat
        from ...skills.tail_in import join_tail, posed_view
        c = self.ctrl; real = self.env
        self.env, ik_err = posed_view(real, tail.p[-1], tail.R[-1])
        try:
            super().setup(obs)
            hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)
            parts = posed.part_points(hand, closed=False)
            skip = {self.tkey, *(S.find_body(self.scene, n) for n in self.nested)}
            obs_ = posed.obstacles(S.tables_as_support(S.split_large(self.scene, max_extent=0.0)), skip=skip)
        finally:
            self.env = real
        plan = self.skills[0].plan
        Rv = quat_xyzw_to_mat(self.scene.site_quat)
        J, s, k_grip, info = join_tail(tail, Path(plan.p, plan.R), plan.T, Rv, parts, obs_, c.stack_tail_margin, c.stack_tail_tol,
                                       c.stack_tail_overlaps)
        plan.p, plan.R, plan.T = J.p, J.R, J.T
        self.stack_tail = dict(info, ik_err=float(ik_err), start=int(s))

    def build(self) -> list:
        self._contain_mode()
        return [ApproachPick(self, PlaceGrasp(self.target)),
                GripSettle(self, "touch", min_gaps=False),
                lambda k, p, R, gap: SlideOut(self, self.plan) if self.grasp_kind in ("rim_under", "box_under", "rim_tilt", "box_tilt", "rim_side", "box_side")   # side grasps: + *_side
                and not skip_slide_out(self, self.plan) else None,
                place_factory(self, self.dest, self.contain, self.pack)]

    def update(self, k, p, R, gap):
        sim = self.env.sim
        if self.dest_p0 is not None:                                    # privileged read: did the destination get pushed?
            _, d = S._raw(sim)
            self.dest_shift = max(self.dest_shift, float(np.linalg.norm(d.xpos[self._dest_b][:2] - self.dest_p0[:2])))
        if self.closed_at is not None and self.obj_p0 is None:          # object position when the close command fires
            _, d = S._raw(sim); self.obj_p0 = d.xpos[self._tb].copy()
        super().update(k, p, R, gap)
        if self.grasped_at == k and self.grasp_push is None:
            _, d = S._raw(sim); self.grasp_push = float(1000 * np.linalg.norm(d.xpos[self._tb][:2] - self.obj_p0[:2]))

    def _contain_mode(self):
        """contain_mode 'auto' (In(obj, drawer)): a drawer opened less than contain_near_open past its open threshold
        gets the short drop (the slide plan, final pose up to near_slide_rise_max up), any other the low drop. Near the
        threshold the cabinet front overhangs the open part: the low drop wedges the bowl under it and the drawer does not
        close (L-04)."""
        c = self.ctrl
        cw = str(getattr(c, "contain_wedge", "") or "")
        if self.contain and (cw == "all" or self.dest in cw.split(",")):   # set it down (place_on._wedge_plan), the mode chosen
            self.ctrl = replace(c, contain_wedge="")                # here the fallback
            self._contain_mode()
            self._ctrl_auto = c                                     # (reset restores the wedge setting)
            fb = self.ctrl.contain_mode
            if fb in ("drop", "slide"):
                self.ctrl = replace(self.ctrl, contain_wedge=cw, contain_mode="wedge", wedge_fallback=fb)
                self.contain_auto = dict(self.contain_auto or {}, mode="wedge", fallback=fb)
            return
        if not self.contain or c.contain_mode != "auto":
            return
        from ..open_close.articulation import find_joints
        js = [j for j in find_joints(self.env, self.dest) if j.kind == "slide"]
        past = min(((j.q - j.open_target) * j.open_sign for j in js), default=None)
        near = past is not None and past < c.contain_near_open
        self._ctrl_auto = c
        self.ctrl = replace(c, contain_mode="slide", slide_margin=c.near_slide_margin, slide_rise_max=c.near_slide_rise_max) if near \
            else replace(c, contain_mode="drop")
        self.contain_auto = dict(mode=self.ctrl.contain_mode, past_open_mm=None if past is None else round(1000 * past, 2))

    # ---- grasp-dependent quantities the place skills use ---------------------------------------
    @property
    def _corner_sag(self):
        """Tilt for the place corner clearance only (None: the carry sag, no separate check)."""
        c = self.ctrl
        if c.corner_sag_deg is not None:
            return float(c.corner_sag_deg)
        return max(0.0, self._sag - c.corner_sag_relief) if self._sag > 0 else None

    @property
    def _sag(self) -> float:
        """Tilt of a rim-held object about the grip assumed for the carry clearance (the pitch removes part of it)."""
        sag = max(0.0, self.ctrl.rim_sag_deg - self.pitch_deg) if self.grasp_kind in ("rim", "rim_drawer", "rim_stack", "rim_tilt") else 0.0
        cap = getattr(self.ctrl, "rim_sag_max_drop", None)
        if cap is None or sag <= 0.0:
            return sag
        if getattr(self, "_sag_capped", None) is None or self._sag_capped[0] != sag:
            snap = S.snapshot(self.env.sim)                          # the held object's reach from the grip (the place is planned at
            cor = snap.bodies[self.tkey].corners                     # the grasp pose)
            reach = float(np.max(np.linalg.norm(cor[:, :2] - np.asarray(snap.site_pos, float)[:2], axis=1)))
            eff = sag if reach * np.sin(np.radians(sag)) <= cap else float(np.degrees(np.arcsin(min(1.0, cap / max(reach, 1e-9)))))
            self._sag_capped = (sag, eff, round(reach, 3))
        return self._sag_capped[1]

    def _base_xy(self):
        _, d = S._raw(self.env.sim)
        return d.xpos[self.body_id("robot0_base")][:2].copy()

    # ---- the skills' records under the primitive's names (result.json, log.npz) ----------------------
    @property
    def plan(self):
        return self.skills[0].plan

    def _place_skill(self):
        return next((s for s in self.skills if isinstance(s, PlaceSkill)), None)

    @property
    def place(self):
        s = self._place_skill()
        return s.place if s is not None else None

    @property
    def pl_from(self):
        s = self._place_skill()
        return s.k0 if s is not None else None

    def summary(self) -> dict:
        return dict(**({"lift_off": self.lift_off_info} if self.lift_off_info is not None else {}), **({"lift_off_settle": self.lift_off_settle} if self.lift_off_settle is not None else {}), **({"stack": self.stack_info} if self.stack_info is not None else {}), **({"stacked": getattr(self, "stacked_info", None)} if getattr(self, "stacked_info", None) is not None else {}), **({"plate": getattr(self, "plate_info", None)} if getattr(self, "plate_info", None) is not None else {}), **({"stack_tail": self.stack_tail} if self.stack_tail else {}), **({"rim_fold": self.rim_fold} if self.rim_fold else {}), lead_in=(self.skills[0].lead_info if self.skills else None), grasp_kind=self.grasp_kind, margin_level=self.margin_level, under=self.under_info, **({'shelf': self.shelf_info} if getattr(self, 'shelf_info', None) is not None else {}), **({'handle_place': self.handle_place_info} if getattr(self, 'handle_place_info', None) is not None else {}), **({'drawer': self.drawer_info} if self.drawer_info is not None else {}), **({'moka': self.moka_info} if self.moka_info is not None else {}), **({'pan_root': self.pan_root_info} if self.pan_root_info is not None else {}), **({'rim_tilt': self.rim_tilt_info} if self.rim_tilt_info is not None else {}), **({'support_floor': self.support_floor} if self.support_floor is not None else {}), pitch=self.pitch_info, lean=self.lean_info, stacked_on=self.stacked_on, place_margin_level=self.place_margin_level, plan=plan_summary(self.plan), place=(place_summary(self.place) if self.place is not None else None),
                    destination=self.dest_info, contain_auto=self.contain_auto)

    def upright_exempt(self) -> dict:
        """lay_into (lay.py, LIBERO-90 N-33) releases a tall object low so that it falls onto its side by plan."""
        from ...skills.place_on import LayInto
        out = super().upright_exempt()
        if any(isinstance(s, LayInto) for s in self.skills):
            out[self.target] = "pick_and_place lay_into: the object falls onto its side (planned)"
        if (getattr(getattr(self, "ctrl", None), "plateins_lean_ok", False)                                     # plateins_lean_ok:
                and ((getattr(self, "dest_info", None) or {}).get("plateins") or {}).get("used")):  # the plate
            out[self.target] = "plateins: released leaning inside the drawer"  # may rest leaning in it
        return out

    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict:
        plan = self.plan; a = self.skills[0]
        slip_mm = None
        if self.pl_from is not None:
            k0 = self.pl_from; k1 = self.released_at if self.released_at is not None else len(L["p"])
            dz_site = L["p"][k0:k1, 2] - L["p"][k0, 2]; dz_obj = L["target_pos"][k0:k1, 2] - L["target_pos"][k0, 2]
            slip_mm = float(1000 * np.max(dz_site - dz_obj)) if k1 > k0 else 0.0
        land_err = None
        if self.place is not None:
            land_err = float(1000 * np.linalg.norm(L["target_pos"][min(n_int - 1, len(L["p"]) - 1), :2] - self.place.obj_goal_xy))
        return dict(**self.summary(), **({"hang_clear": self.hang_clear} if getattr(self, "hang_clear", None) is not None else {}),
                    slip_mm=slip_mm, land_err_mm=land_err, land_corr_mm=getattr(self, 'land_corr_mm', None), **({'relevel': self.relevel_info} if getattr(self, 'relevel_info', None) else {}), dest_shift_mm=1000 * self.dest_shift, grasp_push_mm=self.grasp_push, release_pred=self.release_pred,
                    place_arrival=(self.pl_from + self.place.T if self.place is not None else None),
                    steps=dict(close=self.closed_at, arrive=a.arrived_at, touched=self.touched_at, grasped=self.grasped_at, place=self.pl_from,
                               landed=self.landed_at, released=self.released_at, done=done_step, interest=n_int, trigger=a.trigger),
                    grasp_ok=self.grasped_at is not None,
                    skills=[dict(name=s.name, start=s.k0) for s in self.skills if hasattr(s, "k0")],
                    track_err_mm=dict(max=float(1000 * np.abs(L["p"][: plan.T + 1] - L["p_ref"][: plan.T + 1]).max()),
                                      arrive=float(1000 * np.linalg.norm(L["p"][min(plan.T, len(L["p"]) - 1)] - plan.p[-1]))))

    def log_arrays(self) -> dict:
        plan, pl, sc = self.plan, self.place, self.scene
        pr = plan.profile
        return dict(plan_p=plan.p, plan_R=plan.R, prof_s=pr["s"], prof_xy=pr["xy"], prof_req=pr["req"], prof_ground=pr["ground"],
                    prof_binding=np.asarray(pr["binding"]), prof_t=pr["t"], stages=np.array(plan.stages, float), finger_axis=plan.grasp.finger_axis,
                    gripper_parts=np.array([[q.z_lo, q.z_hi, q.radius, q.finger, q.eu, q.ew] for q in sc.gripper]),
                    bodies=np.array(list(sc.bodies)), body_lo=np.array([B.lo for B in sc.bodies.values()]), body_hi=np.array([B.hi for B in sc.bodies.values()]),
                    support_z=sc.support_z, tip_dz=sc.tip_dz,
                    tr_p=(pl.p if pl is not None else np.zeros((0, 3))), tr_u=(pl.profile["u"] if pl is not None else np.zeros(0)),
                    tr_xy=(pl.profile["xy"] if pl is not None else np.zeros((0, 2))), tr_req=(pl.profile["req"] if pl is not None else np.zeros(0)),
                    tr_from=(self.pl_from if pl is not None else -1), tr_zc=(pl.z_cruise if pl is not None else np.nan),
                    tr_held_dz=(pl.checks["held_bottom_dz"] if pl is not None else np.nan))
