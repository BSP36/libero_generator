"""SequencePolicy: run primitive policies one after another inside one episode (docs/sequences.md, 'Running the steps').

Each step's primitive policy is created when the step starts and plans from the state it finds (its
setup snapshots the world then). A step is finished when its own goal literal holds (the env's own
predicate evaluation, read-only) or its policy reaches 'done'. Between steps the composer opens the
gripper, waits until it has opened (release_steps at most) and retreats straight up by `retreat`
(min-jerk), tracking with its own tracker. The oracle ends the episode when every literal holds."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..common import scene as S
from ..common.control import Gains, Tracker, as_stored
from ..common.params import PlanParams
from ..common.paths import Path
from ..common.timing import mj, mj_duration
from ..common.variation import Variation
from ..primitives import get as get_primitive
from ..common.rotation import rodrigues
from ..primitives.base import PrimitivePolicy


@dataclass
class SequenceParams:
    g_rot: tuple = (0.0322, 0.0149, 0.0239)
    rho_rot: tuple = (0.75, 0.88, 0.79)
    kp: float = 0.30
    kr: float = 0.15
    release_steps: int = 4        # transition: at most this many steps holding still with the gripper opening
    open_gap: float = 0.030       # ... or until the pad gap exceeds this (m)
    release_steps_touch: int = -1  # -1 = off: release_steps / open_gap after a 'touch' set-down (the object rests on its
    open_gap_touch: float = 0.0    # support: no drop to wait for; a basket drop keeps the defaults)
    reopen_past: float = 0.0      # an implicit Open of a drawer region in reopen_regions that holds by less than this (m) is run
    reopen_regions: str = ""       # anyway (it pulls the drawer further open)
                                  # (comma-separated regions; L-04: a bowl does not fit the bottom drawer near its threshold)
    reopen_over_travel: float = 0.0   # ... that Open's over_travel (0: the open_close default, 30 mm)
    reopen_to: float = 0.0        # ... and is done once the drawer is this far past (0: reopen_past)
    reopen_v_pull: float = 0.0    # ... its pull speed (m/step; 0: the open_close default)
    reopen_a_pull: float = 0.0    # ... and acceleration (m/step^2; 0: the default)
    retreat: float = 0.0          # transition: then straight up by this much (m; 0: the next step's approach rises itself)
    v_retreat: float = 0.010      # retreat speed limit (min-jerk peak, m/step)
    level_tilt: float = 5.0       # transition: a hand tilted more than this (deg; a drawer hook leaves it at 45, a pitched rim grasp
                                  # 6-12) is turned back
    level_rise: float = 0.03      # to vertical while rising this much: the next step's gripper model (common.scene.refine_hand,
    level_tol: float = 2.0        # ... and holds until the hand is within this of vertical (deg)
    level_settle: int = 10        # ... for at most this many steps
    level_w: float = 0.06         # common.posed.part_points) assumes a vertical hand at its snapshot (G-04: after the
                                  # pitched open, the hand measures 18 cm across and no grasp is admissible); rad/step
    lead_in: bool = True          # a step's lift-out (retreat_after) is joined into the next step's approach when that primitive
                                  # supports it (lead_in_ok; skills/lead_in.py), instead of a rest-to-rest lift here (G-04)
    lead_in_tail: bool = True     # ... and a move still running when its step finishes (G-04's pull past the open threshold) is handed
                                  # over too, blended into that lift (no hold and restart at the release)
    lead_in_tail_overlap: float = 1.0   # ... the lift starts this fraction of min(tail, lift) steps before the tail ends
    lead_in_tail_decel: float = 1.0     # ... the brake's peak deceleration, x a_max
    lead_in_at_release: bool = False    # ... and starts with the release command, without the hold for the opening fingers, after a
                                  # step whose grip may be left that way (lift_at_release: turn_on_off's pinch of a knob's ridge, which
                                  # a vertical lift cannot turn; N-46 / N-22: no near-still steps between the knob turn and
                                  # the pan approach). Off by default; switched on by ops/recipe/options.txt and, for libero_90, by
                                  # runtime/suite_options.py
    tail_in: bool = True          # a step still running a free move it hands over (handover(): insert's tilted retreat) finishes at
                                  # once and the next step joins its path into that move when it supports it (tail_in_ok;
                                  # skills/tail_in.py): no stop between the steps (L-10 retreat -> door approach)
    level_tail: bool = True       # a levelling (level_tilt) before a step that takes a tail-in (tail_in_ok) is handed over to it as
                                  # that step's tail (skills/tail_in.py) instead of being run here: the step plans from the levelled
                                  # pose and blends its approach into the levelling, no fresh tracker and no stop (L-04 drawer release
                                  # -> close: without it the hand makes an extra mid-air motion after the release)
    level_tail_w: float = 0.02    # ... levelled at this peak rate (rad/step) then
    stack_keep_tilt: bool = False  # no levelling before a stack carry, its grasp planned with the hand as it is (stack.py stack_keep;
                                  # off: the outward-leaning palm meets the upper rim in every pad height, N-64)
    stack_a_max: float = 0.0009   # acceleration limit of every step of a sequence with a stack carry (0: off; LIBERO-90 N-64/65)
    stack_tail: bool = True       # a stack carry takes the levelling before it as a tail-in (level_tail; LIBERO-90 N-64/65)
    level_stack_w: float = 0.02   # levelling rate (rad/step) before a stack carry (LIBERO-90 N-64/65; level_w elsewhere)
    finish_on_free: bool = False  # default off: a pick step in its release phase also finishes once the dropped object is
    free_after: float = 1.0       # predicted free (release lag + free_after steps after the open command) instead of when its literal
                                  # holds: without it the hand holds still while the object falls
    child: dict = field(default_factory=dict)   # execution-parameter overrides applied to every step that has the field
    # drawer relay (sequences/drawer_relay.py): out of an open drawer into a lower drawer of the same cabinet -> set the object
    # down on the cabinet's own top (else a free table region), close the upper drawer, then put it in (off by default)
    drawer_relay: bool = False
    # upward drawer relay (sequences/drawer_relay.py relay_up_steps): out of an open drawer into a CLOSED HIGHER drawer of the same cabinet
    # (bottom -> middle): the destination's implicit Open would cover the source drawer, so the object is first set down (cabinet top /
    # free table region), then Open(destination) and the put-in (off by default)
    drawer_relay_up: bool = False
    # open-and-take, "open the drawer and take X out of it": an Open of a drawer region that a later pick takes its target out
    # of finishes only once the drawer is this far past the predicate's open threshold (m; LIBERO cabinets: threshold -0.14 of the
    # -0.16 travel), its pull planned drawer_take_over further. Off (0): the step finishes at the threshold and the object in
    # the drawer cannot be taken out (examples/open_drawer_take_bowl sets it).
    drawer_take_open: float = 0.0
    drawer_take_retries: int = 0     # ... a pull that ended short of that (the hook slipped) is run again this often (0: off)
    drawer_take_over: float = 0.03   # ... the pull is planned this much further (the hook slips ~15 mm): the step ends while it still moves
    # close-push flow (primitives/open_close/closepush.py): after a drawer push (closed fist, nothing released) no hold for the
    # opening fingers: the push's still running move is braked into the next step's lift-out (lead_in_tail) and the fingers open
    # on the way (off by default)
    cp_push_flow: bool = False
    # early start after a relay set-down: after the drawer relay's set-down on the cabinet top, the next step (the push-Close, which closes the
    # fingers again) starts once the finger gap passes this (m) instead of open_gap (0: off)
    zy_relay_open_gap: float = 0.0
    cp_press: bool = False        # after the last step put a flat object (grasp height < cp_press_h) down and the goal does not hold
    cp_press_h: float = 0.03      # yet: press its raised rim down with the closed fingertips (sequences/closepush_press.py)
    cp_press_tilt: float = 4.0    # ... when it lands tilted more than this (deg)
    cp_press_v: float = 0.0015    # ... landed: body speed below this (m/step)
    cp_press_hover: float = 0.06  # the hand starts down at once to this far over the object's top ...
    cp_press_hover_drop: float = 0.10   # ... by at most this much
    cp_press_v_hover: float = 0.006
    cp_press_in: float = 0.012    # press point: the highest corner moved this far toward the object's centre (first that clears,
    cp_press_in_max: float = 0.05 # in 6 mm steps up to this; the hand box meets the closed drawer's bar above the raised rim at 12 mm)
    cp_press_above: float = 0.012 # the joined path passes this far above it ...
    cp_press_over: float = 0.003  # ... and goes down to this far below the rim height lying flat
    cp_press_v_down: float = 0.004
    cp_press_blend: float = 0.5
    cp_press_margin: float = 0.003   # posed clearance of the closed hand to every body but the object
    cp_press_pitches: tuple = (0.0, 15.0, 25.0, 35.0)   # hand pitch candidates (deg, fingertips toward the raised rim)
    cp_press_stall: int = 6       # the press lifts off (cp_press_lift) once the object lies flat or the hand went down < 0.5 mm in
    cp_press_lift: float = 0.03   # this many steps (a wedged object is never pinned)
    # final rise (sequences/platestill.py; 0 = off): after the last step, while the goal does not hold
    # yet, the hand withdraws straight up by this (m) from the running release rise instead of holding at zero action
    ps_final_rise: float = 0.0
    ps_final_rise_v: float = 0.003   # ... peak speed (m/step; runtime/release.py RISE_V)


def _env(env):
    e = env
    while not hasattr(e, "_eval_predicate") and hasattr(e, "env"):
        e = e.env
    return e


class SequencePolicy(PrimitivePolicy):
    name = "sequence"

    def __init__(self, env, steps: list, prm: PlanParams = PlanParams(), ctrl: SequenceParams = SequenceParams(),
                 variation: Variation = Variation(), render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand")):
        self.steps, self.variation = steps, variation
        if ctrl.stack_a_max > 0 and any(st["args"].get("nested") for st in steps):   # a stack sequence (LIBERO-90 N-64/65): gentler
            from dataclasses import replace                                         # ramps for every step and transition
            prm = replace(prm, a_max=min(prm.a_max, ctrl.stack_a_max))
        super().__init__(env, prm, ctrl, render, cameras)

    def _reset(self):
        self.i = -1; self.child = None; self.children = []; self.trans = None; self.phase = "start"
        self.bounds = []; self.k_child0 = 0; self._lead = None; self._tail_in = None
        self._cp_press = None; self._cp_tracker = None                    # close-push press

    # ---- steps -------------------------------------------------------------------------------
    def setup(self, obs):
        self.scene = S.snapshot(self.env.sim, finger_q=float(obs["robot0_gripper_qpos"][0]))
        from dataclasses import replace
        from ..common.rotation import quat_xyzw_to_mat
        Rq = quat_xyzw_to_mat(self.scene.site_quat)                       # the episode's start hand yaw = the wrist's neutral
        self.prm = replace(self.prm, yaw_neutral=float(np.arctan2(Rq[1, 0], Rq[0, 0])))
        self.tkey = next(iter(self.scene.bodies))
        if self.ctrl.drawer_relay:                                        # drawer relay
            from .drawer_relay import relay_steps
            self.steps, self.relay_info = relay_steps(self.env, self.steps)
        if getattr(self.ctrl, "drawer_take_open", 0.0) > 0:             # open-and-take pulls the drawer out
            from .drawer_relay import mark_take_open
            self.take_open_info = mark_take_open(self.env, self.steps)
        if getattr(self.ctrl, "drawer_relay_up", False):                  # upward drawer relay
            from .drawer_relay import relay_up_steps
            self.steps, info_up = relay_up_steps(self.env, self.steps)
            self.relay_info = list(getattr(self, "relay_info", None) or []) + info_up
        self._start(0)

    def _start(self, i):
        self.i = i
        while i < len(self.steps) and self.steps[i].get("skip_if_holds") and self._literal_holds(i):
            self.bounds.append(dict(step=i, primitive=self.steps[i]["primitive"], literal=self.steps[i]["literal"], start=self.k, finish=self.k,
                                    trans_end=self.k, skipped=True))
            self.children.append(None); i += 1; self.i = i               # an implicit precondition that already holds (drawer open)
        if i >= len(self.steps):
            self.child = None; self.phase = "done"; return
        st = self.steps[i]
        cls, ctrl_cls = get_primitive(st["primitive"])
        if self._tail_in is not None and not self._takes_tail(i):
            tail = self._tail_in; self._tail_in = None                  # defensive: a step that cannot take a handed-over move
            self.child = None; self._tail_transition(tail, i); return   # (tail_in_ok) does not drop it: it runs here first
        ctrl = ctrl_cls()
        for k, v in self.ctrl.child.items():
            if hasattr(ctrl, k):
                setattr(ctrl, k, v)
        if getattr(self, "_reopen_i", None) == i and hasattr(ctrl, "over_travel"):   # reopen_past: that pull's own numbers
            for k_, v_ in (("over_travel", self.ctrl.reopen_over_travel), ("v_pull", self.ctrl.reopen_v_pull), ("a_pull", self.ctrl.reopen_a_pull)):
                if v_ > 0:
                    setattr(ctrl, k_, float(v_))
        if st.get("take_open") and getattr(self.ctrl, "drawer_take_open", 0.0) > 0 and hasattr(ctrl, "over_travel"):   # open-and-take:
            ctrl.over_travel = max(float(ctrl.over_travel), float(self.ctrl.drawer_take_open) + float(self.ctrl.drawer_take_over))   # the pull goes further
        self.child = cls(self.env, prm=self.prm, ctrl=ctrl, variation=self.variation, render=None, **st["args"])
        self.child.seq_next = i + 1 < len(self.steps)                   # a step follows (read only by the turn_rise option)
        if self._lead is not None:
            self.child.lead_in = self._lead; self._lead = None
        if self._tail_in is not None:
            self.child.tail_in = self._tail_in; self._tail_in = None
        if st.get("retreat_after"):                                      # drawer relay: a lift-out after this step
            self.child.retreat_after = max(float(getattr(self.child, "retreat_after", 0.0) or 0.0), float(st["retreat_after"]))
        self.children.append(self.child); self.k_child0 = self.k
        self.bounds.append(dict(step=i, primitive=st["primitive"], literal=st["literal"], start=self.k, finish=None, trans_end=None))

    def _next_index(self, i) -> int:
        """The step _start(i) runs: past the implicit preconditions that already hold (skip_if_holds; the same rule as _start).
        The hand-over checks below look at that step, not at steps[i]: a handed-over move given to a skipped Open would go on to
        a step that ignores it (2x In into one microwave / drawer, Open + In of one fixture)."""
        while i < len(self.steps) and self.steps[i].get("skip_if_holds") and self._literal_holds(i):
            i += 1
        return i

    def _lead_ok(self) -> bool:
        j = self._next_index(self.i + 1)
        if not (self.ctrl.lead_in and j < len(self.steps)):
            return False
        ok = getattr(get_primitive(self.steps[j]["primitive"])[0], "lead_in_ok", False)
        if ok == "release_lift":                                         # pick_and_drop: only after a release_lift
            ok = float(getattr(getattr(self.child, "ctrl", None), "release_lift", 0.0) or 0.0) > 0
        return bool(ok)

    def _handover(self):
        """The current step's still running free move (a Path from this step on) when it offers one and the next step takes it
        (skills/tail_in.py) and the step's literal holds; else None."""
        H = getattr(self.child, "handover", None)
        if not (self.ctrl.tail_in and H is not None and self.child.ready):
            return None
        j = self._next_index(self.i + 1)
        if not (j < len(self.steps) and self._takes_tail(j)):
            return None
        tail = H()
        return tail if (tail is not None and self._literal_holds(self.i)) else None

    def _free(self) -> bool:
        """The current pick step's dropped object is predicted free of the pads (finish_on_free)."""
        ra = getattr(self.child, "released_at", None)
        if ra is None:
            return False
        lag = getattr(self.child, "release_pred", None)
        if lag is None:
            lag = next((getattr(sk, "release_pred", None) for sk in getattr(self.child, "skills", []) or []
                        if getattr(sk, "release_pred", None) is not None), None)
        return lag is not None and int(getattr(self.child, "k", 0)) >= ra + float(lag) + self.ctrl.free_after   # child step counts

    def _next_stack(self) -> bool:
        """The next step carries a stack (pick_and_place with nested objects, LIBERO-90 N-64/65)."""
        j = self._next_index(self.i + 1)
        return j < len(self.steps) and bool(self.steps[j]["args"].get("nested"))

    def _takes_tail(self, j) -> bool:
        """Step j takes a handed-over move: its primitive does (tail_in_ok), or it carries a stack and its primitive supports that
        (nested_tail_in_ok: pick_and_place, LIBERO-90 N-64/65)."""
        cls = get_primitive(self.steps[j]["primitive"])[0]
        return bool(getattr(cls, "tail_in_ok", False)) or (self.ctrl.stack_tail and bool(self.steps[j]["args"].get("nested"))
                                                           and bool(getattr(cls, "nested_tail_in_ok", False)))

    def _next_open_close(self) -> bool:
        """The next step is an open_close that takes a handed-over levelling (level_tail)."""
        j = self._next_index(self.i + 1)
        return self.ctrl.level_tail and self._tail_ok() and self.steps[j]["primitive"] == "open_close"

    def _tail_ok(self) -> bool:
        j = self._next_index(self.i + 1)
        return self.ctrl.tail_in and j < len(self.steps) and self._takes_tail(j)

    def _literal_holds(self, i) -> bool:
        lit = self.steps[i]["literal"]
        if lit[0] == "Open" and self.steps[i].get("take_open") and getattr(self.ctrl, "drawer_take_open", 0.0) > 0:   # open-and-take:
            from ..primitives.open_close.articulation import find_joints   # open far enough to take the object out
            js = [j for j in find_joints(self.env, lit[1]) if j.kind == "slide"]
            if js and min((j.q - j.open_target) * j.open_sign for j in js) < self.ctrl.drawer_take_open:
                return False
        if lit[0] == "Open" and self.ctrl.reopen_past > 0 and self.steps[i].get("implicit") and lit[1] in self.ctrl.reopen_regions.split(","):
            from ..primitives.open_close.articulation import find_joints   # a drawer only just past its open threshold is opened
            js = [j for j in find_joints(self.env, lit[1]) if j.kind == "slide"]   # further first (reopen_past)
            thr = (self.ctrl.reopen_to or self.ctrl.reopen_past) if getattr(self, "_reopen_i", None) == i else self.ctrl.reopen_past
            if js and min((j.q - j.open_target) * j.open_sign for j in js) < thr:   # (once run, the step holds from reopen_to on)
                self._reopen_i = i
                return False
        if lit[0] in ("Open", "Close"):                                 # a region without joints (microwave heating region): its fixture
            so = (getattr(_env(self.env), "object_sites_dict", {}) or {}).get(lit[1])
            if so is not None and not list(so.joints):
                lit = [lit[0], so.parent_name]
        return bool(_env(self.env)._eval_predicate([lit[0].lower()] + list(lit[1:])))   # the env's predicate names are lower case

    def _retarget(self):
        """Clearance logging against the bodies other than the current step's manipulated one."""
        key = getattr(self.child, "tkey", None)
        if key is None or key == self.tkey:
            return
        self.tkey = key
        held = set(getattr(self.child, "touch_keys", None) or {key})       # a carried stack: its nested objects are held too
        self.g_other = [g for k, B in self.scene.bodies.items() if k not in held for g in B.geoms]
        self.other_keys = {k for k in self.scene.bodies if k not in held}
        self._tb = self.body_id(key)

    def _begin_transition(self, p, R):
        c = self.ctrl
        self.bounds[-1]["finish"] = self.k
        self.trans = dict(p0=p.copy(), R=R.copy(), k0=self.k, lift_from=None, lift=None, Rs=None,
                          retreat=max(c.retreat, float(getattr(self.child, "retreat_after", 0.0) or 0.0)))   # a step may ask for a lift-out
        self.tracker = Tracker(Gains(c.g_rot, c.rho_rot, c.kp, c.kr))

    def _tail_transition(self, tail, i):
        """Run a handed-over move (tail: a Path from this step on) as a transition, then start step i (see _start)."""
        c = self.ctrl
        self.bounds[-1]["tail_run"] = tail.T
        self.trans = dict(p0=tail.p[0].copy(), R=tail.R[0].copy(), k0=self.k, lift_from=self.k, lift=tail.p.copy(), Rs=list(tail.R),
                          retreat=0.0, next=i, settle=bool(tail.info.get("level")))
        self.tracker = Tracker(Gains(c.g_rot, c.rho_rot, c.kp, c.kr))

    def _tail(self, p, R):
        """A brake from the hand's position p at the finished step's reference velocity (its planned move still runs: G-04's
        pull past the open threshold): speed v0 (1 - minjerk(t / N)) down to rest in N steps (peak deceleration <= a_max,
        travel v0 N / 2); None when the reference is at rest. The planned rest of the move is not used: it runs below
        the hand (the finger rides on the bar) and further out (the next grasp would be planned from elsewhere)."""
        from ..common.paths import Path
        P = getattr(self.child, "path", None)
        j = getattr(self.child, "k", None)
        if P is None or j is None or j < 1 or j > P.T:
            return None
        return self._brake(p, R, P.p[j] - P.p[j - 1])

    def _brake(self, p, R, v0):
        """Path from p braking from velocity v0 (m/step) to rest (see _tail); None when v0 is ~0."""
        from ..common.paths import Path
        s0 = float(np.linalg.norm(v0))
        if s0 < 5e-4:
            return None
        N = max(3, int(np.ceil(1.875 * s0 / (self.ctrl.lead_in_tail_decel * self.prm.a_max))))
        u = np.arange(N + 1) / N
        g = u - (2.5 * u ** 4 - 3.0 * u ** 5 + u ** 6)                    # integral of 1 - minjerk(u)
        return Path(np.asarray(p, float) + np.outer(N * g, v0), np.repeat(np.asarray(R, float)[None], N + 1, 0), dict(T=N, v0_mm=round(1000 * s0, 1)))

    def _transition_action(self, p, R, gap):
        c = self.ctrl; t = self.trans; k = self.k
        oc_next = self._next_open_close()
        hold = getattr(self.child, "release_steps_tail_hint", None) if oc_next else None   # a step may shorten the hold before an
        touch = c.release_steps_touch >= 0 and getattr(getattr(self.child, "place", None), "mode", None) == "touch"
        hold = (c.release_steps_touch if touch else c.release_steps) if hold is None else int(hold)   # open_close that takes the levelling (LIBERO-90 only: open_close
        open_gap = c.open_gap_touch if touch and c.open_gap_touch > 0 else c.open_gap
        if c.zy_relay_open_gap > 0 and self.steps[self.i].get("relay") and self.steps[self.i]["primitive"] == "pick_and_place":
            open_gap = c.zy_relay_open_gap                                 # early start after a relay set-down
        pushed = c.cp_push_flow and getattr(self.child, "mode", None) == "push_drawer"   # close-push flow
        if pushed:                                                         # (and the step's own lift-out, retreat_after of the
            hold = 0                                                       # drawer relay's Close, which open_close's setup resets)
            if t["lift_from"] is None:
                t["retreat"] = max(t["retreat"], float(self.steps[self.i].get("retreat_after", 0.0) or 0.0))
        # after a gap / palm / over push, nothing released, N-24); a lead-in step may start the lift at the release (N-46 / N-22)
        at_release = (c.lead_in_at_release and t["retreat"] > 0 and bool(getattr(self.child, "lift_at_release", False))
                      and self._lead_ok())
        fr = float(getattr(c, "ps_final_rise", 0.0) or 0.0)             # final rise: the last step's withdrawal
        tilted = float(np.degrees(np.arccos(np.clip(-t["R"][2, 2], -1.0, 1.0)))) > c.level_tilt   # (a tilted hand still levels)
        if fr > 0.0 and t["lift_from"] is None and not tilted and self._next_index(self.i + 1) >= len(self.steps):
            v_r = float(getattr(self.child, "rise_v", 0.0) or 0.0)
            if v_r > 5e-4 or gap > open_gap or k - t["k0"] >= hold:
                from .platestill import final_rise
                L = final_rise(t["p0"], v_r, fr, float(c.ps_final_rise_v), float(self.prm.a_max))
                if L is not None:
                    t["lift_from"] = k; t["lift"] = L; t["ps_final"] = dict(v0_mm=round(1000 * v_r, 2), T=len(L) - 1)
                    self.bounds[-1]["ps_final_rise"] = dict(t["ps_final"], k=int(k))
        if t["lift_from"] is None and (gap > open_gap or k - t["k0"] >= hold or at_release):
            a_z = t["R"][:, 2]; tilt = float(np.arccos(np.clip(-a_z[2], -1.0, 1.0)))
            if np.degrees(tilt) > c.level_tilt and not (c.stack_keep_tilt and self._next_stack()) and not getattr(self.child, "mw_keep_tilt", False):   # (mw_keep_tilt: microwave carry)   # level the hand (see level_tilt;
                # not before a stack carry, whose grasp keeps the hand's tilt: stack_keep_tilt, LIBERO-90 N-64/65)
                ax = np.cross(a_z, [0.0, 0.0, -1.0]); ax /= np.linalg.norm(ax)
                handed = c.level_tail and self._tail_ok() and not getattr(self.child, "level_own", False)
                w = c.level_tail_w if (handed or getattr(self.child, "keep_lift", False)) else (c.level_stack_w if self._next_stack() else c.level_w)
                hint = getattr(self.child, "level_w_hint", None)        # a step may ask for its own levelling rate (LIBERO-90 only:
                if hint:                                                 # open_close after a palm / gap push, N-24)
                    w = float(hint)
                hint = getattr(self.child, "level_w_tail_hint", None)   # ... and its own rate when an open_close takes the levelling as
                if hint and handed and oc_next:                          # its tail (LIBERO-90 only: open_close tail_rot_direct, N-24)
                    w = float(hint)
                lift_v = getattr(self.child, "level_lift_hint", None)    # a step may ask for its own levelling move (LIBERO-90 only:
                lift_v = np.asarray(lift_v, float) if lift_v is not None else np.array([0.0, 0.0, c.level_rise])   # away from a cabinet)
                rise_T = float(np.linalg.norm(lift_v)) if getattr(self.child, "keep_lift", False) else c.level_rise   # (its own lift's
                T = max(int(np.ceil(1.875 * tilt / w)), mj_duration(rise_T, c.v_retreat, self.prm.a_max), 2)        # duration: wedge)
                u = mj(np.arange(T + 1) / T)
                t["lift_from"] = k; t["lift"] = t["p0"] + np.outer(u, lift_v)
                t["Rs"] = [rodrigues(ax * tilt * x) @ t["R"] for x in u]; t["level_deg"] = float(np.degrees(tilt))
                if handed:                                               # handed over: the next step runs the levelling
                    t["level_tail"] = Path(t["lift"].copy(), np.array(t["Rs"]), dict(level=True))
            else:
                if (t["retreat"] > c.retreat and float(getattr(getattr(self.child, "ctrl", None), "release_lift", 0.0) or 0.0) > 0
                        and not getattr(self.child, "keep_lift", False)    # (a wedge set-down keeps its own lift-out)
                        and not (k == t["k0"] and (gap > open_gap or float(getattr(self.child, "rise_v", 0.0) or 0.0) > 5e-4))):
                    t["retreat"] = c.retreat                             # lift-out without a running rise (touch set-down):
                                                                         # a lift from rest stops; the approach rises itself
                if t["retreat"] > 0 and self._lead_ok():                 # the next step's approach runs the lift-out itself
                    tail = self._tail(p, R) if (c.lead_in_tail and (gap > open_gap or pushed) and k == t["k0"]) else None
                    v_r = float(getattr(self.child, "rise_v", 0.0) or 0.0)
                    self._lead = (t["retreat"], c.v_retreat, self.prm.a_max) + ((tail, c.lead_in_tail_overlap) if tail is not None else ())
                    if tail is None and k == t["k0"] and v_r > 5e-4:    # the release rise still runs; the lift takes over its speed
                        self._lead = (t["retreat"], c.v_retreat, self.prm.a_max, None, 0.0, v_r)
                        p_h = getattr(self.child, "rise_p", None)          # turn_rise_ref: the lift from the rise's reference
                        if p_h is not None:
                            self._lead = self._lead + (np.asarray(p_h, float).copy(),)
                        t["handoff"] = True; t["lift_from"] = k; t["lift"] = t["p0"][None]; t["rise_v"] = v_r
                    t["lead_in"] = t["retreat"]; t["retreat"] = 0.0
                    if tail is not None:                                 # handed over: the next step starts in this step
                        t["handoff"] = True; t["lift_from"] = k; t["lift"] = t["p0"][None]; t["tail_T"] = tail.T
                if not t.get("handoff") and at_release:              # the next step starts at the next step, its lift
                    t["lift_from"] = k; t["lift"] = t["p0"][None]          # with the opening fingers
                elif not t.get("handoff"):
                    T = max(mj_duration(t["retreat"], c.v_retreat, self.prm.a_max), 2)
                    t["lift_from"] = k; t["lift"] = t["p0"] + np.outer(mj(np.arange(T + 1) / T), [0.0, 0.0, t["retreat"]])
        Rr = Rr1 = Rm = t["R"]
        if t["lift_from"] is None:
            pr = pr1 = t["p0"]
        else:
            j = min(k - t["lift_from"], len(t["lift"]) - 1); j1 = min(j + 1, len(t["lift"]) - 1); pr, pr1 = t["lift"][j], t["lift"][j1]
            if t["Rs"] is not None:
                Rr, Rr1, Rm = t["Rs"][j], t["Rs"][j1], t["Rs"][max(j - 1, 0)]
        t["R_now"] = Rr                                                  # logged reference orientation
        a = np.zeros(7)
        a[:6] = as_stored(self.tracker.action(pr, pr1, Rr, Rr1, Rm, p, R)); a[6] = -1.0
        done = t["lift_from"] is not None and k >= t["lift_from"] + len(t["lift"]) - 1
        if done and t["Rs"] is not None and t.get("settle", True):      # levelled: wait (at most level_settle steps) until the hand
            tilt_now = float(np.degrees(np.arccos(np.clip(-R[2, 2], -1.0, 1.0))))   # is really vertical before the next snapshot
            done = tilt_now < c.level_tol or k >= t["lift_from"] + len(t["lift"]) - 1 + c.level_settle
        return a, pr, done

    # ---- policy interface (the composer forwards to the current step) ------------------------
    def get_action(self, obs: dict) -> np.ndarray:
        sim = self.env.sim
        if not self.ready:
            self._setup_common(); self.setup(obs); self.ready = True; self._setup_logging()
        p, Rn = self._site()
        m, d = S._raw(sim)
        _, gap = S.pad_state(m, d)
        self.obs = obs
        if self.child is not None and self.trans is None:
            fp = getattr(self.child, "finish_phases", None)
            finished = (self.child.ready and self._literal_holds(self.i) and (fp is None or self.child.phase in fp)) or self.child.phase == "done"
            if not finished and self.ctrl.finish_on_free and self.child.ready and self.child.phase == "release":
                finished = self._free()
            tail = None if finished else self._handover()
            if tail is not None:                                         # handed over: the next step starts in this step
                self.bounds[-1].update(finish=self.k, trans_end=self.k, tail_in=tail.T)
                self._tail_in = tail; self._start(self.i + 1)
            elif finished:
                self._begin_transition(p, Rn)
                if (self.steps[self.i].get("take_open") and getattr(self.ctrl, "drawer_take_open", 0.0) > 0   # open-and-take:
                        and getattr(self, "_take_retry", 0) < int(getattr(self.ctrl, "drawer_take_retries", 0))  # a pull that ended
                        and not self._literal_holds(self.i)):                 # short (the hook slipped) is run once more
                    self._take_retry = getattr(self, "_take_retry", 0) + 1
                    self.trans["next"] = self.i; self.trans["take_next"] = self.i; self.bounds[-1]["take_retry"] = self._take_retry
        if self.trans is not None:
            a, pr, done = self._transition_action(p, Rn, gap)
            lt = self.trans.get("level_tail")
            if lt is not None:                                           # levelling handed over (level_tail): the next step starts now
                self.bounds[-1].update(trans_end=self.k, level_deg=round(self.trans["level_deg"], 1), level_tail=lt.T)
                nxt_ = self.trans.get("take_next", self.i + 1)              # (drawer_take_retries: the same step again)
                self.trans = None; self._tail_in = lt; self._start(nxt_)
                if self.child is not None:
                    a = self.child.get_action(obs); self._retarget()
                    last = self.child.log[-1]; pr = last.p_ref; Rr = Rn; self.phase = f"{self.i}:{self.child.phase}"
                else:
                    Rr = Rn; self.phase = f"{self.i}:transition" if self.trans is not None else "done"
                self._log(self.k, p, Rn, pr, Rr, a, gap, obs, d)
                self.k += 1
                return a
            Rr = self.trans.get("R_now", self.trans["R"]); self.phase = f"{self.i}:transition"
            if done and self.trans.get("level_deg") is not None:
                self.bounds[-1]["level_deg"] = round(self.trans["level_deg"], 1)
            if done:
                handoff = self.trans.get("handoff", False)
                if handoff:
                    self.bounds[-1]["handoff_tail"] = self.trans.get("tail_T", 0)
                nxt = self.trans.get("next", self.i + 1)
                self.bounds[-1]["trans_end"] = self.k; self.trans = None
                self._start(nxt)
                if handoff and self.child is not None:                   # the next step tracks the handed-over tail from this step
                    a = self.child.get_action(obs); last = self.child.log[-1]; pr = last.p_ref; Rr = Rn
                    self.phase = f"{self.i}:{self.child.phase}"
        elif self.child is not None:
            a = self.child.get_action(obs)
            self._retarget()
            last = self.child.log[-1]; pr = last.p_ref; Rr = Rn
            self.phase = f"{self.i}:{self.child.phase}"
        elif self.ctrl.cp_press and self._cp_press_ref(p, Rn, obs) is not None:   # close-push press: press a flat object flat
            pr, pr1, Rr_, Rr1, Rm = self._cp_ref
            if getattr(self, "_cp_tracker", None) is None:
                self._cp_tracker = Tracker(Gains(self.ctrl.g_rot, self.ctrl.rho_rot, self.ctrl.kp, self.ctrl.kr))
            a = np.zeros(7); a[:6] = as_stored(self._cp_tracker.action(pr, pr1, Rr_, Rr1, Rm, p, Rn)); a[6] = 1.0
            Rr = Rr_; self.phase = "done"
        else:
            a = np.zeros(7); a[6] = -1.0; pr = p; Rr = Rn; self.phase = "done"
        self._log(self.k, p, Rn, pr, Rr, a, gap, obs, d)
        self.k += 1
        return a

    def update(self, k, p, R, gap): ...
    def reference(self, k): ...
    def gripper(self, k, p, gap): ...

    def _cp_press_ref(self, p, Rn, obs):                                # close-push press (sequences/closepush_press.py)
        if getattr(self, "_cp_press", None) is None:
            from .closepush_press import PressFlat
            self._cp_press = PressFlat(self)
        self._cp_ref = self._cp_press.step(self.k, p, Rn, obs)
        return self._cp_ref

    # ---- record --------------------------------------------------------------------------
    def summary(self) -> dict:
        out = []
        for b, ch in zip(self.bounds, self.children):
            s = ch.summary() if (ch is not None and hasattr(ch, "summary")) else {}
            out.append(dict(b, summary=s))
        cp = getattr(self, "_cp_press", None)                              # close-push press
        return dict(steps_plan=self.steps, step_runs=out, **({"cp_press": cp.info} if cp is not None else {}))

    def upright_exempt(self) -> dict:
        """Union over the steps run so far (each step's own planned reorientations)."""
        out = {}
        for ch in self.children:
            if ch is not None and hasattr(ch, "upright_exempt"):
                out.update(ch.upright_exempt())
        return out

    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict:
        lits = []
        for i, st in enumerate(self.steps):
            try:
                lits.append([st["literal"], self._literal_holds(i)])
            except Exception:
                lits.append([st["literal"], None])
        out = dict(**self.summary(), steps=dict(done=done_step, interest=n_int, bounds=self.bounds), track_err_mm=dict(max=float("nan")))
        if getattr(self, "relay_info", None):                             # drawer relay
            out["drawer_relay"] = self.relay_info
        return out

    def log_arrays(self) -> dict:
        sc = self.scene
        return dict(bodies=np.array(list(sc.bodies)), body_lo=np.array([B.lo for B in sc.bodies.values()]), body_hi=np.array([B.hi for B in sc.bodies.values()]),
                    step_bounds=np.array([[b["start"], b["finish"] if b["finish"] is not None else -1, b["trans_end"] if b["trans_end"] is not None else -1] for b in self.bounds]),
                    tr_p=np.zeros((0, 3)))
