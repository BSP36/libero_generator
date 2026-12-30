"""open_close: open a drawer by its handle, close a drawer by pushing its front, close a hinged door by
pushing it along its arc (libero_goal G-01 "open the middle drawer", the Close literals of libero_10 L-04 /
L-10), open a hinged door by pressing its handle along the arc (LIBERO-90 N-36).

A chain of skills (skills/, docs/skills.md), planned here at the start (one path): approach_pose (motions.approach to
the pre-contact pose, posed-gripper clearance) -> pull_drawer / push_drawer / push_door (skills/articulate.py: the moves
into contact, then pull / push along the joint until the predicate's threshold + over_travel, then release_wait steps;
the oracle ends the episode when the goal holds). Phase labels: approach, contact, move, wait, done.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.params import PlanParams
from ...common.rotation import quat_xyzw_to_mat, rodrigues
from ...common.paths import slerp
from ...common.variation import Variation, scaled
from ...skills.approach_pose import ApproachPose
from ...skills.articulate import BY_MODE
from ...skills.base import SkillChain
from . import motions as M
from .articulation import door_handle, drawer_front, find_joints, joint_q, sweep_contacts, sweep_gap
from .params import CtrlParams


def _yawed(R0, fa0, target_axis):
    """R0 rotated about world z so that the finger axis fa0 becomes +-target_axis (smaller turn)."""
    a0 = np.arctan2(fa0[1], fa0[0]); a1 = np.arctan2(target_axis[1], target_axis[0])
    d = (a1 - a0 + np.pi / 2) % np.pi - np.pi / 2
    return rodrigues([0.0, 0.0, d]) @ R0, d


def _yawed_neutral(R0, fa0, target_axis, yaw_neutral):
    """_yawed, but of the two half-turn-equivalent finger axes the one whose hand yaw is nearer the wrist's
    neutral yaw (after another primitive the hand can be turned by 90 deg; the shorter turn then folds the arm
    against its joint limits while pushing the microwave door)."""
    if yaw_neutral is None:
        return _yawed(R0, fa0, target_axis)
    from ...common.rotation import wrap
    best = None
    for sgn in (1.0, -1.0):
        R, d = _yawed(R0, fa0, sgn * np.asarray(target_axis))
        if best is None or d != best[1]:
            off = abs(float(wrap(np.arctan2(R[1, 0], R[0, 0]) - yaw_neutral)))
            if best is None or off < best[2]:
                best = (R, d, off)
    for k in (np.pi, -np.pi):                                          # the other half-turn of the same axis
        R = rodrigues([0.0, 0.0, k]) @ best[0]
        off = abs(float(wrap(np.arctan2(R[1, 0], R[0, 0]) - yaw_neutral)))
        if off < best[2]:
            best = (R, best[1] + k, off)
    return best[0], best[1]


class OpenClosePolicy(SkillChain):
    name = "open_close"
    CHAIN = "approach_pose -> pull_drawer | push_drawer | push_door | open_door"
    tail_in_ok = True                       # a sequence may hand over the previous step's still running free move (skills/tail_in.py)

    def __init__(self, env, target: str, open: bool = True, prm: PlanParams = PlanParams(), ctrl: CtrlParams = CtrlParams(),
                 variation: Variation = Variation(), render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand")):
        self.target, self.open = target, open
        self.var = variation.draw()
        prm = replace(prm, axis_speed=ctrl.axis_speed, w_max=ctrl.w_max)        # this primitive's planning choices
        super().__init__(env, prm, ctrl, render, cameras)

    def _reset(self):
        super()._reset()
        self.joint = None; self.path = None; self.mode = None; self.k_contact = None; self.k_move = None
        self.q_log = []; self.grip = -1.0; self.info = {}; self.other_drift = 0.0; self._others = {}
        self.grip_from = 0; self.crossing = None; self.allowance = None; self._allow_log = []; self._allow_touch = {}; self._g_allowed = None

    def build(self) -> list:
        from ...common import robust
        rb = robust.grasp_offset(self.prm)
        if rb is not None and getattr(self.prm, "rb_scope", "all") != "pick":                                              # test only: robustness audit (PlanParams.rb_grasp): the
            from ...common.paths import Path                            # contact pose and the drive after it shifted / turned
            P, Rs = robust.shift_path(self.path.p, self.path.R, self.k_contact, self.prm.rb_lead, rb[0], rb[1])
            self.path = Path(P, Rs, self.path.info)
            self.approach = Path(P[:self.k_contact + 1], Rs[:self.k_contact + 1], self.approach.info)
        return [ApproachPose(self, self.approach, grip=self._grip),
                BY_MODE[self.mode](self, self.path, self.k_contact, self.k_move, self._grip, self.mode)]

    # ---- planning ------------------------------------------------------------------------
    def setup(self, obs):
        if getattr(self, "tail_in", None) is not None and not hasattr(self.env, "_real"):
            return self._setup_tail(obs)
        sim = self.env.sim; c = self.ctrl
        self.scene = S.snapshot(sim, finger_q=float(obs["robot0_gripper_qpos"][0]))
        joints = find_joints(self.env, self.target)
        self.joint = J = joints[0]
        self._others = self._other_joints(J)                               # the fixture's other joints must not move
        self.tkey = next(k for k, B in self.scene.bodies.items() if set(J.geoms) & set(B.geoms))
        self._kit_names = sorted(k[:-4] for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos"))
        if c.contact_allowance:                                            # LIBERO-90: the fixture's own goal motion overlaps an object
            self._sweep_allowance(J)
        prm = scaled(self.prm, self.var["speed"])
        if self.open and J.kind == "hinge" and c.door_open_a_max > 0:      # door open (LIBERO-90): gentler ramps for its approach
            prm = replace(prm, a_max=min(prm.a_max, c.door_open_a_max))
        p0 = self.scene.site_pos.copy(); R0 = quat_xyzw_to_mat(self.scene.site_quat)
        fa0 = self.scene.finger_axis[:2]
        if J.kind == "slide":
            F = drawer_front(self.env, J); self.front = F
            self.mode = ("pull_" + ("slot" if c.pull_mode == "auto" else c.pull_mode)) if self.open else "push_drawer"
            pre, contact, move = self._drawer_plan(F, J, p0, R0, fa0, prm)
            if self.open and c.pull_mode == "auto":                       # one open finger behind the bar, hand unturned, where
                clr, where = self._slot_clearance(J, R0, pre, contact, move)   # the hand fits (the top drawer); else the pitched hook
                self.info.update(slot_check=dict(clearance_mm=round(1000 * clr, 1), binding=where))
                turn = abs(np.degrees(_yawed(R0, fa0, F.out[:2])[1]))
                if c.slot_turn_hook and turn > c.wrist_turn_max:          # LIBERO-90 (N-24, after the bottom drawer's close the hand is
                    self.info.update(slot_turn_deg=round(turn, 1))         # turned 90 deg from the slot pull: the hook keeps that yaw)
                    clr = -1.0
                if clr < c.slot_margin:
                    self.mode = "pull_hook"
                    pre, contact, move = self._drawer_plan(F, J, p0, R0, fa0, prm)
            if self.open and c.sweep_slow:                                 # LIBERO-90: something stands in the drawer's way (N-07 bowl)
                gap_, who = sweep_gap(self.env, self.scene, J, F, abs(J.q - J.open_target))
                self.info.update(sweep=dict(room_mm=round(1000 * gap_, 1) if np.isfinite(gap_) else None, body=who))
                if gap_ < c.sweep_room:
                    self.crossing = dict(v=c.sweep_v, a=c.a_pull, past=c.sweep_past, dr=c.sweep_dr, pred=c.sweep_pred)
            self._allow_crossing(J)
        else:
            if self.open and c.mw_grasp_open:                              # microwave grasp-open option: pinch the handle bar
                from . import microwave as MW
                from ...skills import microwave as _mw_skills  # noqa: F401  (registers mode open_door_grasp)
                self.mode = "open_door_grasp"; self.finish_phases = ("wait",)
                pre, contact, move = MW.grasp_open_plan(self, J, p0, R0, fa0, prm)
            elif self.open:                                                # LIBERO-90 only (no four-suite task opens a door)
                self.mode = "open_door"
                pre, contact, move = self._door_open_plan(J, p0, R0, fa0, prm)
            else:
                self.mode = "push_door"
                pre, contact, move = self._door_plan(J, p0, R0, fa0, prm)
                self._allow_crossing(J)
        self.level_w_hint = (c.ray_level_w if c.ray_level_w > 0 and str(self.info.get("push", {}).get("yaw", "")).startswith(("palm", "gap", "over"))
                             else None)                                    # the sequence levels the hand after this step at this rate
        fast = bool(self.level_w_hint and c.tail_rot_direct > 0 and c.tail_rot_level_w > 0)   # LIBERO-90: when the next step is an
        self.level_w_tail_hint = c.tail_rot_level_w if fast else None     # open_close taking the levelling as its tail, its approach makes
        self.release_steps_tail_hint = 0 if fast else None                 # one turn of levelling and its own (tail_rot_direct): the
        # levelling's rate does not shape the hand's turn, so a shorter lift-off, and no hold (the push released nothing; composer)
        self.level_lift_hint = None                                        # ... and moves it away from the cabinet front meanwhile
        if c.ray_level_lift > 0 and str(self.info.get("push", {}).get("yaw", "")).startswith(("palm", "gap", "over")):
            o = self.front.out; self.level_lift_hint = tuple(c.ray_level_lift * (0.7071 * o + np.array([0.0, 0.0, 0.7071])))
        elif c.zy_bar_lift > 0 and self.mode == "push_drawer" and str(self.info.get("push", {}).get("yaw", "")) == "bar":   # zy_bar_lift: levelled bar push
            o = self.front.out; self.level_lift_hint = tuple(c.zy_bar_lift * (0.7071 * o + np.array([0.0, 0.0, 0.7071])))
        self.grip = 1.0 if self.mode in ("pull_hook", "pull_press", "push_drawer", "push_door", "open_door") else -1.0   # pinch / slot: open, then close
        self.retreat_after = 0.0                                           # a sequence's next step starts after a straight lift of this much:
        if self.mode == "pull_slot":                                       # the rear finger out of the slot, tips 10 mm over the drawer
            self.retreat_after = max(0.0, self.front.panel_hi + 0.010 - (float(move.p[-1][2]) + self.scene.tip_dz))   # front (G-04: else
            self.info.update(retreat_after=round(self.retreat_after, 3))  # the next approach drags the finger over its top edge)
        # approach with the posed gripper: the contact bodies (the moving body, and its fixture's front) are skipped
        parts = posed.part_points(S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim), closed=self.grip > 0)
        boxes = S.tables_as_support(S.split_large(self.scene, max_extent=0.0))
        obs_ = posed.obstacles(boxes)
        if self.mode == "pull_slot":                                       # the rear finger's base rests against the target drawer's
            keep = [i for i, k in enumerate(obs_[3]) if not (set(boxes.bodies[k].geoms) & set(J.geoms))]   # own front (as in the reference)
            obs_ = (obs_[0][keep], obs_[1][keep], obs_[2][keep], [obs_[3][i] for i in keep])
        prm_a = prm if c.v_approach <= 0 or self.mode not in c.blend_modes else replace(prm, v_max=min(prm.v_max, c.v_approach * prm.v_max / self.prm.v_max))
        if c.ray_v_approach > 0 and str(self.info.get("push", {}).get("yaw", "")).startswith(("palm", "gap", "over")):   # LIBERO-90 pushes
            prm_a = replace(prm_a, v_max=min(prm_a.v_max, c.ray_v_approach * prm.v_max / self.prm.v_max))
        w_a = dict(c.w_approach).get(self.mode) if c.w_approach else None   # a mode's own approach rotation speed (L-04 push: a ~100 deg
        if w_a:                                                            # wrist turn)
            prm_a = replace(prm_a, w_max=w_a)
        front_in = None
        if self.mode == "pull_slot" and c.slot_front_in > 0 and (getattr(self, "tail_in", None) is not None or
                                                                 posed.path_clearance(p0[None], R0[None], R0, parts, obs_, every=1)[0] < c.margin):
            # LIBERO-90 (N-24: an Open right after the Close of the drawer below, the hand at the cabinet front, or handed over from
            # the levelling after it; the four suites' slot pulls start at rest, clear, as a sequence's first step): the approach
            # with the full margin to a pose slot_front_in out from the slot pose, then straight in.
            front_in = (pre[0] + self.front.out * c.slot_front_in, pre[1])
            A = M.approach(p0, R0, front_in[0], front_in[1], prm_a, parts, obs_, c.margin, budget=c.approach_budget,
                           lift_hold=self._lift_hold(c), **self._lifts(c))
            inn = M.linear(front_in[0], pre[1], pre[0], pre[1], c.v_contact, prm.a_max)
            J2, jinfo = self._join_lift(A, [inn], parts, obs_, R0)
            self.approach = M.Path(J2.p, J2.R, dict(A.info, front_in=c.slot_front_in, front_in_T=inn.T, join=jinfo))
        else:
            self.approach = M.approach(p0, R0, pre[0], pre[1], prm_a, parts, obs_, c.slot_margin if self.mode == "pull_slot" else c.margin,
                                       budget=c.approach_budget, lift_hold=self._lift_hold(c), **self._lifts(c))
            if self.approach.info.get("lift") and c.lift_join:
                J2, jinfo = self._join_lift(self.approach, [], parts, obs_, R0)
                self.approach = M.Path(J2.p, J2.R, dict(self.approach.info, join=jinfo))
        if self.approach.info.get("lift"):                                 # open fingers until the hand is above what it just let go of
            self.grip_from = int(self.approach.info["lift_T"])
        self.contact = contact; self.move = move
        self.path = M.concat(self.approach, contact, move)
        self.k_contact = self.approach.T; self.k_move = self.approach.T + contact.T
        if self.mode in c.blend_modes:
            self._blend(J, R0, parts, boxes)
        self.info.update(approach=self.approach.info, contact_T=contact.T, move_T=move.T)
        super().setup(obs)                                                 # the skills run the planned path

    def _setup_tail(self, obs):
        """The previous step's free move (tail_in, a Path from this step on) is still running: plan from its end pose (on a
        posed copy of the state, skills/tail_in.py), then run the move with the planned path blended into it."""
        from ...skills.tail_in import join_tail, posed_view
        tail = self.tail_in; c = self.ctrl; real = self.env
        self.env, ik_err = posed_view(real, tail.p[-1], tail.R[-1])
        if tail.info.get("level"):                                         # a handed-over levelling (sequences level_tail, L-04)
            self.ctrl = replace(c, margin=max(c.margin, c.tail_approach_margin))
        try:
            self.setup(obs)
            hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)
            parts = posed.part_points(hand, closed=False)
            obs_ = posed.obstacles(S.tables_as_support(S.split_large(self.scene, max_extent=0.0)))
        finally:
            self.env = real; self.ctrl = c
        Rv = quat_xyzw_to_mat(self.scene.site_quat)
        J, s, k_grip, info = join_tail(tail, self.path, self.k_contact, Rv, parts, obs_, c.tail_margin, c.tail_tol, c.tail_overlaps)
        if c.tail_rot_direct > 0 and tail.info.get("level") and info.get("used"):
            J = self._tail_rot_direct(J, s + self.k_contact, Rv, parts, obs_, info)
        self.path = J; self.k_contact += s; self.k_move += s; self.grip_from = k_grip
        self.approach = M.Path(J.p[:self.k_contact + 1], J.R[:self.k_contact + 1], self.approach.info)
        self.info.update(tail_in=dict(info, ik_err=float(ik_err), start=int(s), grip_from=int(k_grip)))
        super().setup(obs)                                                 # the skills run the joined path

    def _tail_rot_direct(self, J, k_end, Rv, parts, obs_, info):
        """CtrlParams.tail_rot_direct: a handed-over levelling and the turn of the approach planned after it are replaced
        by one min-jerk turn from the joined path's start to the end of its turning (positions as joined), when that
        saves more than tail_rot_direct (rad) and the clearance keeps what the join kept."""
        from ...common.paths import Path, slerp
        from ...common.rotation import log_rot
        from ...common.timing import mj
        c = self.ctrl
        R = J.R
        ang = lambda A, B: float(np.linalg.norm(log_rot(A @ B.T)))
        k_rot = max([k for k in range(k_end + 1) if ang(R[k], R[k_end]) > 1e-4] + [0]) + 1   # the joined turn has ended here
        k_rot = min(k_rot, k_end)
        travel = sum(ang(R[k + 1], R[k]) for k in range(k_rot)); direct = ang(R[k_rot], R[0])
        rec = dict(k_rot=int(k_rot), travel_deg=round(float(np.degrees(travel)), 1), direct_deg=round(float(np.degrees(direct)), 1), used=False)
        self.info["tail_rot_direct"] = rec
        if k_rot < 2 or travel - direct < c.tail_rot_direct:
            return J
        Rn = R.copy(); Rn[:k_rot + 1] = slerp(R[0], R[k_rot], mj(np.arange(k_rot + 1) / k_rot))
        jc = info.get("j_clear") or 0; need = min(c.tail_margin, info.get("ref_mm", 1e9) / 1000.0) - c.tail_tol
        worst = np.inf
        for k in range(k_end + 1):
            new, _ = posed.path_clearance(J.p[k:k + 1], Rn[k:k + 1], Rv, parts, obs_)
            if k < jc:
                old, _ = posed.path_clearance(J.p[k:k + 1], R[k:k + 1], Rv, parts, obs_)
                req = min(old, c.tail_margin) - c.tail_tol
            else:
                req = need
            worst = min(worst, new - req)
            if new < req:
                rec.update(fail_step=int(k), clearance_mm=round(1000 * new, 1), need_mm=round(1000 * req, 1))
                return J
        rec.update(used=True, slack_mm=round(1000 * worst, 1))
        return Path(J.p, Rn, J.info)

    def _blend(self, J, R0, parts, boxes):
        """Join approach, contact moves and drive (common.paths.blend). Overlaps from blend_approach / blend_contact / blend_move,
        halved until the joined path up to the drive keeps min(margin, the chain's own clearance) - blend_tol to every box except
        the target drawer (the chain's contact moves already come close to the drawer above)."""
        c = self.ctrl
        merged = self.contact.info.get("merged")                           # push: contact + push as one straight move (collinear)
        if merged is not None:
            pieces = [self.approach, merged[0]]; fr = [c.blend_approach]
        else:
            pieces = [self.approach] + list(self.contact.info.get("pieces", [self.contact])) + [self.move]
            fr = [c.blend_approach] + [c.blend_contact] * (len(pieces) - 3) + [c.door_open_blend_move if self.mode == "open_door" else c.blend_move]
        ob = posed.obstacles(boxes)
        keep = [i for i, k in enumerate(ob[3]) if not (set(boxes.bodies[k].geoms) & set(J.geoms))]
        own = [i for i in range(len(ob[3])) if i not in keep]
        obt = (ob[0][own], ob[1][own], ob[2][own], [ob[3][i] for i in own])      # the target drawer alone
        ob = (ob[0][keep], ob[1][keep], ob[2][keep], [ob[3][i] for i in keep])
        kc = 0                                                             # LIBERO-90 (blend_closing_fingers): a push after the previous
        if c.blend_closing_fingers and self.grip > 0 and self.grip_from > 0:   # step's release closes its fingers from grip_from (the
            from ...common.gripper import steps_to_close                   # approach's lift); they must be closed before the joined path
            kc = int(self.grip_from + np.ceil(steps_to_close(c.blend_open_gap)))   # reaches the drawer
        pclr = lambda P, Rs, obs_: posed.path_clearance(P, Rs, R0, parts, obs_, every=1)

        skipped = []
        while c.blend_skip_start_touch > 0 and len(ob[3]):                 # LIBERO-90: what the hand touches at the start (just released)
            c0, w0 = pclr(self.path.p[:1], self.path.R[:1], ob)
            if not (c0 < c.blend_skip_start_touch):
                break
            who = S.owner(w0[2])
            if not self._free_body(who):                                   # only a loose object (free joint), never a fixture or drawer
                break
            skipped.append(who)
            keep = [i for i, k in enumerate(ob[3]) if S.owner(k) != who]
            ob = (ob[0][keep], ob[1][keep], ob[2][keep], [ob[3][i] for i in keep])
        n1 = (self.contact.info.get("pieces") or [self.contact])[0].T     # the chain's first contact move
        ka = self.approach.T; j_end = n1                                   # window checked: the start up to the first contact-move step where
        for j in range(n1 + 1):                                            # the chain itself comes within the margin (the hook then grazes the
            cj, _ = posed.path_clearance(self.path.p[ka + j:ka + j + 1], self.path.R[ka + j:ka + j + 1], R0, parts, ob, every=1)
            if cj < c.margin:                                              # cabinet above the bar); blending leaves the rest as planned
                j_end = max(0, j - 1); break
        ref, _ = pclr(self.path.p[:ka + j_end + 1], self.path.R[:ka + j_end + 1], ob)
        jt = n1                                                            # target drawer: up to the chain step where it comes within half of
        for j in range(n1 + 1):                                            # front_clear (the fingertips ~15 mm from the bar): the joined path must
            cj, _ = posed.path_clearance(self.path.p[ka + j:ka + j + 1], self.path.R[ka + j:ka + j + 1], R0, parts, obt, every=1)
            if cj < 0.5 * c.front_clear:                                   # not reach the drawer earlier (pushing while still descending
                jt = max(0, j - 1); break                                  # puts the hand onto the drawer's top)
        ref_t, _ = pclr(self.path.p[:ka + jt + 1], self.path.R[:ka + jt + 1], obt)
        need_t = min(c.margin, ref_t) - c.blend_tol
        need = min(c.margin, ref) - c.blend_tol
        tried = []
        if self.mode == "pull_slot":                                       # the hook: overlaps largest first (clearance guard only)
            o1 = sorted({int(round(sc * min(pieces[0].T, pieces[1].T))) for sc in (1.0, 0.75, 0.5, 0.25)}, reverse=True)   # approach ->
            # drop as well (the drop is short and slow)
            cands = [[a, b] for a in o1 for b in range(min(pieces[1].T, pieces[2].T), -1, -1)]
        else:
            cands = [[int(round(scale * f * min(a.T, b.T))) for f, a, b in zip(fr, pieces[:-1], pieces[1:])] for scale in (1.0, 0.5, 0.25)]
        for ov in cands:
            if not any(ov):
                break
            P, starts = M.blend(pieces, ov)
            km = starts[-1]; k1 = starts[1] + j_end; kt = starts[1] + jt
            if merged is not None:                                         # the drive starts where the merged move reaches the bar; the windows
                Q = pieces[1].p; dQ = np.linalg.norm(Q - Q[0], axis=1)     # end where it has travelled as far as the chain's contact move did
                km = starts[1] + int(np.argmax(dQ >= merged[1] - 1e-4))
                Cp = self.contact.p
                k1, kt = (min(km, starts[1] + int(np.argmax(dQ >= float(np.linalg.norm(Cp[min(j, self.contact.T)] - Cp[0])) - 1e-6)))
                          for j in (j_end, jt))
            clr, where = pclr(P.p[:k1 + 1], P.R[:k1 + 1], ob)
            clr_t, where_t = pclr(P.p[:kt + 1], P.R[:kt + 1], obt)
            kb = km if merged is not None else starts[min(2, len(starts) - 1)]   # the hand at the bar (push: contact; hook: over it)
            A = pieces[0]; rest = float(np.linalg.norm(A.p[-1] - A.p[min(kb, A.T)]))   # approach still to go then
            tried.append(dict(overlaps=ov, clearance_mm=round(1000 * clr, 1), binding=where, target_mm=round(1000 * clr_t, 1),
                              target_ref_mm=round(1000 * ref_t, 1), rest_mm=round(1000 * rest, 1)))
            if self.mode == "pull_slot":                                   # the slot hook: the finger lands on the bar's top and
                ok = clr >= need                                           # drags it (1 mm of play in the slot), so the
                tried[-1]["ok"] = bool(ok)                                 # drop and the pull may overlap fully: a U, no stop
            else:
                ok = clr >= need and clr_t >= need_t and rest <= c.blend_rest and kt >= kc
                tried[-1]["ok"] = bool(ok)
                if kc:
                    tried[-1]["at_drawer"] = int(kt)
            if ok:
                if self.mode in c.retime_modes and merged is not None:        # one speed law over the whole curve (door: the push speed)
                    v = float(np.linalg.norm(np.diff(merged[0].p, axis=0), axis=1).max())
                    P, (k_c, km) = M.retime(P, v, v * c.door_accel, keep=(starts[1], km)); starts = [0, k_c]
                    self.info.update(retime=dict(v_mm=round(1000 * v, 2), T=P.T))
                self.path = P; self.k_contact = starts[1]; self.k_move = km
                self.approach = M.Path(P.p[:starts[1] + 1], P.R[:starts[1] + 1], self.approach.info)
                break
        self.info.update(blend=dict(ref_clearance_mm=round(1000 * ref, 1), tried=tried, used=bool(tried) and tried[-1]["ok"],
                                    **({"skipped_start_touch": skipped} if skipped else {}), **({"fingers_closed_at": kc} if kc else {})))

    # ---- contact allowance (LIBERO-90; runtime/allowance.py) ---------------------------------------------------------------
    def _set_allowance(self, sim_bodies: list, reason: str, evidence: dict):
        from ...runtime.allowance import RULES_VERSION, oracle_name
        names = [oracle_name(b, self._kit_names) or b for b in sim_bodies]
        self.allowance = dict(rules=RULES_VERSION, bodies=names, sim_bodies=list(sim_bodies), reason=reason,
                              robot_contact=(reason == "push_blocked"), evidence=evidence)

    def _sweep_allowance(self, J):
        """fixture_sweep: the joint's travel from its current q to the predicate's threshold overlaps a free object
        (articulation.sweep_contacts; read-only). The record goes to self.info either way (allowance_check)."""
        c = self.ctrl
        q_to = J.open_target if self.open else J.close_target
        recs = sweep_contacts(self.env, J, q_to, carried=c.allow_carried)
        self.info.update(allowance_check=dict(sweep_to=round(float(q_to), 4), sweep_contacts=len(recs)))
        if recs:
            self._set_allowance([r["body"] for r in recs], "fixture_sweep",
                                dict(joint=J.name, q0=round(float(J.q), 4), q_to=round(float(q_to), 4), contacts=recs))

    def _allow_crossing(self, J):
        """With a fixture_sweep allowance the fixture's motion is time-warped closed-loop on the joint (skills/articulate.py): full
        speed until allow_lead before the first contact, then allow_v through the contact zone, braking to sweep_v at the threshold
        and stopping sweep_past beyond it (a drawer open keeps its sweep_slow numbers)."""
        a = self.allowance
        if a is None or a["reason"] != "fixture_sweep":
            return
        c = self.ctrl
        v = c.allow_v if J.kind == "slide" else c.allow_door_v
        if v <= 0:
            return
        scale = 1.0 if J.kind == "slide" else float(getattr(self, "_door_r", 0.2))   # joint units -> m at the push point
        rem = max(r["remaining"] for r in a["evidence"]["contacts"])
        cr = dict(self.crossing or dict(v=c.sweep_v, a=c.a_pull, past=c.sweep_past, dr=c.sweep_dr, pred=c.sweep_pred))
        if not self.open:                                                  # a close drives toward the close threshold
            cr.update(goal=J.close_target, sign=-J.open_sign, past=c.sweep_past / scale)
        cr.update(scale=scale, contact=rem + c.allow_lead / scale, v_contact=v)
        self.crossing = cr
        a["evidence"]["slow_from_remaining"] = round(float(cr["contact"]), 4)

    def _log(self, k, p, Rn, pr, Rr, a, gap, obs, d):
        super()._log(k, p, Rn, pr, Rr, a, gap, obs, d)
        if self.allowance is not None:
            self._allowance_log(k)

    def _allowance_log(self, k):
        """Privileged, read-only per-step record for the allowance verdict: gripper clearance to every other body except the allowed
        ones and to the allowed ones, and every body touching an allowed body (first step per toucher)."""
        import mujoco
        sim = self.env.sim; m, d = S._raw(sim)
        if self._g_allowed is None:
            keys = set(self.allowance["sim_bodies"])
            self._g_allowed = [g for kk, B in self.scene.bodies.items() if kk in keys for g in B.geoms]
            self._g_rest = [g for g in self.g_other if g not in set(self._g_allowed)]
        active = not np.isnan(self.log[-1].clearance)
        cx = S.min_clearance(sim, self.g_grip, self._g_rest) if active else np.nan
        ca = S.min_clearance(sim, self.g_grip, self._g_allowed) if active else np.nan
        ga = set(self._g_allowed)
        for con in d.contact[: d.ncon]:
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in ga) == (g2 in ga):
                continue
            other = g2 if g1 in ga else g1
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[other])) or str(other)
            self._allow_touch.setdefault(b, k)
        pose = []
        for b in self.allowance["sim_bodies"]:
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            pose.append((d.xpos[i].copy(), d.xmat[i].reshape(3, 3)[:, 2].copy()))
        self._allow_log.append((k, cx, ca, pose))

    def _allowance_fields(self, n_int: int) -> dict:
        if self.allowance is None:
            return {}
        rows = [r for r in self._allow_log if r[0] < n_int]
        cx = np.array([r[1] for r in rows], float); ca = np.array([r[2] for r in rows], float)
        nm = lambda x: (float(1000 * np.nanmin(x)) if len(x) and np.isfinite(x).any() else None)
        touch = {b: int(s) for b, s in self._allow_touch.items() if s < n_int}
        first = {}
        for b, s in touch.items():                                         # resting contacts present from the first step are not touches
            first.setdefault(s == (rows[0][0] if rows else 0), {})[b] = s
        rise, tilt, fin = {}, {}, {}
        for i, b in enumerate(self.allowance["bodies"]):                  # the allowed body's own pose (stays on its support, upright)
            if not rows:
                break
            p0, z0 = rows[0][3][i]
            dz = np.array([r[3][i][0][2] - p0[2] for r in rows])
            ang = np.array([np.degrees(np.arccos(np.clip(float(r[3][i][1] @ z0), -1.0, 1.0))) for r in rows])
            rise[b] = round(1000 * float(np.abs(dz).max()), 2); tilt[b] = round(float(ang.max()), 1)
            fin[b] = round(1000 * float(np.linalg.norm(rows[-1][3][i][0] - p0)), 2)
        meas = dict(min_clearance_other_mm=nm(cx), min_clearance_allowed_mm=nm(ca), touched_by=first.get(False, {}),
                    resting=sorted(first.get(True, {})), max_abs_dz_mm=rise, max_tilt_deg=tilt, final_disp_mm=fin)
        return dict(contact_allowance=dict(self.allowance, measured=meas))

    def _free_body(self, name: str) -> bool:
        """The body has a free joint (a loose object the robot may have just released)."""
        import mujoco
        m, _ = S._raw(self.env.sim)
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        return b >= 0 and m.body_jntnum[b] > 0 and int(m.jnt_type[m.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE)

    def _slot_clearance(self, J, R0, pre, contact, move):
        """Posed clearance of the slot pull's pre-contact pose (open fingers over the slot, the approach's end) to every
        box except the target drawer's own."""
        hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)
        parts = posed.part_points(hand, closed=False)                     # the approach's gripper and scene models (setup)
        split = S.tables_as_support(S.split_large(self.scene, max_extent=0.0)); obs_ = posed.obstacles(split)
        keep = [i for i, k in enumerate(obs_[3]) if not (set(split.bodies[k].geoms) & set(J.geoms))]
        obs_ = (obs_[0][keep], obs_[1][keep], obs_[2][keep], [obs_[3][i] for i in keep])
        return posed.path_clearance(pre[0][None], pre[1][None], R0, parts, obs_, every=1)

    def _other_joints(self, J):
        """{name: q} of the other joints of the same articulated fixture (neighbouring drawers / doors)."""
        import mujoco
        m, d = S._raw(self.env.sim)
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, J.body); root = m.body_rootid[b]
        out = {}
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if n != J.name and m.body_rootid[m.jnt_bodyid[j]] == root and m.jnt_type[j] in (2, 3):
                out[n] = float(d.qpos[m.jnt_qposadr[j]])
        return out

    def _lift_hold(self, c) -> int:
        """ray_lift_hold, or 0 with wn_hold_open when the pads are already open that far."""
        w = float(getattr(c, "wn_hold_open", 0.0) or 0.0)
        if w > 0.0 and float(self.scene.pad_gap) >= w:
            self.info["wn_hold_open"] = dict(gap_mm=round(1000 * float(self.scene.pad_gap), 1), hold=0)
            return 0
        return c.ray_lift_hold

    def _drawer_plan(self, F, J, p0, R0, fa0, prm):
        c = self.ctrl; out, side = F.out, F.bar_axis
        b_c = float(F.bar_centre @ side); tip_dz = abs(self.scene.tip_dz)
        if c.rc_stall_n > 0:                                               # turned cabinet: stall end of a push (skills/articulate.py)
            ang = float(np.degrees(np.arctan2(abs(out[1]), abs(out[0])))) % 90.0
            self.rc_rot = min(ang, 90.0 - ang) > c.rc_deg
        if c.rc_shift > 0:                                                 # bar contact (push or pull) toward the robot on a turned cabinet
            ang = float(np.degrees(np.arctan2(abs(out[1]), abs(out[0])))) % 90.0
            if min(ang, 90.0 - ang) > c.rc_deg:
                import mujoco
                m_, d_ = S._raw(self.env.sim)
                rb = mujoco.mj_name2id(m_, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")
                if rb >= 0:
                    sgn = 1.0 if float((d_.xpos[rb] - F.bar_centre)[:2] @ side[:2]) > 0 else -1.0
                    sh = min(c.rc_shift, max(0.0, 0.5 * F.post_gap - 0.015))
                    b_c += sgn * sh; self.info["rc_shift_mm"] = round(1000 * sgn * sh, 1)

        def at(s, z):
            return out * s + side * b_c + np.array([0.0, 0.0, z])
        move_dist = abs(J.q - (J.open_target if self.open else J.close_target)) + c.over_travel
        if c.rc_over > 0 and self.open:                                    # a pull on a turned cabinet goes further
            ang = float(np.degrees(np.arctan2(abs(out[1]), abs(out[0])))) % 90.0
            if min(ang, 90.0 - ang) > c.rc_deg:
                move_dist += c.rc_over; self.info["rc_over_mm"] = round(1000 * c.rc_over, 1)
        if self.mode == "pull_hook":
            return self._hook_plan(F, J, p0, R0, fa0, prm, at, move_dist)
        if self.mode == "pull_pinch":
            return self._pinch_plan(F, J, p0, R0, fa0, prm, at, move_dist)
        if self.mode == "pull_slot":
            Ry = self._wrist_yawed(R0, fa0, out[:2])
            gap = self.scene.pad_gap + 2 * max(0.0, S.Q_OPEN - self.scene.finger_q)
            rear = F.bar_back - 0.5 * (F.bar_back - F.face)
            site_s = rear + 0.5 * gap + 0.007                             # rear finger centred in the slot (pad 7 mm thick)
            w1 = at(site_s, F.bar_top + c.over_z - self.scene.tip_dz)
            w3 = at(site_s, F.bar_top - 0.006 - self.scene.pad_center_dz)
            if c.slot_tip_depth is not None:                               # the finger lands on the bar's top (1 mm of play in the slot,
                w3 = at(site_s, F.bar_top - c.slot_tip_depth - self.scene.tip_dz)   # the approach lags ~3 mm): aim the tips
                # this far below the top
            contact = M.linear(w1, Ry, w3, Ry, c.v_contact, prm.a_max)
            move = M.linear(w3, Ry, w3 + out * move_dist, Ry, c.v_pull, c.a_pull)
            return (w1, Ry), contact, move
        if self.mode == "pull_press":
            Ry, _ = _yawed(R0, fa0, side[:2])
            mid = 0.5 * (F.bar_front + F.bar_back)
            w1 = at(mid, F.bar_top + c.over_z + tip_dz)
            w3 = at(mid, F.bar_top - c.press_depth + tip_dz)
            contact = M.linear(w1, Ry, w3, Ry, c.v_contact, prm.a_max)
            move = M.linear(w3, Ry, w3 + out * move_dist, Ry, c.v_pull, c.a_pull)
            return (w1, Ry), contact, move
        return self._push_plan(F, J, p0, R0, fa0, prm, at, move_dist)

    def _push_plan(self, F, J, p0, R0, fa0, prm, at, move_dist):
        """Close a drawer: closed fingers, hand pitched so the fingertips lead; the fingertips' innermost points touch the
        bar's front face at mid height and push it in. The pitch is the first of push_pitches whose push keeps
        contact_margin_push from every box except the target drawer."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)
        fingers = [(n, q) for n, q in posed.part_points(hand, closed=True, spacing=0.002) if "finger" in n or "pad" in n]
        parts = posed.part_points(hand, closed=True, spacing=0.006)
        split = S.split_large(self.scene, max_extent=0.0); obs_ = posed.obstacles(split)
        keep = [i for i, k in enumerate(obs_[3]) if not (set(split.bodies[k].geoms) & set(J.geoms))]
        obs_c = (obs_[0][keep], obs_[1][keep], obs_[2][keep], [obs_[3][i] for i in keep])
        zc = 0.5 * (F.bar_top + F.bar_bottom)
        tried = []
        obt = (obs_[0][[i for i in range(len(obs_[3])) if i not in keep]], obs_[1][[i for i in range(len(obs_[3])) if i not in keep]],
               obs_[2][[i for i in range(len(obs_[3])) if i not in keep]], [obs_[3][i] for i in range(len(obs_[3])) if i not in keep])
        if c.push_palm == "all" or (c.push_palm == "top" and self._is_top_drawer(J)):   # LIBERO-90 top drawers (four suites: never)
            r = self._ray_push(self._palm_cands(F, R0, fa0), F, J, R0, prm, at, parts, obs_c, obt, tried)
            if r is not None:
                return r
        yaws = [(y, R0 if y == "keep" else (self._wrist_yawed(R0, fa0, side[:2]) if c.cp_wrist else _yawed(R0, fa0, side[:2])[0]))
                for y in c.push_yaws]                         # cp_wrist option
        cands = [(y, Ry, pitch) for y, Ry in yaws for pitch in c.push_pitches]
        for yname, Ry, pitch in cands:
            Rh = rodrigues(side * np.radians(pitch)) @ Ry
            if pitch and Rh[:, 2] @ (-out) < 0:
                Rh = rodrigues(side * -np.radians(pitch)) @ Ry
            pts = np.vstack([q for _, q in fingers]) @ (Rh @ R0.T).T
            band = pts[np.abs(pts[:, 2] - (pts[:, 2].min() + 0.006)) < 0.006]       # the fingertip region
            lead = band[int(np.argmin(band @ out))]                                   # innermost fingertip point

            def site_for(s_lead, z):
                return at(s_lead, z) - out * float(lead @ out) - np.array([0.0, 0.0, float(lead[2])])
            w1 = site_for(F.bar_front + c.front_clear, zc)
            w2 = site_for(F.bar_front + 0.001, zc)
            contact = M.linear(w1, Rh, w2, Rh, c.v_contact, prm.a_max)
            move = M.linear(w2, Rh, w2 - out * move_dist, Rh, c.v_pull, c.a_pull)
            contact.info["merged"] = (M.linear(w1, Rh, w2 - out * move_dist, Rh, c.v_pull, c.a_pull), float(np.linalg.norm(w2 - w1)))   # blended:
            clr, where = posed.path_clearance(np.vstack([contact.p, move.p]), np.concatenate([contact.R, move.R]), R0, parts, obs_c, every=1)
            tried.append(dict(yaw=yname, pitch=pitch, clearance_mm=round(1000 * clr, 1), binding=where, plan=((w1, Rh), contact, move)))
            if clr >= c.contact_margin_push:
                break
        if c.push_over and tried[-1]["clearance_mm"] < 1000 * c.contact_margin_push and self._in_front(F, J, tried):
            r = self._ray_push(self._over_cands(F, R0, fa0), F, J, R0, prm, at, parts, obs_c, obt, tried)
            if r is not None:
                return r
        failed = tried[-1]["clearance_mm"] < 1000 * c.contact_margin_push
        if failed and (c.push_side or c.contact_allowance):                # LIBERO-90: every push family failed
            r = self._side_push(F, J, R0, fa0, prm, at, move_dist, fingers, parts, obs_, keep, tried)
            if r is not None:
                return r
        best = tried[-1] if tried[-1]["clearance_mm"] >= 1000 * c.contact_margin_push else max(tried, key=lambda t: (t["clearance_mm"], -t["pitch"]))
        self.info.update(push=dict(tried=[{k: v for k, v in t.items() if k != "plan"} for t in tried], pitch=best["pitch"], yaw=best["yaw"]))
        return best["plan"]

    def _side_cands(self, F, J, R0, fa0, prm, at, move_dist, fingers, parts):
        """Pitched fingertip pushes (yaw 'bar' and 'out': finger axis along / across the bar, push_pitches) on the bar's front face at
        offsets along the bar (push_side_step, nearest the centre first; the fingertip band inside the bar's ends by 2 mm). Yields
        (name, offset, pitch, (pre, contact, move), path points, path rotations, pre-pose)."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        m, d = S._raw(self.env.sim)
        boxes = {g: S.geom_world_box(m, d, g) for g in J.geoms}
        bar = max(boxes, key=lambda g: float((boxes[g] @ out).max()))
        s_lo, s_hi = float((boxes[bar] @ side).min()), float((boxes[bar] @ side).max())
        b_c = float(F.bar_centre @ side); zc = 0.5 * (F.bar_top + F.bar_bottom)
        offs = np.arange(-(s_hi - s_lo), (s_hi - s_lo) + 1e-9, c.push_side_step)
        offs = sorted(offs, key=lambda o: (round(abs(o), 6), o))
        yaws = [("side_bar", _yawed(R0, fa0, side[:2])[0]), ("side_out", _yawed(R0, fa0, out[:2])[0])]
        for off in offs:
            for yname, Ry in yaws:
                for pitch in c.push_pitches:
                    if yname == "side_bar" and abs(off) < 1e-9:
                        continue                                           # the centred bar-yaw push (tried already)
                    Rh = rodrigues(side * np.radians(pitch)) @ Ry
                    if pitch and Rh[:, 2] @ (-out) < 0:
                        Rh = rodrigues(side * -np.radians(pitch)) @ Ry
                    pts = np.vstack([q for _, q in fingers]) @ (Rh @ R0.T).T
                    band = pts[np.abs(pts[:, 2] - (pts[:, 2].min() + 0.006)) < 0.006]
                    lead = band[int(np.argmin(band @ out))]
                    sb = band @ side
                    if b_c + off + sb.min() < s_lo + 0.002 or b_c + off + sb.max() > s_hi - 0.002:
                        continue

                    def site_for(s_lead, z):
                        return at(s_lead, z) + side * off - out * float(lead @ out) - np.array([0.0, 0.0, float(lead[2])])
                    w2 = site_for(F.bar_front + 0.001, zc)
                    move = M.linear(w2, Rh, w2 - out * move_dist, Rh, c.v_pull, c.a_pull)
                    for entry in ("front", "down"):                    # straight in from front_clear | down just before the bar (as
                        if entry == "front":                           # the gap family), then in
                            w1 = site_for(F.bar_front + c.front_clear, zc)
                            contact = M.linear(w1, Rh, w2, Rh, c.v_contact, prm.a_max)
                            contact.info["merged"] = (M.linear(w1, Rh, w2 - out * move_dist, Rh, c.v_pull, c.a_pull), float(np.linalg.norm(w2 - w1)))
                        else:
                            wd = w2 + out * c.gap_out; w1 = wd + np.array([0.0, 0.0, c.gap_rise])
                            contact = M.concat(M.linear(w1, Rh, wd, Rh, c.v_contact, prm.a_max), M.linear(wd, Rh, w2, Rh, c.v_contact, prm.a_max))
                        yield (yname + ("_down" if entry == "down" else ""), round(float(off), 4), pitch, ((w1, Rh), contact, move),
                               np.vstack([contact.p, move.p]), np.concatenate([contact.R, move.R]), w1, Rh)

    def _repitch_cands(self, F, J, R0, fa0, prm, at, move_dist, fingers):
        """push_blocked: the fingers (finger axis along the bar, pitch from allow_entry_pitches) go down just in front of
        the bar (gap_out, from gap_rise above), between the bar and the object; the push holds that pitch for
        allow_repitch_after, then turns to the push pitch. The innermost fingertip point stays on the bar's front face
        at mid height throughout. Yields as _side_cands."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        zc = 0.5 * (F.bar_top + F.bar_bottom)
        Ry = _yawed(R0, fa0, side[:2])[0]
        P0 = np.vstack([q for _, q in fingers])

        def pitched(pitch):
            Rh = rodrigues(side * np.radians(pitch)) @ Ry
            if pitch and Rh[:, 2] @ (-out) < 0:
                Rh = rodrigues(side * -np.radians(pitch)) @ Ry
            return Rh

        def lead(Rh):
            pts = P0 @ (Rh @ R0.T).T
            band = pts[np.abs(pts[:, 2] - (pts[:, 2].min() + 0.006)) < 0.006]
            return band[int(np.argmin(band @ out))]

        def site(Rh, s_lead):
            ld = lead(Rh)
            return at(s_lead, zc) - out * float(ld @ out) - np.array([0.0, 0.0, float(ld[2])])
        for pa in c.allow_entry_pitches:
            Ra = pitched(pa)
            w2 = site(Ra, F.bar_front + 0.001); wd = site(Ra, F.bar_front + c.gap_out); w1 = wd + np.array([0.0, 0.0, c.gap_rise])
            contact = M.concat(M.linear(w1, Ra, wd, Ra, c.v_contact, prm.a_max), M.linear(wd, Ra, w2, Ra, c.v_contact, prm.a_max))
            for pb in c.push_pitches:
                Rb = pitched(pb)
                for d1 in c.allow_repitch_after:
                    u = np.linspace(0.0, 1.0, 241)                     # the geometric path, retimed below on the site's own length
                    D2 = max(move_dist - d1, 1e-6)
                    # the turn follows a min-jerk shape over the rest of the push; the contact point is one fixed point of the hand
                    # (blended from the entry's to the push pitch's innermost fingertip point, both in the hand frame): a per-step
                    # innermost point jumps between fingertip corners
                    La = (Ra @ R0.T).T @ lead(Ra); Lb = (Rb @ R0.T).T @ lead(Rb)            # in R0's frame (the posed points' frame)
                    Rs, Pm = [], []
                    for x in u:
                        g = min(1.0, max(0.0, (x * move_dist - d1) / D2)); g = g * g * g * (10 - 15 * g + 6 * g * g)
                        R_ = slerp(Ra, Rb, g)[0] if g > 0 else Ra
                        ld = (R_ @ R0.T) @ ((1 - g) * La + g * Lb)
                        Rs.append(R_)
                        Pm.append(at(F.bar_front + 0.001 - x * move_dist, zc) - out * float(ld @ out) - np.array([0.0, 0.0, float(ld[2])]))
                    move, _k = M.retime(M.Path(np.stack(Pm), np.stack(Rs), {}), c.allow_repitch_v, c.a_pull)   # the turn swings the
                    move.info.update(repitch=(pa, pb, d1))                                     # site: one slower speed law on its path
                    yield ("repitch", 0.0, pb, ((w1, Ra), contact, move), np.vstack([contact.p, move.p]),
                           np.concatenate([contact.R, move.R]), w1, Ra)

    def _side_push(self, F, J, R0, fa0, prm, at, move_dist, fingers, parts, obs_, keep, tried):
        """After every push family failed: (1) push_side: a side push keeping contact_margin_push from every box except
        the target drawer and the approach margin at its pre-contact pose; (2) contact_allowance: when one free object
        stands within allow_push_gap in front of the bar (push_blocked), the first entry-then-repitch push
        (_repitch_cands) that keeps contact_margin_push from every other box."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        obs_c = (obs_[0][keep], obs_[1][keep], obs_[2][keep], [obs_[3][i] for i in keep])
        cands = list(self._side_cands(F, J, R0, fa0, prm, at, move_dist, fingers, parts)) if c.push_side else []
        n_side = 0; side_binds = {}; side_best = None; side_max = 0.0
        if c.push_side:
            for yname, off, pitch, plan, P, Rs, w1, Rh in cands:
                clr, where = posed.path_clearance(P, Rs, R0, parts, obs_c, every=1)
                n_side += 1; side_max = max(side_max, float(clr))
                if clr < c.contact_margin_push:
                    kb = str((where or [None, None, None])[2]).split("#")[0]
                    side_binds[kb] = side_binds.get(kb, 0) + 1
                    if side_best is None or clr > side_best[0]:
                        side_best = (round(1000 * clr, 1), yname, off, pitch, kb)
                    continue
                pre, w_ = posed.path_clearance(w1[None], Rh[None], R0, parts, obs_c, every=1)
                if pre < c.margin:
                    kb = "pre:" + str((w_ or [None, None, None])[2]).split("#")[0]
                    side_binds[kb] = side_binds.get(kb, 0) + 1
                if pre >= c.margin:
                    self.info.update(push=dict(tried=[{k: v for k, v in t.items() if k != "plan"} for t in tried], pitch=pitch, yaw=yname,
                                               side_off=off, side_tried=n_side, clearance_mm=round(1000 * clr, 1), pre_mm=round(1000 * pre, 1)))
                    return plan
        if not c.contact_allowance:
            return None
        self.info.update(side_push=dict(tried=n_side, binds=side_binds, best=side_best))
        # the planner's failure evidence: every centred pitched push of the bar binds on the same free object, and it is the only free
        # object any failed bar push (the gap entries, the side pushes) binds on (fixed bodies, e.g. the table under a low side push,
        # only rule those poses out; the 'over' family pushes the panel above the bar and is blocked by the cabinet frame)
        key = lambda t: str((t.get("binding") or [None, None, None])[2]).split("#")[0]
        centre = sorted({key(t) for t in tried if "z_low" not in t})
        loose = sorted({k for k in [key(t) for t in tried if t["yaw"] != "over"] + [k for k in side_binds if not k.startswith("pre:")]
                        if k in self.scene.bodies and self._free_body(k)})
        free_mm = max([t["clearance_mm"] for t in tried if t["yaw"] != "over"] + [1000 * side_max])
        self.info.update(allowance_check=dict(push_binds_centre=centre, push_binds_free=loose, best_bar_push_clearance_mm=round(free_mm, 1)))
        if len(centre) != 1 or loose != centre or free_mm > 0.0:         # some bar push clears every box (below the planner's margin):
            return None                                                    # feasible without contact, the planner's fallback stays
        bodies = centre
        X = bodies[0]
        from .articulation import _object_points
        m, d = S._raw(self.env.sim)
        Px = np.vstack([_object_points(m, d, g) for g in self.scene.bodies[X].geoms])
        sel = Px[(Px[:, 2] >= F.bar_bottom - 0.01) & (Px[:, 2] <= F.bar_top + 0.01)]
        gap = float((sel @ out).min() - F.bar_front) if len(sel) else np.inf
        self.info["allowance_check"].update(gap_mm=round(1000 * gap, 2))
        if not (-0.001 <= gap <= c.allow_push_gap):
            return None
        ix = [i for i, k in enumerate(obs_c[3]) if str(k).split("#")[0] == X]
        rest = [i for i in range(len(obs_c[3])) if i not in ix]
        obs_r = (obs_c[0][rest], obs_c[1][rest], obs_c[2][rest], [obs_c[3][i] for i in rest])
        pool = list(self._repitch_cands(F, J, R0, fa0, prm, at, move_dist, fingers))
        best = None
        for yname, off, pitch, plan, P, Rs, w1, Rh in pool:
            clr, _w = posed.path_clearance(P, Rs, R0, parts, obs_r, every=1)
            if clr < c.contact_margin_push:
                continue
            pre, _w = posed.path_clearance(w1[None], Rh[None], R0, parts, obs_c, every=1)   # the approach keeps its margin to the
            if pre < c.margin:                                                            # object too: only the move into the bar
                continue                                                                  # may touch it
            best = (yname, off, pitch, plan, clr, pre)
            break
        if best is None:
            return None
        yname, off, pitch, plan, clr, pre = best
        self._set_allowance([X], "push_blocked", dict(joint=J.name, gap_mm=round(1000 * gap, 2), finger_gap_mm=round(1000 * c.allow_push_gap, 1),
                                                      failed_poses=len(tried), bound_on=X, chosen=dict(yaw=yname, side_off=off, pitch=pitch,
                                                      clearance_other_mm=round(1000 * clr, 1), pre_mm=round(1000 * pre, 1),
                                                      repitch=list(plan[2].info.get("repitch", ())))))
        self.info.update(push=dict(tried=[{k: v for k, v in t.items() if k != "plan"} for t in tried], pitch=pitch, yaw=yname, side_off=off,
                                   allowance=X))
        return plan

    def _join_lift(self, A, more, parts, obs_, R0):
        """The lift from a blocked start, the rest of the approach and the moves in `more` joined without stops
        (common.paths.blend). Overlaps lift_join x the shorter piece, largest first, while the joined path keeps
        min(margin, the chain's own clearance there) - blend_tol to every other box."""
        c = self.ctrl
        kl = int(A.info.get("lift_T", 0))
        pieces = ([M.Path(A.p[:kl + 1], A.R[:kl + 1], {}), M.Path(A.p[kl:], A.R[kl:], {})] if kl > 0 else [A]) + list(more)
        chain = M.concat(*pieces)
        if len(pieces) < 2 or not c.lift_join:
            return chain, None
        k0 = kl if kl > 0 else 0
        ref, _ = posed.path_clearance(chain.p[k0:], chain.R[k0:], R0, parts, obs_, every=1)
        need = min(c.margin, ref) - c.blend_tol; tried = []
        for f in c.lift_join:
            ov = [int(round(f * min(a.T, b.T) * 0.5)) for a, b in zip(pieces[:-1], pieces[1:])]
            J, _st = M.blend(pieces, ov)
            clr, where = posed.path_clearance(J.p[k0:], J.R[k0:], R0, parts, obs_, every=1)
            tried.append(dict(overlaps=ov, clearance_mm=round(1000 * clr, 1), ok=bool(clr >= need)))
            if clr >= need:
                return M.Path(J.p, J.R, {}), dict(ref_mm=round(1000 * ref, 1), tried=tried)
        return chain, dict(ref_mm=round(1000 * ref, 1), tried=tried)

    def _wrist_yawed(self, R0, fa0, axis):
        """_yawed; a turn of more than wrist_turn_max (ambiguous: the other half-turn is about as long) goes the way that keeps the
        wrist joint nearer the middle of its range (N-24: after the bottom drawer's close the 90 deg turn to the slot pull would run
        joint 7 into its limit, 2.90 rad). The four suites' slot pulls start unturned."""
        Ry, d = _yawed(R0, fa0, axis)
        if abs(np.degrees(d)) <= self.ctrl.wrist_turn_max:
            return Ry
        try:
            q7 = joint_q(self.env, "robot0_joint7")
        except Exception:                                                  # noqa: BLE001  (no such joint: keep the shorter turn)
            return Ry
        d2 = d - np.sign(d) * np.pi                                        # world yaw +d turns joint 7 by about -d (hand pointing down)
        pick = d2 if abs(q7 - d2 - self.ctrl.wrist_mid) < abs(q7 - d - self.ctrl.wrist_mid) else d
        self.info.update(wrist_turn=dict(q7=round(q7, 3), d_deg=round(float(np.degrees(pick)), 1), other_deg=round(float(np.degrees(d if pick is d2 else d2)), 1)))
        return rodrigues([0.0, 0.0, pick]) @ R0

    def _lifts(self, c) -> dict:
        """Escape from a start within the approach margin (LIBERO-90 cases only; empty: the sharp L): after a palm / over
        push's object release, straight up; an Open right after a Close of the same fixture (N-24: the hand still pressed against the
        cabinet), up and away from the front, else straight up."""
        if str(self.info.get("push", {}).get("yaw", "")).startswith(("palm", "gap", "over")):
            return dict(lifts=c.ray_lifts)
        if self.open and self.joint.kind == "slide" and c.open_lifts:
            o = self.front.out
            return dict(lifts=c.open_lifts, lift_dirs=(tuple(0.7071 * (o + np.array([0.0, 0.0, 1.0]))), (0.0, 0.0, 1.0)))   # away first: straight
            # up the pitched hand stays caught under the front above (N-24)
        return {}

    def _is_top_drawer(self, J) -> bool:
        """The target is its fixture's highest drawer (every other slide of the fixture lower): above it only the cabinet's top."""
        import mujoco
        m, d = S._raw(self.env.sim)

        def top(b):                                                        # highest point of a body's collision boxes
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and S.is_collision(m, g)]
            return max(float(S.geom_world_box(m, d, g)[:, 2].max()) for g in gs) if gs else -np.inf
        z = top(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, J.body))
        lower = []
        for n in self._others:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                lower.append(top(int(m.jnt_bodyid[j])) < z - 0.02)
        self.info.update(top_drawer=bool(lower) and all(lower))
        return bool(lower) and all(lower)

    def _in_front(self, F, J, tried) -> bool:
        """Some push candidate was blocked by an object standing in front of the drawer front (outside the drawer: not an object the
        drawer carries, which moves with it, as L-04's bowl)."""
        for t in tried:
            k = str((t.get("binding") or [None, None, None])[2]).split("#")[0]      # split boxes are keyed body#i
            B = self.scene.bodies.get(k)
            if B is None or set(B.geoms) & set(J.geoms) or k.split("_main")[0] in J.body:
                continue
            if float(0.5 * (np.asarray(B.lo) + np.asarray(B.hi)) @ F.out) > F.bar_front and float(B.lo[2]) < F.panel_hi:
                return True
        return False

    def _palm_cands(self, F, R0, fa0):
        """Palm push poses: the hand vertical as it arrives, turned only to the nearer of finger axis along the push / along the bar;
        lowest point from just under the front's top down to 12 cm below its bottom (the hand's box then pushes, as in the reference)."""
        out, side = F.out, F.bar_axis
        yaws = sorted([("palm_out",) + _yawed(R0, fa0, out[:2]), ("palm_bar",) + _yawed(R0, fa0, side[:2])],
                      key=lambda y: abs(y[2]))
        zs = np.arange(F.panel_hi - 0.006, F.panel_lo - 0.12, -0.005)
        return [(name, Ry, 0.0, float(z), "front") for name, Ry, _ in yaws for z in zs]

    def _over_cands(self, F, R0, fa0):
        """An object stands in front of the bar: first the fingers lowered into the gap between the object and the bar (reference
        N-23: down behind the bowl, then the push; nearly vertical, so the hand stays over the object), then pitched pushes with
        the fingertips on the front panel above the bar."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        Ry, _ = _yawed(R0, fa0, side[:2])
        out_c = []
        zg = np.arange(F.bar_top - 0.006, F.bar_bottom - 0.001, -0.004)
        for pitch in c.gap_pitches:
            Rh = rodrigues(side * np.radians(pitch)) @ Ry
            if pitch and Rh[:, 2] @ (-out) < 0:
                Rh = rodrigues(side * -np.radians(pitch)) @ Ry
            out_c += [("gap", Rh, pitch, float(z), "down") for z in zg]
        zs = np.arange(F.panel_hi - 0.006, F.bar_top + 0.003, -0.004)
        for pitch in c.push_pitches:
            Rh = rodrigues(side * np.radians(pitch)) @ Ry
            if pitch and Rh[:, 2] @ (-out) < 0:
                Rh = rodrigues(side * -np.radians(pitch)) @ Ry
            out_c += [("over", Rh, pitch, float(z), "front") for z in zs]
        return out_c

    def _ray_push(self, cands, F, J, R0, prm, at, parts, obs_c, obt, tried):
        """Push poses found by moving the posed gripper along the push direction until it meets the target drawer.
        cands: (name, hand orientation, pitch, lowest gripper point z). The first whose contact lies on the front, whose
        push keeps contact_margin_push and whose pre-contact pose keeps the approach margin wins; None when none does
        (the candidates stay in `tried`)."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        allp = np.vstack([q for _, q in parts])
        move_dist = abs(J.q - J.close_target) + c.push_ray_over
        skipped = 0
        for name, Rh, pitch, z_low, entry in cands:
            off = allp @ (Rh @ R0.T).T
            far = at(F.bar_front + 0.20, z_low - float(off[:, 2].min()))
            t, ib, hit = M.ray_hit(far + off, obt, -out)
            if hit is None or not (F.panel_lo - 1e-3 <= hit[2] <= F.panel_hi + 1e-3) or float(hit @ out) < F.face - 0.002:
                skipped += 1
                continue
            graze = c.cp_graze
            if c.rc_graze > 0:                                             # turned cabinet -> wider band
                ang = float(np.degrees(np.arctan2(abs(out[1]), abs(out[0])))) % 90.0
                if min(ang, 90.0 - ang) > c.rc_deg:
                    graze = max(graze, c.rc_graze); self.info["rc_graze"] = graze
            if graze > 0:                                                  # cp_graze: an ambiguous (grazing) contact
                from .closepush import grazing
                gz = grazing(M.ray_hit, far + off, obt, -out, t, graze, c.cp_graze_tol)
                if gz is not None:
                    self.info.setdefault("cp_grazed", []).append(dict(yaw=name, z_low=round(z_low, 4), **gz)); skipped += 1
                    continue
            w2 = far - out * (t - 0.001)
            if entry == "down":                                            # down into the gap just in front of the contact, then in
                w1 = w2 + out * c.gap_out + np.array([0.0, 0.0, c.gap_rise]); wd = w2 + out * c.gap_out
                contact = M.concat(M.linear(w1, Rh, wd, Rh, c.v_contact, prm.a_max), M.linear(wd, Rh, w2, Rh, c.v_contact, prm.a_max))
            else:
                w1 = w2 + out * c.front_clear
                contact = M.linear(w1, Rh, w2, Rh, c.v_contact, prm.a_max)
            pre, _w = posed.path_clearance(w1[None], Rh[None], R0, parts, obs_c, every=1)
            move = M.linear(w2, Rh, w2 - out * move_dist, Rh, c.v_pull, c.a_pull)
            if entry != "down":                                            # collinear: contact + push as one straight move (blend)
                mv = (M.touch_line(w1, w2, w2 - out * move_dist, Rh, c.ray_v_touch, c.v_pull, c.a_pull) if c.ray_v_touch > 0
                      else M.linear(w1, Rh, w2 - out * move_dist, Rh, c.v_pull, c.a_pull))
                contact.info["merged"] = (mv, float(np.linalg.norm(w2 - w1)))
            clr, where = posed.path_clearance(np.vstack([contact.p, move.p]), np.concatenate([contact.R, move.R]), R0, parts, obs_c, every=1)
            tried.append(dict(yaw=name, pitch=pitch, z_low=round(z_low, 4), clearance_mm=round(1000 * clr, 1), pre_mm=round(1000 * pre, 1),
                              binding=where, hit=obt[3][ib], plan=((w1, Rh), contact, move)))
            if clr >= c.contact_margin_push and pre >= c.margin:
                self.info.update(push=dict(tried=[{k: v for k, v in x.items() if k != "plan"} for x in tried], pitch=pitch, yaw=name,
                                           z_low=round(z_low, 4), skipped=skipped))
                return tried[-1]["plan"]
        self.info.update(ray_push_skipped=self.info.get("ray_push_skipped", 0) + skipped)
        return None

    def _hook_plan(self, F, J, p0, R0, fa0, prm, at, move_dist):
        """Closed fingers, hand pitched toward the cabinet; the part of the fingertips that goes below the bar top is
        centred in the slot between the bar and the drawer front. The pitch is the smallest of pitch_choices whose
        contact moves keep contact_margin from every box except the target drawer and whose inserted tip leaves
        slot_play on both sides."""
        c = self.ctrl; out, side = F.out, F.bar_axis
        Ry, _ = _yawed(R0, fa0, side[:2])
        hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)   # hand and fingers from their meshes
        fingers = [(n, q) for n, q in posed.part_points(hand, closed=True, spacing=0.002) if "finger" in n or "pad" in n]
        parts = posed.part_points(hand, closed=True, spacing=0.006)
        split = S.split_large(self.scene, max_extent=0.0)
        obs_ = posed.obstacles(split)
        # every box except the drawer's own (the fingertip goes into its slot)
        keep = [i for i, k in enumerate(obs_[3]) if not (set(split.bodies[k].geoms) & set(J.geoms))]
        obs_c = (obs_[0][keep], obs_[1][keep], obs_[2][keep], [obs_[3][i] for i in keep])
        slot = float(F.bar_back - F.face)
        if c.oc_hook_wrist:                                                # oc_hook_wrist: the half-turn within the wrist's range
            return self._hook_wrist(F, J, R0, Ry, side, out, at, move_dist, prm, fingers, parts, obs_c, slot)
        tried = []
        for pitch in c.pitch_choices:
            Rh = rodrigues(side * np.radians(pitch)) @ Ry
            if Rh[:, 2] @ (-out) < 0:
                Rh = rodrigues(side * -np.radians(pitch)) @ Ry
            pts = np.vstack([q for _, q in fingers]) @ (Rh @ R0.T).T
            z_low = float(pts[:, 2].min()); ins = pts[pts[:, 2] < z_low + c.hook_depth]
            o_lo, o_hi = float((ins @ out).min()), float((ins @ out).max())
            play = 0.5 * (slot - (o_hi - o_lo))

            def site_for(s_low, z_tip):                                 # site whose lowest fingertip point is at (s_low, z_tip)
                return at(s_low, z_tip) - out * float(pts[int(np.argmin(pts[:, 2]))] @ out) - np.array([0.0, 0.0, z_low])
            # edge hook: the lowest fingertip point just behind the bar's back edge, pressed below the bar top; the
            # tip's thick part rests on the edge (a full insertion does not fit: the closed fingers are 18 mm thick,
            # the slot 16 mm), the pull drags the bar by the pressed edge contact
            s_tip = F.bar_back - c.edge_behind
            w1 = site_for(F.bar_front + c.front_clear, F.bar_top + c.over_z)
            w2 = site_for(s_tip, F.bar_top + c.over_z)
            w3 = site_for(s_tip, F.bar_top - c.hook_depth)
            pieces = [M.linear(w1, Rh, w2, Rh, c.v_contact, prm.a_max), M.linear(w2, Rh, w3, Rh, c.v_contact * 0.6, prm.a_max)]
            contact = M.concat(*pieces); contact.info["pieces"] = pieces
            move = M.linear(w3, Rh, w3 + out * move_dist + np.array([0.0, 0.0, c.pull_dz]), Rh, c.v_pull, c.a_pull)
            clr, where = posed.path_clearance(np.vstack([contact.p, move.p]), np.concatenate([contact.R, move.R]), R0, parts, obs_c, every=1)
            tried.append(dict(pitch=pitch, play_mm=round(1000 * play, 1), clearance_mm=round(1000 * clr, 1), binding=where))
            if play >= c.slot_play and clr >= c.contact_margin:
                break
        self.info.update(hook=dict(slot_mm=round(1000 * slot, 1), tried=tried, pitch=pitch))
        return (w1, Rh), contact, move

    def _hook_pitch(self, Ry, side, out, at, move_dist, prm, fingers, parts, obs_c, slot, R0, F):
        """One hook plan for the hand yaw Ry: _hook_plan's pitch loop (the same arithmetic)."""
        c = self.ctrl; tried = []
        for pitch in c.pitch_choices:
            Rh = rodrigues(side * np.radians(pitch)) @ Ry
            if Rh[:, 2] @ (-out) < 0:
                Rh = rodrigues(side * -np.radians(pitch)) @ Ry
            pts = np.vstack([q for _, q in fingers]) @ (Rh @ R0.T).T
            z_low = float(pts[:, 2].min()); ins = pts[pts[:, 2] < z_low + c.hook_depth]
            o_lo, o_hi = float((ins @ out).min()), float((ins @ out).max())
            play = 0.5 * (slot - (o_hi - o_lo))

            def site_for(s_low, z_tip):
                return at(s_low, z_tip) - out * float(pts[int(np.argmin(pts[:, 2]))] @ out) - np.array([0.0, 0.0, z_low])
            s_tip = F.bar_back - c.edge_behind
            w1 = site_for(F.bar_front + c.front_clear, F.bar_top + c.over_z)
            w2 = site_for(s_tip, F.bar_top + c.over_z)
            w3 = site_for(s_tip, F.bar_top - c.hook_depth)
            pieces = [M.linear(w1, Rh, w2, Rh, c.v_contact, prm.a_max), M.linear(w2, Rh, w3, Rh, c.v_contact * 0.6, prm.a_max)]
            contact = M.concat(*pieces); contact.info["pieces"] = pieces
            move = M.linear(w3, Rh, w3 + out * move_dist + np.array([0.0, 0.0, c.pull_dz]), Rh, c.v_pull, c.a_pull)
            clr, where = posed.path_clearance(np.vstack([contact.p, move.p]), np.concatenate([contact.R, move.R]), R0, parts, obs_c, every=1)
            tried.append(dict(pitch=pitch, play_mm=round(1000 * play, 1), clearance_mm=round(1000 * clr, 1), binding=where))
            if play >= c.slot_play and clr >= c.contact_margin:
                break
        return (w1, Rh), contact, move, tried, pitch

    def _hook_wrist(self, F, J, R0, Ry, side, out, at, move_dist, prm, fingers, parts, obs_c, slot):
        """Option oc_hook_wrist (primitives/open_close/hookwrist.py): the hook plan for both half-turns of the hand's
        yaw; the default one unless its estimated joint-7 margin along the plan is below oc_wrist_margin and the other's is larger."""
        from .hookwrist import arm_margin
        c = self.ctrl; plans = []
        for k, Rc in enumerate((Ry, rodrigues([0.0, 0.0, np.pi]) @ Ry)):
            pre, contact, move, tried, pitch = self._hook_pitch(Rc, side, out, at, move_dist, prm, fingers, parts, obs_c, slot, R0, F)
            mg = arm_margin(self.env, [pre, (contact.p[-1], contact.R[-1]), (move.p[move.T // 2], move.R[move.T // 2]), (move.p[-1], move.R[-1])])
            plans.append((pre, contact, move, tried, pitch, mg))
        pick = 1 if (plans[0][5]["m7"] < c.oc_wrist_margin and plans[1][5]["m7"] > plans[0][5]["m7"]) else 0
        pre, contact, move, tried, pitch, _ = plans[pick]
        self.info.update(hook=dict(slot_mm=round(1000 * slot, 1), tried=tried, pitch=pitch),
                         hook_wrist=dict(pick=pick, default=plans[0][5], other=plans[1][5]))
        return pre, contact, move

    def _pinch_plan(self, F, J, p0, R0, fa0, prm, at, move_dist):
        """Hand horizontal, pointing into the cabinet (approach axis -out), finger axis vertical: the pads close
        on the bar's top and bottom faces from the front, so the hand stays in front of every handle."""
        c = self.ctrl; out = F.out
        f_loc = R0.T @ np.r_[fa0, 0.0]                                   # finger axis in the site frame
        a_w = -out                                                       # approach axis (site z) into the cabinet
        best = None
        for fz in (1.0, -1.0):
            f_w = np.array([0.0, 0.0, fz])
            # site frame: column 2 = a_w; the local finger axis maps to f_w; the third axis completes it
            A = np.stack([a_w, f_w, np.cross(a_w, f_w)], 1)              # world images
            loc = np.stack([np.array([0.0, 0.0, 1.0]), f_loc, np.cross([0.0, 0.0, 1.0], f_loc)], 1)
            Rt = A @ np.linalg.inv(loc)
            ang = float(np.linalg.norm(__import__("libero_generator.common.rotation", fromlist=["log_rot"]).log_rot(Rt @ R0.T)))
            if best is None or ang < best[0]:
                best = (ang, Rt)
        Rp = best[1]
        zc = 0.5 * (F.bar_top + F.bar_bottom)
        s_mid = 0.5 * (F.bar_front + F.bar_back)
        pad = self.scene.pad_center_dz                                   # pads this far beyond the site along the approach axis
        w3 = at(s_mid + pad, zc)                                         # pad centres over the middle of the bar's depth
        tip_reach = abs(self.scene.tip_dz)
        w1 = at(F.bar_front + c.front_clear + tip_reach, zc)
        contact = M.linear(w1, Rp, w3, Rp, c.v_contact, prm.a_max)
        hold = M.Path(np.repeat(w3[None], c.pinch_hold + 1, 0), np.repeat(Rp[None], c.pinch_hold + 1, 0), {})
        move = M.linear(w3, Rp, w3 + out * move_dist, Rp, c.v_pull, c.a_pull)
        self.info.update(pinch=dict(rot_deg=float(np.degrees(best[0]))))
        return (w1, Rp), M.concat(contact, hold), move

    def _door_plan(self, J, p0, R0, fa0, prm):
        """Push the door's outer face at door_frac of its width along the closing arc."""
        c = self.ctrl; m, d = S._raw(self.env.sim)
        cor = np.vstack([S.geom_world_box(m, d, g) for g in J.geoms])
        a = J.anchor; ax = J.axis / np.linalg.norm(J.axis)
        close_sign = -J.open_sign                                          # closing direction of q
        # door plane: the geom points' horizontal spread from the hinge; the free edge is the farthest point
        rel = cor[:, :2] - a[:2]; far = rel[int(np.argmax(np.linalg.norm(rel, axis=1)))]
        width = float(np.linalg.norm(far)); radial = np.r_[far / width, 0.0]
        tang = np.cross(ax * close_sign, radial)                          # motion direction of door points when closing
        zc = 0.5 * (cor[:, 2].min() + cor[:, 2].max())
        thick = float(np.ptp(cor[:, :2] @ tang[:2]))                       # door thickness along the push
        half = max(q.ew for q in self.scene.gripper if q.finger)
        r = c.door_frac * width
        # the face to push is the one behind the motion: centre line offset by -tang * (thickness/2)
        mid = a[:2] + radial[:2] * r; cen = float(np.mean(cor[:, :2] @ tang[:2]))
        face = mid + tang[:2] * (cen - float(mid @ tang[:2]) - 0.5 * thick)
        if c.door_yaw == "keep":                                           # the hand as it arrives, pushing with whichever side faces the
            Ry = R0                                                        # door (no wrist turn for the push)
            hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)
            pts = np.vstack([q for _, q in posed.part_points(hand, closed=True, spacing=0.004)])
            half = float((pts[:, :2] @ tang[:2]).max())                     # the leading side's distance from the site along the push
        else:
            Ry, _ = _yawed_neutral(R0, fa0, radial[:2], getattr(self.prm, "yaw_neutral", None))
        self.info.update(door=dict(yaw=c.door_yaw, lead_mm=round(1000 * half, 1)))
        contact_p = np.r_[face - tang[:2] * (half + 0.002), zc - self.scene.pad_center_dz]
        w1 = contact_p - tang * c.door_front_clear
        contact = M.linear(w1, Ry, contact_p, Ry, c.v_contact, prm.a_max)
        dtheta = close_sign * (abs(J.q - J.close_target) + c.over_travel)
        move = M.arc(contact_p, Ry, a, ax, dtheta, c.w_door, c.w_door * c.door_accel)
        r_c = float(np.linalg.norm((contact_p - a)[:2])); self._door_r = r_c   # blended: the move to the door and the push as one curve at the
        merged = M.line_arc(w1, contact_p, Ry, a, ax, dtheta, c.w_door * r_c, c.w_door * c.door_accel * r_c)   # push speed (w_door * r)
        contact.info["merged"] = (merged, float(np.linalg.norm(contact_p - w1)))
        return (w1, Ry), contact, move

    def _door_open_plan(self, J, p0, R0, fa0, prm):
        """Open a hinged door with a handle on its outer face. The hand points down with closed fingers, its box just
        above the door's top, the fingers on the handle's face toward the free edge; the push presses the handle toward
        the hinge. The hand follows the door along the opening arc (motions.follow): its yaw turns by
        door_open_yaw_follow of the door's angle, and from door_open_tilt_from of the arc on the hand tilts, rising
        door_open_tilt_rise."""
        import mujoco
        c = self.ctrl
        H = door_handle(self.env, J); self.door = H
        rad, tg = H.radial, H.tang_open
        psi = np.radians(c.door_open_finger_deg)                           # finger axis: along the door (0) .. across it (90 deg)
        Ry, _ = _yawed_neutral(R0, fa0, (np.cos(psi) * rad + np.sin(psi) * tg)[:2], getattr(self.prm, "yaw_neutral", None))
        hand = S.refine_fingers(S.refine_hand(self.scene, self.env.sim), self.env.sim)
        pp = [(n, q @ (Ry @ R0.T).T) for n, q in posed.part_points(hand, closed=True, spacing=0.004)]
        pts = np.vstack([q for _, q in pp])
        box = np.vstack([q for n, q in pp if "finger" not in n and "pad" not in n])
        z_site = H.panel_z[1] + c.door_open_zclear - float(box[:, 2].min())   # the hand box door_open_zclear over the door's top
        band = pts[(pts[:, 2] + z_site >= H.handle_z[0]) & (pts[:, 2] + z_site <= H.handle_z[1])]   # finger points at the handle's height
        lead = float((band @ rad).min())                                   # their face toward the hinge
        a = H.anchor
        s_r = H.handle_edge - c.door_open_press - lead                     # site radial / tangential coordinates
        zb = pts[(pts[:, 2] + z_site <= H.panel_z[1] + 0.5 * c.door_open_zclear)]   # every part lower than the door's top stays outside
        s_t = H.panel_out + c.door_open_tclear - float((zb @ tg).min())    # its front plane by door_open_tclear; the band centred on the
        s_t = max(s_t, 0.5 * (H.handle_t[0] + H.handle_t[1]) - 0.5 * float((band @ tg).min() + (band @ tg).max()))   # handle if it fits
        contact_p = np.r_[a[:2] + rad[:2] * s_r + tg[:2] * s_t, z_site]
        w1 = contact_p + rad * (c.door_open_clear + c.door_open_press)     # pre-contact pose beyond the handle face, higher by what the
        w1 = w1 + np.array([0.0, 0.0, max(0.0, c.margin + 0.002 - c.door_open_zclear)])   # approach's margin to the door's top needs
        touch = contact_p + rad * (c.door_open_press + c.door_open_touch_gap) if c.door_open_press_ramp > 0 else contact_p
        contact = M.linear(w1, Ry, touch, Ry, c.door_open_v_contact, prm.a_max)   # (ramp: ends at rest just short of the face)
        dtheta = J.open_sign * (abs(J.q - J.open_target) + c.door_open_over)
        corner = contact_p + rad * lead + tg * float((band @ tg).min()); corner[2] = contact_p[2]
        m, d = S._raw(self.env.sim)
        base = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")][:2].copy()
        ax_u = J.axis / np.linalg.norm(J.axis)
        move = M.follow(corner, contact_p - corner, Ry, a, ax_u, dtheta, c.door_open_yaw_follow, c.door_open_w, c.door_open_w * c.door_open_accel,
                        tilt=(base, c.door_open_tilt_deg, c.door_open_tilt_from, c.door_open_tilt_rise),
                        press=(touch - contact_p, c.door_open_press_ramp) if c.door_open_press_ramp > 0 else None)
        # records: the push in the door's own frame against its panel (the handle is the contact), and against the rest of the scene
        parts_a = posed.part_points(hand, closed=True)
        back = [rodrigues(ax_u * -dtheta * x) for x in move.info["u"]]
        Pd = np.stack([a + Rb @ (q - a) for Rb, q in zip(back, move.p)]); Rd_ = np.stack([Rb @ Rq for Rb, Rq in zip(back, move.R)])
        ob_p = (H.panel_corners.mean(0)[None], *[np.asarray(x)[None] for x in posed.obb(H.panel_corners)[1:]], ["panel"])
        clr_p, where_p = posed.path_clearance(Pd, Rd_, R0, parts_a, ob_p)
        clr_h, where_h = posed.path_clearance(Pd, Rd_, R0, [q for q in parts_a if "finger" not in q[0] and "pad" not in q[0]], ob_p)
        split = S.tables_as_support(S.split_large(self.scene, max_extent=0.0)); ob_all = posed.obstacles(split)
        keep = [i for i, k in enumerate(ob_all[3]) if not (set(split.bodies[k].geoms) & set(J.geoms))]
        ob_nd = (ob_all[0][keep], ob_all[1][keep], ob_all[2][keep], [ob_all[3][i] for i in keep])
        clr_s, where_s = posed.path_clearance(np.vstack([contact.p, move.p]), np.concatenate([contact.R, move.R]), R0, parts_a, ob_nd, every=2)
        self.info.update(door_open=dict(width_mm=round(1000 * H.width, 1), handle_edge_mm=round(1000 * H.handle_edge, 1),
                                        lead_mm=round(1000 * lead, 1), z_site=round(float(z_site), 3), s_rt_mm=[round(1000 * s_r, 1), round(1000 * s_t, 1)],
                                        dtheta=round(float(dtheta), 3), r_contact_mm=round(1000 * float(np.linalg.norm((contact_p - a)[:2])), 1),
                                        panel_clear_mm=dict(all=round(1000 * clr_p, 1), all_at=where_p[:2] if where_p else None,
                                                            hand=round(1000 * clr_h, 1), hand_at=where_h[:2] if where_h else None),
                                        scene_clear_mm=round(1000 * clr_s, 1), scene_at=where_s))
        return (w1, Ry), contact, move

    def update(self, k, p, R, gap):
        q = joint_q(self.env, self.joint.name); self.q_log.append(q)
        for n, q0 in self._others.items():
            self.other_drift = max(self.other_drift, abs(joint_q(self.env, n) - q0))
        super().update(k, p, R, gap)

    def _grip(self, k) -> float:
        """Gripper command of the mode over the whole path (pinch / slot: open, then closed on the bar before the pull)."""
        if k < self.grip_from:                                             # tail-in: open until the hand is clear (skills/tail_in.py)
            return -1.0
        if self.mode == "pull_slot":
            return 1.0 if (self.ctrl.slot_close and k >= self.k_move - 6) else -1.0   # close on the bar before pulling (or stay open)
        if self.mode == "pull_pinch":
            return 1.0 if k >= self.k_move - self.ctrl.pinch_hold - self.ctrl.pinch_lead else -1.0
        if self.mode == "open_door_grasp":                                 # open_door_grasp: closed on the bar until the release
            return 1.0 if self.k_move - self.ctrl.mw_open_hold - self.ctrl.mw_open_lead <= k < self.k_move + self.mw_k_rel else -1.0
        return self.grip

    # ---- record --------------------------------------------------------------------------
    def summary(self) -> dict:
        J = self.joint
        return dict(mode=self.mode, joint=dict(name=J.name, kind=J.kind, q0=J.q, open_target=J.open_target, close_target=J.close_target,
                                               open_sign=J.open_sign, axis=J.axis.tolist()), plan=self.info,
                    q_last=(float(self.q_log[-1]) if self.q_log else None))

    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict:
        ql = np.array(self.q_log)
        return dict(**self.summary(), q_final=(float(ql[min(n_int, len(ql)) - 1]) if len(ql) else None),
                    other_joint_drift=self.other_drift, other_joints=sorted(self._others),
                    steps=dict(contact=self.k_contact, move=self.k_move, end=self.path.T, done=done_step, interest=n_int),
                    skills=[dict(name=s.name, start=s.k0) for s in self.skills if hasattr(s, "k0")],
                    track_err_mm=dict(max=float(1000 * np.abs(L["p"][: self.k_move + 1] - L["p_ref"][: self.k_move + 1]).max())),
                    **self._allowance_fields(n_int))

    def log_arrays(self) -> dict:
        sc = self.scene
        return dict(plan_p=self.path.p, plan_R=self.path.R, joint_q=np.array(self.q_log), k_contact=self.k_contact, k_move=self.k_move,
                    gripper_parts=np.array([[q.z_lo, q.z_hi, q.radius, q.finger, q.eu, q.ew] for q in sc.gripper]),
                    bodies=np.array(list(sc.bodies)), body_lo=np.array([B.lo for B in sc.bodies.values()]), body_hi=np.array([B.hi for B in sc.bodies.values()]),
                    tr_p=np.zeros((0, 3)))
