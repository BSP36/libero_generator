"""insert: pick an object by its handle and put it into an enclosure with a ceiling through the side opening, the hand
staying outside (e.g. a mug into a microwave).

A chain of skills (skills/, docs/skills.md). Tilted chain (default, handle_tilt > 0): approach_pick[handle_tilted] ->
grip_settle -> tilted_carry -> tilted_retreat, the hand tilted about the finger axis from the approach on.
Vertical chain (when the tilted grasp does not apply, or handle_tilt = 0): approach_pick with HandleGrasp -> grip_settle ->
insert_carry -> push_in. The carry / push planners of the vertical chain are here (_plan_carry, _plan_push).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.approach import plan_summary
from ...common.params import PlanParams
from ...common.paths import Path, concat, linear, slerp
from ...common.rotation import rodrigues, wrap
from ...common.timing import Law, axis_limits, peak_speed
from ...common.variation import Variation, scaled
from ...skills.approach_pick import ApproachPick
from ...skills.base import SkillChain
from ...skills.grasp_targets import HandleGrasp, TiltedHandleGrasp
from ...skills.grip_settle import GripSettle
from ...skills.insert_carry import InsertCarry, PushIn
from ...skills.tilted_insert import PitchedCarry, TiltedCarry, TiltedRetreat
from .enclosure import find_enclosure, height_window
from .handle import handle_geometry
from .params import CtrlParams
from .pushin import plan_push_in


def _box_points(cor: np.ndarray, n: int = 3) -> np.ndarray:
    """n x n x n grid of points spanning a geom box given by its 8 corners (geom_world_box order)."""
    c, E, H = posed.obb(cor)
    g = np.linspace(-1.0, 1.0, n)
    a, b, z = np.meshgrid(g, g, g, indexing="ij")
    return c + (a.reshape(-1, 1) * H[0]) * E[0] + (b.reshape(-1, 1) * H[1]) * E[1] + (z.reshape(-1, 1) * H[2]) * E[2]


class InsertPolicy(SkillChain):
    name = "insert"
    CHAIN = ("approach_pick[handle_tilted] -> grip_settle -> tilted_carry (a tall mug in a low window: sag_carry) -> tilted_retreat (fallback: approach_pick[handle] -> grip_settle -> "
             "insert_carry -> push_in); no handle: approach_pick[top] -> grip_settle -> pitched_carry -> tilted_retreat")
    finish_phases = ("done",)               # in a sequence the step ends after the retreat (In holds from the release on)

    def handover(self):
        """In a sequence: the rest of the tilted retreat from this step on (a Path), for the next step to join into
        (sequences.composer, skills/tail_in.py); None in any other skill."""
        sk = self.skills[self.i] if self.skills and not self.finished else None
        if not (self.tilted and isinstance(sk, TiltedRetreat) and sk.path is not None and sk.k0 is not None):
            return None
        j = self.k - sk.k0
        if j < 1 or j >= sk.path.T:
            return None
        return Path(sk.path.p[j:].copy(), sk.path.R[j:].copy(), dict(from_step=int(j), T_retreat=int(sk.path.T)))

    def __init__(self, env, target: str, dest: str, prm: PlanParams = PlanParams(), ctrl: CtrlParams = CtrlParams(),
                 variation: Variation = Variation(), render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand"), **_):
        self.target, self.dest = target, dest
        self.var = variation.draw()
        prm = replace(prm, axis_speed=ctrl.axis_speed, w_max=ctrl.w_max)
        super().__init__(env, prm, ctrl, render, cameras)

    def _reset(self):
        super()._reset()
        self.carry = None; self.retreat_path = None; self.enc = None; self.carry_from = None; self.retreat_from = None
        self.info = {}; self.margin_level = None; self.push_info = {}; self.tilted = False; self.tilt_info = None; self.tilt_models = None
        self.pitched = False; self.raised = False
        self.shelf_info = None                                          # shelf side-grasp option
        self.sag = False; self.sag_release = None; self.sag_log = None     # sag-compensated carry (tilted.sag_select)

    def build(self) -> list:
        if getattr(self.ctrl, "shelf_place", False) and (self._shelf_rim() or (getattr(self.ctrl, "shelf_level_place", False) and not self._has_handle())):   # shelf side-grasp option: a rim object through the side
            # (with shelf_level_place any object without a handle, by the level pinch of pick_and_place/shelf_level.py)
            from ...skills.shelf_place import ShelfPlace, ShelfPlaceGrasp  # opening with the side grasp (skills/shelf_place.py)
            return [ApproachPick(self, ShelfPlaceGrasp(self.target, self.dest)), GripSettle(self, "touch", min_gaps=False, deadline=lambda: self.plan.T + 30),
                    lambda k, p, R, gap: ShelfPlace(self, self.plan)]
        if not self._has_handle():                                      # LIBERO-90: a book into an open shelf compartment (pitched.py)
            from ...skills.grasp_targets import TopGrasp
            self.prm = replace(self.prm, a_max=self.ctrl.pitch_a_max)    # the whole chain at its own acceleration limit
            return [ApproachPick(self, TopGrasp(self.target)), GripSettle(self, "touch", min_gaps=False, deadline=lambda: self.plan.T + 30),
                    PitchedCarry(self), TiltedRetreat(self)]
        hw = self._height_precheck()                                    # both handle chains: fail fast when no release fits the window
        if self.ctrl.handle_tilt > 0:                                   # tilted handle grasp, carried in tilted (tilted.py); the
            from .tilted import sag_select                              # vertical chain when it does not apply
            sel = sag_select(self, hw)
            self.sag = bool(sel["active"])
            if self.sag:                                                # a tall mug in a low window: the sag carry; recorded only then
                self.info["sag"] = dict(sel)
            return [ApproachPick(self, TiltedHandleGrasp(self.target, self.dest)),
                    GripSettle(self, "touch", min_gaps=False, deadline=lambda: self.plan.T + 30),
                    lambda k, p, R, gap: self._tilted_carry() if self.tilted else self._vertical_carry(),
                    lambda k, p, R, gap: TiltedRetreat(self) if self.tilted else PushIn(self)]
        return [ApproachPick(self, HandleGrasp(self.target)), GripSettle(self, "touch", min_gaps=False, deadline=lambda: self.plan.T + 30),
                InsertCarry(self), PushIn(self)]

    def _shelf_rim(self) -> bool:
        """Shelf side-grasp option: the target has a rim (common.grasp_rim.rim_points finds >= 6 rim geoms) and no handle."""
        from ...common.grasp_rim import rim_points
        snap = S.snapshot(self.env.sim, finger_q=float(self.obs["robot0_gripper_qpos"][0]))
        B = snap.bodies[S.find_body(snap, self.target)]
        return len(rim_points(B, float(B.hi[2]))[0]) >= 6 and not self._has_handle()

    def _tilted_carry(self):
        if self.sag:
            from ...skills.tilted_insert import SagCarry
            self.info["sag"]["applied"] = True
            return SagCarry(self)
        return TiltedCarry(self)

    def _vertical_carry(self):
        if self.sag:
            self.info["sag"].update(applied=False, why="tilted grasp did not apply (vertical fallback has no sag compensation)")
        return InsertCarry(self)

    def update(self, k, p, R, gap):
        super().update(k, p, R, gap)
        kp = float(getattr(self.ctrl, "tilt_approach_kp", 0.0) or 0.0)
        if kp > 0 and self.tilted:                                       # firmer tracking up to the grasp (tilt_approach_kp)
            self.tracker.g.kp = kp if (self.i <= 1 and not self.finished) else self.ctrl.kp

    def _height_precheck(self):
        """Height-window pre-check (enclosure.height_window), before any grasp search: a free
        height (interior - held object) below floor_gap leaves no release with the upright body under the ceiling ->
        PlanningInfeasible (a NotImplementedError; deterministic, generate.py does not re-run it for other candidates or seeds).
        Recorded as insert.precheck. A start state without one side opening (find_enclosure raises) is left to the
        chains. Read-only snapshot at the start."""
        from ...common.infeasible import PlanningInfeasible
        snap = S.snapshot(self.env.sim, finger_q=float(self.obs["robot0_gripper_qpos"][0]))
        B = snap.bodies[S.find_body(snap, self.target)]
        try:
            E = find_enclosure(self.env, snap, self.dest)
        except NotImplementedError:
            return None
        hw = height_window(E, float(B.hi[2] - B.lo[2]), self.ctrl.floor_gap)
        self.info["precheck"] = hw
        if not hw["ok"]:
            raise PlanningInfeasible(
                f"insert: height window {hw['interior_mm']:.0f} mm < object {hw['h_obj_mm']:.0f} mm + margins {hw['needed_mm']:.0f} mm "
                f"(free {hw['window_mm']:.1f} mm; floor_gap {hw['floor_gap_mm']:.0f} mm under the upright body at the release)",
                dict(primitive="insert", check="height_window", target=self.target, dest=self.dest, **hw,
                     depends_on=dict(floor_gap=float(self.ctrl.floor_gap))))
        return hw

    def _has_handle(self) -> bool:
        """Does the target have a handle (handle.handle_geometry)? Read-only snapshot at the start."""
        snap = S.snapshot(self.env.sim, finger_q=float(self.obs["robot0_gripper_qpos"][0]))
        B = snap.bodies[S.find_body(snap, self.target)]
        return handle_geometry(B, float(B.hi[2])) is not None

    @property
    def plan(self):
        return self.skills[0].plan

    def _plan_carry(self, k, p, R):
        c = self.ctrl; sim = self.env.sim; _, d = S._raw(sim)
        if self.raised:                                                 # a pan held by its raised handle (LIBERO-90): plan from the held
            p, R = (np.asarray(x, float).copy() for x in self.hand_ref)  # reference pose (as tilted.plan_tilted_carry): from the measured
            # one the first carry action turns the wrist at the limit
        snap = S.snapshot(sim, finger_q=float(self.obs["robot0_gripper_qpos"][0]))
        E = self.enc = find_enclosure(self.env, snap, self.dest)
        Bh = snap.bodies[self.tkey]
        hg = handle_geometry(Bh, float(Bh.hi[2]))
        centre, u = hg[0], hg[1]
        origin = d.xpos[self._tb].copy()
        # turn about the site's vertical axis so that the handle points out of the opening
        dpsi = float(wrap(np.arctan2(E.out[1], E.out[0]) - np.arctan2(u[1], u[0])))
        Rz = rodrigues([0.0, 0.0, dpsi]); Rc = Rz @ R
        r_c = Rz @ np.r_[centre - p[:2], 0.0]; r_o = Rz @ (origin - p)          # body centre / origin relative to the site, turned
        radius = float(hg[6])
        h_obj = float(Bh.hi[2] - Bh.lo[2]); site_above_bottom = float(p[2] - Bh.lo[2])
        floor = float(E.pos[2] + E.lo[2]); ceil = float(E.pos[2] + E.hi[2])
        z_bottom = floor + 0.5 * max(0.0, ceil - floor - h_obj)
        z_carry = z_bottom + site_above_bottom; z_rel = floor + c.floor_gap + site_above_bottom
        # obstacles: every body except the held one (fixtures split into geom boxes); tables are the support
        boxes = S.tables_as_support(S.split_large(snap, keep={self.tkey}, max_extent=0.0))
        obs_ = posed.obstacles(boxes, skip={self.tkey})
        hand = S.refine_fingers(S.refine_hand(snap, sim), sim)
        parts = posed.part_points(hand, closed=True, spacing=0.008)
        held = np.vstack([_box_points(Bh.corners[8 * i: 8 * i + 8]) for i in range(len(Bh.geoms))])
        held_loc = (held - p) @ R                                                  # in the site frame
        ax = E.axis; lat = 1 - ax if ax < 2 else 0
        # release goal: body centre laterally in the middle of the interior; along the opening axis the deepest
        # depth (at least body_inside past the opening plane) at which the vertical hand keeps hand_margin from the
        # enclosure (the push-in then takes the object the rest of the way)
        mid_lat = 0.5 * (E.lo[lat] + E.hi[lat])
        edge = E.hi[ax] if E.sign > 0 else E.lo[ax]; far = E.lo[ax] if E.sign > 0 else E.hi[ax]
        chosen = None; tried = []
        for s in np.arange(edge - E.sign * c.body_inside, far + E.sign * radius, -E.sign * 0.002):
            cl = np.zeros(3); cl[ax] = s; cl[lat] = mid_lat
            cw = E.to_world(cl); cw[2] = 0.0
            site = np.r_[cw[:2] - r_c[:2], z_carry]
            o_loc = E.to_local(site + r_o - np.r_[0.0, 0.0, z_carry - z_rel])            # origin once set down
            inside = float(min(np.min(o_loc - E.region_lo), np.min(E.region_hi - o_loc)))
            back = float(E.sign * (s - far)) - radius                                     # body to the back wall
            hc, hw = posed.path_clearance(np.array([site, np.r_[site[:2], z_rel]]), np.array([Rc, Rc]), R, parts, obs_)
            tried.append((round(float(s), 3), round(inside * 1000, 1), round(back * 1000, 1), round(hc * 1000, 1)))
            if hc < c.hand_margin or back < c.carry_margin:
                break
            chosen = (site, 0.0, inside, hc, hw)
        if chosen is None:
            raise NotImplementedError(f"insert: no release pose inside {self.dest} keeps the hand outside (tried {tried[:6]})")
        site_goal, m_reg, inside, hc, hw = chosen
        carry = self._carry_path(p, R, site_goal, Rc, parts, held_loc, obs_)
        lower = linear(site_goal, Rc, np.r_[site_goal[:2], z_rel], Rc, 0.006, self.prm.a_max)
        self.carry = concat(carry, lower)
        self.k_lowered = k + self.carry.T
        self.info.update(carry=dict(**carry.info, T_lower=lower.T), goal=dict(site=site_goal.tolist(), origin_inside_mm=1000 * inside,
                         hand_clear_mm=1000 * hc, hand_binding=hw, turn_deg=float(np.degrees(dpsi)), z_carry=z_carry, z_release=z_rel,
                         window_mm=1000 * (ceil - floor - h_obj)),
                         enclosure=dict(lo=E.lo.tolist(), hi=E.hi.tolist(), out=E.out.tolist(), fixture=E.fixture))
        self.carry_from = k

    def _carry_path(self, p0, R0, p1, R1, parts, held_loc, obs_, R_parts=None, a_scale: float = 1.0) -> Path:
        """Straight horizontal S-curve (per-axis limits), the lift from t = 0 and the turn with the horizontal
        progress; the horizontal start is delayed until the held object and the hand keep their margins. R_parts: the
        orientation the gripper parts were measured at (default R0; the tilted hand poses the start snapshot's parts)."""
        prm = scaled(self.prm, self.var["speed"]); c = self.ctrl
        if a_scale != 1.0:                                                  # the tilted carry's own acceleration (tilt_carry_accel)
            prm = replace(prm, a_max=prm.a_max * a_scale)
        d = p1[:2] - p0[:2]; D = float(np.linalg.norm(d))
        vh, ah = axis_limits(prm, d); vh = min(vh, c.v_insert / max(1e-6, abs(float(d @ self.enc.out[:2])) / max(D, 1e-6))) if D > 1e-4 else vh
        law = Law(max(D, 1e-6), vh, ah, prm.timing)
        ang = float(abs(np.arctan2((R1 @ R0.T)[1, 0], (R1 @ R0.T)[0, 0])))
        T_rot = int(np.ceil(1.875 * ang / prm.w_max)) if ang > 1e-4 else 0
        T_h = max(law.T, T_rot, 1)
        if law.T < T_h:
            law = Law(max(D, 1e-6), max(D, 1e-6) * 1.875 / T_h, ah, "minjerk")
        dz = float(p1[2] - p0[2]); law_v = Law(abs(dz), prm.v_max, prm.a_max, prm.timing_v) if abs(dz) > 1e-4 else None
        T_v = law_v.T if law_v else 0
        tried = []
        for t_h in range(0, T_v + 1):
            T = t_h + T_h
            t = np.arange(T + 1, dtype=float)
            uh = law(t - t_h) if D > 1e-4 else np.ones_like(t)
            uh = np.where(t < t_h, 0.0, uh)
            z = p0[2] + dz * (law_v(t) if law_v else 1.0)
            P = np.c_[p0[:2] + np.outer(uh, d), z]
            Rs = slerp(R0, R1, np.clip(uh, 0.0, 1.0))
            if peak_speed(P, prm) > 1.05 * max(prm.v_max, vh):
                continue
            hc, hw = (posed.path_clearance(P, Rs, R0, parts, obs_, every=2) if R_parts is None else  # tilted: the hand mesh, pruned (exact)
                      posed.path_clearance_exact_fast(P, Rs, R_parts, parts, obs_, every=2))
            oc, ow = np.inf, None
            for kk in range(0, len(P), 2):
                W = P[kk] + held_loc @ Rs[kk].T
                dist, j = posed.clearance(W, obs_)
                if dist < oc:
                    oc, ow = dist, (kk, obs_[3][j])
            tried.append((t_h, round(1000 * hc, 1), round(1000 * oc, 1)))
            if hc >= c.hand_margin and oc >= c.carry_margin:
                return Path(P, Rs, dict(T_h=T_h, T_v=T_v, t_h=t_h, hand_clear_mm=1000 * hc, hand_binding=hw, held_clear_mm=1000 * oc, held_binding=ow,
                                        D=D, v_h=vh))
        t_h = T_v; T = t_h + T_h; t = np.arange(T + 1, dtype=float)
        uh = np.where(t < t_h, 0.0, law(t - t_h)); z = p0[2] + dz * (law_v(t) if law_v else 1.0)
        P = np.c_[p0[:2] + np.outer(uh, d), z]; Rs = slerp(R0, R1, np.clip(uh, 0.0, 1.0))
        return Path(P, Rs, dict(T_h=T_h, T_v=T_v, t_h=t_h, fallback="sharp_L", tried=tried[-3:], D=D, v_h=vh))

    def _plan_push(self, q, Rq):
        sim = self.env.sim
        snap = S.snapshot(sim, finger_q=float(self.obs["robot0_gripper_qpos"][0]))
        Bh = snap.bodies[self.tkey]
        hg = handle_geometry(Bh, float(Bh.hi[2]))
        boxes = S.tables_as_support(S.split_large(snap, keep={self.tkey}, max_extent=0.0))
        obs_ = posed.obstacles(boxes, skip={self.tkey})
        hand = S.refine_fingers(S.refine_hand(snap, sim), sim)
        from ...common.rotation import quat_xyzw_to_mat
        path, info = plan_push_in(hand, self.enc, hg, q, Rq, quat_xyzw_to_mat(snap.site_quat), obs_, posed.obstacles(boxes),
                                  scaled(self.prm, self.var["speed"]), self.ctrl)
        self.push_info = info; self.info["push"] = info
        return path

    # ---- record --------------------------------------------------------------------------
    def summary(self) -> dict:
        sk = self.skill("sag_carry") if self.sag and self.skills else None
        if sk is not None and sk.log and "T" not in self.info.get("sag", {}):     # the episode ended before the sag carry finished
            self.info["sag"] = dict(self.info.get("sag", {}), **sk.stats())
        out = dict(grasp_kind="handle", margin_level=self.margin_level, plan=plan_summary(self.plan), insert=self.info)
        if self.tilt_info is not None:
            out.update(grasp_kind="handle_tilted" if self.tilted else "handle", tilt=self.tilt_info)
        if self.pitched:
            out.update(grasp_kind="top_pitched")
        if getattr(self, "shelf_info", None) is not None:              # shelf side-grasp option
            out.update(grasp_kind="rim_side", shelf=self.shelf_info)
        return out

    def upright_exempt(self) -> dict:
        """The pitched chain (an object without a handle, LIBERO-90 books) carries the object in lying by plan (pitched.py); the
        handle chains carry it upright and are judged by the toppled rule."""
        out = super().upright_exempt()
        if self.pitched:
            out[self.target] = "insert pitched_carry: the object goes in lying (planned)"
        return out

    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict:
        plan = self.plan
        slip_mm = None
        if self.carry_from is not None and not self.pitched:             # (a vertical-hand measure: meaningless with the hand pitched)
            k0 = self.carry_from; k1 = self.released_at if self.released_at is not None else len(L["p"])
            dz_site = L["p"][k0:k1, 2] - L["p"][k0, 2]; dz_obj = L["target_pos"][k0:k1, 2] - L["target_pos"][k0, 2]
            slip_mm = float(1000 * np.max(np.abs(dz_site - dz_obj))) if k1 > k0 else 0.0
        return dict(**self.summary(), slip_mm=slip_mm,
                    steps=dict(close=self.closed_at, arrive=self.skills[0].arrived_at, touched=self.touched_at, grasped=self.grasped_at, carry=self.carry_from,
                               released=self.released_at, retreat=self.retreat_from, done=done_step, interest=n_int, trigger=self.skills[0].trigger),
                    grasp_ok=self.grasped_at is not None,
                    skills=[dict(name=s.name, start=s.k0) for s in self.skills if hasattr(s, "k0")],
                    track_err_mm=dict(max=float(1000 * np.abs(L["p"][: plan.T + 1] - L["p_ref"][: plan.T + 1]).max())))

    def log_arrays(self) -> dict:
        sc = self.scene
        return dict(plan_p=self.plan.p, plan_R=self.plan.R,
                    gripper_parts=np.array([[q.z_lo, q.z_hi, q.radius, q.finger, q.eu, q.ew] for q in sc.gripper]),
                    bodies=np.array(list(sc.bodies)), body_lo=np.array([B.lo for B in sc.bodies.values()]), body_hi=np.array([B.hi for B in sc.bodies.values()]),
                    tr_p=(self.carry.p if self.carry is not None else np.zeros((0, 3))), tr_from=(self.carry_from if self.carry is not None else -1),
                    **self._sag_arrays())

    def _sag_arrays(self) -> dict:
        """Sag carry only: per step (k, in-grip rotation deg, compensation deg, mug tilt from upright deg)."""
        sk = self.skill("sag_carry") if self.sag and self.skills else None
        if sk is None or not getattr(sk, "log", None):
            return {}
        return dict(sag_log=np.array([[r[0], r[1], r[2], r[3]] for r in sk.log], float))
