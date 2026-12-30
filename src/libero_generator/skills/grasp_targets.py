"""Grasp targets: planners that choose where and how to grasp (point, hand orientation, incidence) and return the whole
approach plan (common.approach.Plan) that the skill approach_pick runs. Not skills themselves: they have no phases.

    TopGrasp     top-down grasp of the footprint (common.approach.grasp_pose; pick_and_drop)
    PlaceGrasp   pick_and_place's choice: a rim grasp in an open drawer when the target rests on a drawer (drawer.py), else
                 a top grasp (with the grasp-height variation) when it fits, else a rim grasp
                 (common.grasp_rim, pitched to the wall's flare: rim_pitch), else a rim grasp under an overhang (under.py);
                 a careful rim grasp for an object nested in a loose one (S-06); the moka pot's own grasp (its lid's knob,
                 or its handle: primitives/pick_and_place/moka.py)
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..common import scene as S
from ..common.approach import grasp_pose, plan_grasp
from ..common.geometry import footprint, rect_hits_box
from ..common.grasp_rim import rim_grasp_pose
from ..common.variation import scaled
from .base import planning_scene
from .scenes import fine_planning_scene, inner_env

TARGETS = dict(
    top=dict(does="top-down grasp of the footprint, fingers horizontal, yaw / offset searched with clearance", incidence="vertical"),
    rim=dict(does="grasp a hollow object's wall at its rim; the hand pitched up to 12 deg to the wall's flare over the approach",
             incidence="vertical, pitched"),
    knob=dict(does="grasp a stove knob's ridge across it (fingers across the ridge), the approach axis leaned back toward the "
              "robot base near the base", incidence="vertical, leaned"),
    handle=dict(does="grasp an object (mug) by its handle", incidence="vertical"),
    handle_tilted=dict(does="grasp an object (mug) by its handle with the hand tilted handle_tilt (45 deg) about the finger axis, the "
                       "fingertips leaning toward the object (and the opening it goes into next); turned and tilted on the free move, "
                       "then straight in along the approach axis; falls back to `handle` when no candidate keeps the margins",
                       incidence="tilted 45 deg, along the approach axis"),
    drawer=dict(does="rim grasp of an object lying in an open drawer (S-05): 3-D checked (hand and fingers against the drawer, "
                "the cabinet and the target itself); the wrist turns on the way and the hand tilts about the rim tangent "
                "(top toward the object's centre, lifting its outer end over the drawer wall), then a straight move down "
                "into the grasp joined into the approach; gate: the target rests on a body with a slide joint",
                incidence="vertical, tilted (-4 deg in S-05)"),
    moka_top=dict(does="moka pot (moka.py): the pads pinch the lid's knob (10.4 x 12 mm), the fingertips 2 mm over the lid; the "
                  "finger axis across the handle direction, or along it when that turns the wrist less and the closing fingers keep "
                  "5 mm from the handle and the spout (moka_top_axis 'min_turn'); the pot hangs straight under the grip",
                  incidence="vertical"),
    moka_handle=dict(does="moka pot (moka.py, ctrl moka_grasp='handle'): the pads pinch the handle loop's top across its thin "
                     "axis (13 mm), the hand outside the body (where human demonstrations grasp it); a 5-10 mm tangential or 10 deg yaw "
                     "error of the grasp turns the pot in the grip", incidence="vertical"),
    moka_handle2=dict(does="moka pot (moka.py, ctrl moka_grasp='handle2'): the pads pinch across the handle near its root (the first "
                      "radius of the admissible range, fingers moka_h2_self_margin from the pot's wall, that keeps the margins), "
                      "moka_h2_depth under the handle's local top; the hand's top is leaned outward about the finger axis by the first "
                      "of moka_h2_leans that keeps the margins (fingertips toward the pot's axis)",
                      incidence="vertical, or leaned outward (moka_h2_leans)"),
    stack=dict(does="a stack of nested hollow objects (the lower bowl with the upper one inside, carried together): the pads pinch "
               "the upper object's inner wall and the lower one's outer wall below its rim, the lowest pads whose palm clears the upper "
               "rim; rim angle and lean searched, the approach checked in 3-D (primitives/pick_and_place/stack.py)",
               incidence="vertical (lean searched)"),
    pan_handle=dict(does="frying pan (LIBERO-90): a handle that rises above the rim (insert.handle.raised_handle) pinched across, the "
                    "pads below the handle's local top, at the first of pan_insets from its outer end that keeps the margins; the hand "
                    "outside the pan; falls back to the box / rim grasp when no grip fits", incidence="vertical"),
    pan_root=dict(does="frying pan beside the moka pot (LIBERO-90 KS3, task option pan_root): the handle pinched at its root, just "
                  "outside the wall (pan_root.true_wall: the blocks under the root are straddled), the pads 18 mm under the handle's local "
                  "top; the hand's top leaned 0-20 deg toward the pan about the finger axis where the upright hand misses the margins "
                  "(pick_and_place/pan_root.py); falls back to the rim grasp when no root grip keeps the margins", incidence="vertical (lean about the finger axis searched)"),
    tilt=dict(does="LIBERO-90 (suite option under_tilt): a rim object near / under a drawer fixture (or a box after under_box fails) "
              "grasped without the wrist turn, the hand tilted about the rim tangent (top away from the centre) and coming down "
              "from outside (optionally ending in a level slide in); 3-D checked (under_tilt.py)", incidence="tilted, diagonal / vertical"),
    under=dict(does="rim grasp under an overhang: down beside the grasp, a level slide in along the rim tangent", incidence="horizontal slide"),
)


def _movable(ctx, target: str) -> tuple:
    """Names of the task's movable objects other than the target (the env's objects_dict), as scene-key prefixes."""
    e = inner_env(ctx.env, "objects_dict")
    return tuple(n + "_" for n in getattr(e, "objects_dict", {}) if n != target)


@dataclass
class TopLeanParams:
    # top grasp close to the robot (LIBERO-90 LIVING_ROOM_SCENE3/4: tall bottles 0.42 m from the base): the elbow joint
    # (robot0_joint4, limit -3.0718 rad) solved for the upright hand at the grasp; when it is folded past top_lean_q4[0] the
    # hand's top leans away from the base about the finger axis (the wrist moves out, the elbow opens), fully at top_lean_q4[1]
    # or when the upright hand cannot reach the grasp. The elbow on its limit stops the hand mid-descent.
    # Leaned candidates are checked with the posed gripper (common.posed); the grasp rises to keep the palm's clearance.
    top_lean_deg: float = 12.0
    top_lean_q4: tuple = (-2.95, -3.04)
    top_lean_raise_max: float = 0.010
    top_dest_split: bool = False  # no grasp fits at any margin level and the destination binds: plan again with the destination
                                  # split into its geom boxes (TopGrasp._dest_split; LIBERO-90 N-52 butter next to the basket).
                                  # Off by default, on for libero_90 (runtime/suite_options.py)
    top_dest_shift_max: float = 0.012  # ... and when that finds nothing either: the grasp point moves up to this far along the finger
                                  # axis away from the destination (TopGrasp._dest_shift)
    top_strip_fit: bool = False   # still nothing fits: plan once more with the fit check on the fingers' strip (PlanParams.fit_strip)
                                  # and up to top_strip_skew off the footprint's axes (TopGrasp._strip_fit; LIBERO-90 N-52: a milk carton
                                  # on the butter's only grip axis). Off by default, on for libero_90 (runtime/suite_options.py)
    top_strip_skew: float = 35.0   # (30 deg relative to a finger axis 0.03 deg off the world axis reads 30.03 and is rejected at 30)
    top_strip_half: float = 0.016  # half width of the fingers' strip (finger mesh +-10.5 mm across the finger axis + 5.5 mm)


def _carry_prm_after_plan(plan_fn):
    """Grasp planners whose episode runs at a reduced acceleration (roomy drop, rim grasp on an elevated support) may plan
    the approach at its own acceleration (roomy_accel_approach / support_accel_approach, LIBERO-90 options; None: the
    reduced one): ctx.prm holds the approach parameters while the plan is made and the carry's afterwards
    (ctx._carry_prm, set by the planner)."""
    def wrapped(self, ctx):
        try:
            return plan_fn(self, ctx)
        finally:
            carry = getattr(ctx, "_carry_prm", None)
            if carry is not None:
                ctx.prm = carry; ctx._carry_prm = None
    wrapped.__doc__ = plan_fn.__doc__
    return wrapped


class TopGrasp:
    """pick_and_drop's grasp target: common.approach.plan_grasp on the planning scene, margins shrunk only when cramped;
    the hand leaned away from the base when the elbow would fold to its limit (TopLeanParams)."""

    def __init__(self, target: str, dest: str | None = None):
        self.target, self.dest = target, dest
        self.margin_level = 1.0
        self.lean_info = None
        self.split_info = None
        self.strip_info = None

    @_carry_prm_after_plan
    def plan(self, ctx):
        c = ctx.ctrl
        ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        if getattr(ctx, "start_pos", None) is not None:                # plan from a lead-in's end (skills/lead_in.py; release_lift)
            ctx.scene.site_pos = np.asarray(ctx.start_pos, float).copy()
        if self.dest is not None and getattr(c, "roomy_margin", None) is not None:   # roomy drop (tray): gentler ramps, early release
            from .lift_arc_drop import roomy_drop
            ctx.roomy = roomy_drop(ctx.env, self.dest, ctx.scene, S.find_body(ctx.scene, self.target), c)
            if ctx.roomy:
                ctx._prm0 = getattr(ctx, "_prm0", ctx.prm)
                ctx.prm = replace(ctx._prm0, a_max=ctx._prm0.a_max * c.roomy_accel)
                if getattr(c, "roomy_accel_approach", None) is not None:      # the approach at its own (LIBERO-90 option)
                    ctx._carry_prm = ctx.prm
                    ctx.prm = replace(ctx._prm0, a_max=ctx._prm0.a_max * c.roomy_accel_approach)
        keep = {S.find_body(ctx.scene, self.target)} | ({S.find_body_prefix(ctx.scene, self.dest)} if self.dest else set())
        sc = planning_scene(ctx.env.sim, ctx.scene, keep, c.fine_scene)
        plan = plan_grasp(sc, self.target, ctx.prm, ctx.var)
        self.margin_level = 1.0
        if not plan.grasp.bounds.get("grasp_clear", True):              # cramped (an object pressed against a carton): shrink the
            for level in c.margin_levels[1:]:                            # margins only when nothing fits, and record the level
                prm = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
                p2 = plan_grasp(sc, self.target, prm, ctx.var)
                if p2.grasp.bounds.get("grasp_clear", False):
                    plan, self.margin_level = p2, level; break
        if getattr(c, "caddy_grasp", False) and not plan.grasp.bounds.get("feasible", False):   # caddy
            from . import caddy as CD
            key_ = S.find_body(ctx.scene, self.target)
            p2, ctx.caddy_info = CD.exposed_top_plan(ctx, key_)
            if p2 is None:                                               # a hollow object no top grasp fits: the rim grasp
                p2, ctx.caddy_rim = CD.rim_plan(ctx, key_)
            if p2 is None and getattr(c, "caddy_internal_grasp", False):   # ... or the fingers inside its mouth
                p2, ctx.caddy_int_info = CD.internal_plan(ctx, key_)
            if p2 is None and ctx.caddy_info.get("enclosure") is not None and getattr(c, "caddy_no_fallback", False):
                CD.infeasible(self.target, ctx.caddy_info)
            if p2 is not None:
                return p2
        if (getattr(c, "top_dest_split", False) and self.dest and not plan.grasp.bounds.get("grasp_clear", True)
                and str(plan.grasp.bounds.get("grasp_binding", "")).startswith(S.find_body_prefix(ctx.scene, self.dest))):
            plan = self._dest_split(ctx, plan)
        if (getattr(c, "top_strip_fit", False) and not plan.grasp.bounds.get("grasp_clear", True)
                and self._neighbour_binds(ctx, plan)):
            plan = self._strip_fit(ctx, plan, sc)
        if getattr(c, "top_lean_deg", 0.0) > 0.0:
            self._lean(ctx, plan, sc)
        return plan

    def _neighbour_binds(self, ctx, plan) -> bool:
        """The grasp is blocked by a body other than the target and the destination (a neighbour on the grip axis), the case
        _strip_fit is for (a target-bound grasp, e.g. a book's palm clearance, keeps its fallback)."""
        b = S.owner(str(plan.grasp.bounds.get("grasp_binding", "")))
        if not b:
            return False
        own = {S.find_body(ctx.scene, self.target)} | ({S.find_body_prefix(ctx.scene, self.dest)} if self.dest else set())
        return not any(b == o or b.startswith(o) or o.startswith(b) for o in own)

    def _strip_fit(self, ctx, plan, sc):
        """No grasp fits at any margin level: search again with the fit check on the fingers' strip (half width
        top_strip_half) and a skew up to top_strip_skew, the hand modelled in bands from its mesh (S.refine_hand_level).
        The turned footprint must still keep the margin from every other body. Records strip_info."""
        c = ctx.ctrl
        self.strip_info = dict(level=None)
        sc = S.refine_hand_level(sc, ctx.env.sim)                      # the hand as it will be at the grasp (pointing down)
        for level in c.margin_levels:
            prm = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level,
                          max_skew=c.top_strip_skew, fit_strip=c.top_strip_half)
            p2 = plan_grasp(sc, self.target, prm, ctx.var)
            if p2.grasp.bounds.get("grasp_clear", False) and p2.grasp.bounds.get("feasible", False):
                self.margin_level = level
                self.strip_info.update(level=level, yaw_deg=round(float(np.degrees(p2.grasp.yaw_delta)), 1),
                                       skew_deg=p2.grasp.bounds.get("skew_deg"), offset_mm=p2.grasp.bounds.get("offset_mm"),
                                       width_mm=round(1000 * p2.grasp.width, 1), slack_mm=p2.grasp.bounds.get("clear_slack_mm"))
                p2.grasp.bounds.update(strip_fit=True)
                return p2
        return plan

    def _dest_split(self, ctx, plan):
        """No grasp fits and the destination (kept whole in the planning scene: a basket's union box spans its interior) binds:
        plan once more with the destination split into its geom boxes (walls, rim), all margin levels, and take the first
        level that fits (LIBERO-90 N-52: the butter next to the basket). Records split_info."""
        c = ctx.ctrl
        keep = {S.find_body(ctx.scene, self.target)}
        sc = planning_scene(ctx.env.sim, ctx.scene, keep, c.fine_scene)
        self.split_info = dict(level=None)
        for level in c.margin_levels:
            prm = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
            p2 = plan_grasp(sc, self.target, prm, ctx.var)
            if p2.grasp.bounds.get("grasp_clear", False):
                self.margin_level = level; self.split_info.update(level=level, yaw_deg=round(float(np.degrees(p2.grasp.yaw_delta)), 1))
                return p2
        return self._dest_shift(ctx, plan, sc)

    def _dest_shift(self, ctx, plan, sc):
        """Still nothing fits: move the grasp point along the finger axis away from the destination by 2, 4, ...
        top_dest_shift_max and take the first whose approach keeps the cramped margin (margin_xy x margin_levels[-1])
        from every other geom box."""
        from dataclasses import replace as _replace
        from ..common import posed
        from ..common.rotation import quat_xyzw_to_mat
        c = ctx.ctrl; g0 = plan.grasp
        key = S.find_body(sc, self.target); dkey = S.find_body_prefix(ctx.scene, self.dest)
        dxy = np.mean([0.5 * (B.lo[:2] + B.hi[:2]) for k, B in ctx.scene.bodies.items() if k.startswith(dkey)], axis=0)
        ax = np.asarray(g0.finger_axis, float)[:2]; ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
        sgn = -1.0 if float(ax @ (dxy - np.asarray(g0.xy)[:2])) > 0.0 else 1.0
        spare = 0.5 * (float(g0.bounds.get("gap_open", 0.0)) - g0.width) - 0.004       # the far pad stays 4 mm out of the object
        parts = posed.part_points(sc); ob = posed.obstacles(sc, skip={key}); R0 = quat_xyzw_to_mat(sc.site_quat)
        need = ctx.prm.margin_xy * c.margin_levels[-1]
        ref, where = posed.path_clearance(plan.p, plan.R, R0, parts, ob)
        self.split_info.update(ref_mm=round(1000 * ref, 1), ref_at=[str(x) for x in (where or ())], shift_mm=None, tried=[])
        B = sc.bodies[key]; fc, faxes, fw = footprint(B.corners)
        others = [O for k, O in sc.bodies.items() if k != key]
        for d in np.arange(0.002, min(c.top_dest_shift_max, spare) + 1e-9, 0.002):
            moved = fc + sgn * d * ax                                    # the near pad slides the object by d: its footprint there
            if any(rect_hits_box(moved, faxes[0], fw[0] / 2 + need, fw[1] / 2 + need, O.lo, O.hi) for O in others
                   if O.hi[2] > B.lo[2] + 0.002):                       # must keep the cramped margin from every other body
                self.split_info["tried"].append((round(1000 * d, 1), "object sweep")); break
            g = _replace(g0, xy=np.asarray(g0.xy, float) + sgn * d * ax, bounds=dict(g0.bounds))
            p2 = plan_grasp(sc, self.target, ctx.prm, ctx.var, grasp=g)
            clr, where = posed.path_clearance(p2.p, p2.R, R0, parts, ob)
            self.split_info["tried"].append((round(1000 * d, 1), round(1000 * clr, 1), [str(x) for x in (where or ())]))
            if clr >= need:
                p2.grasp.bounds.update(dest_shift_mm=round(1000 * d, 1))
                self.margin_level = c.margin_levels[-1]
                self.split_info.update(shift_mm=round(1000 * d, 1), clear_mm=round(1000 * clr, 1))
                return p2
        return plan

    def _lean(self, ctx, plan, sc):
        """Lean the approach's orientation about the finger axis, the hand's top away from the robot base, when the elbow
        solved for the upright hand at the grasp is folded near its limit. Candidates: the full lean, then 3/4, 1/2, 1/4
        of it, each with the grasp raised by 0..top_lean_raise_max; kept when the posed gripper keeps its clearance.
        Records lean_info."""
        import mujoco
        from ..common import posed
        from ..common.arm import solve
        from ..common.rotation import quat_xyzw_to_mat
        from ..common.timing import mj
        from ..primitives.pick_and_place.rim_pitch import pitched
        c = ctx.ctrl; m, d0 = S._raw(ctx.env.sim)
        d = mujoco.MjData(m); d.qpos[:] = d0.qpos; d.qvel[:] = 0.0
        err = solve(m, d, plan.p[-1], plan.R[-1])
        q4 = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_joint4")]])
        a, b = c.top_lean_q4
        f = 1.0 if err > 0.002 else float(np.clip((a - q4) / max(a - b, 1e-6), 0.0, 1.0))
        self.lean_info = dict(q4=round(q4, 3), ik_err_mm=round(1000 * err, 1), lean_deg=0.0)
        if f <= 0.0:
            return
        base = d0.xpos[ctx.body_id("robot0_base")][:2]
        v = np.asarray(plan.grasp.xy, float)[:2] - base; v = v / max(float(np.linalg.norm(v)), 1e-9)
        ax = np.asarray(plan.grasp.finger_axis, float)[:2]; ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
        w = np.array([-ax[1], ax[0]]); w = w if float(w @ v) >= 0.0 else -w           # the top leans toward +w (away from the base)
        R0 = quat_xyzw_to_mat(sc.site_quat)
        key = S.find_body(sc, self.target)
        parts = posed.part_points(sc); hand = [(n, P) for n, P in parts if not next(q for q in sc.gripper if q.name == n).finger]
        ob_other = posed.obstacles(sc, skip={key})
        ob_tgt = posed.obstacles(replace(sc, bodies={key: sc.bodies[key]}))
        ref_o, _ = posed.path_clearance(plan.p, plan.R, R0, parts, ob_other)
        ref_t, _ = posed.path_clearance(plan.p, plan.R, R0, hand, ob_tgt)
        need_o = min(ctx.prm.margin_xy, ref_o) - 0.001; need_t = min(ctx.prm.margin_z, ref_t) - 0.001
        s = mj(np.arange(len(plan.R)) / max(len(plan.R) - 1, 1))
        tried = []
        for scale in (1.0, 0.75, 0.5, 0.25):
            ang = np.radians(c.top_lean_deg) * f * scale * abs(float(w @ v))
            Rs = pitched(plan.R, w, ang)
            for dz in np.arange(0.0, c.top_lean_raise_max + 1e-9, 0.002):
                P = plan.p.copy(); P[:, 2] += dz * s
                co, _ = posed.path_clearance(P, Rs, R0, parts, ob_other); ct, _ = posed.path_clearance(P, Rs, R0, hand, ob_tgt)
                tried.append((round(float(np.degrees(ang)), 1), round(1000 * dz), round(1000 * co, 1), round(1000 * ct, 1)))
                if co >= need_o and ct >= need_t:
                    plan.p, plan.R = P, Rs
                    self.lean_info.update(lean_deg=round(float(np.degrees(ang)), 2), raise_mm=round(1000 * dz, 1),
                                          clear_mm=round(1000 * co, 1), target_mm=round(1000 * ct, 1), tried=len(tried))
                    return
        self.lean_info.update(rejected=tried[-4:], ref_mm=(round(1000 * ref_o, 1), round(1000 * ref_t, 1)))


def nested_lean_axis(Rb):
    """Rest-axis lean (ctrl.nested_rest_axis): (axis, index) of the body axis closest to world z, signed upward, for
    the lean of a target resting on a loose support. A body whose z axis is the upright one gets Rb[:, 2] unchanged."""
    Rb = np.asarray(Rb, float)
    i = int(np.argmax(np.abs(Rb[2, :])))
    if i == 2 and Rb[2, 2] >= 0.0:
        return Rb[:, 2], 2
    return Rb[:, i] * (1.0 if Rb[2, i] >= 0.0 else -1.0), i


class PlaceGrasp:
    """pick_and_place's grasp target. Records on the chain: grasp_kind, margin_level,
    under_info, pitch_deg, pitch_info, stacked_on (and the careful-grasp ctrl override for a nested object)."""

    def __init__(self, target: str):
        self.target = target

    @_carry_prm_after_plan
    def plan(self, ctx):
        from ..primitives.pick_and_place.under import plan_under
        ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        if getattr(ctx, "start_pos", None) is not None:                # plan from a lead-in's end (skills/lead_in.py)
            ctx.scene.site_pos = np.asarray(ctx.start_pos, float).copy()
        key = S.find_body(ctx.scene, self.target)
        boxes = S.tables_as_support(fine_planning_scene(ctx, ctx.scene, keep={key}))
        ctx.stacked_on = self._loose_support(ctx, key)
        from .lift_off import detect as _lift_off_detect
        _lift_off_detect(ctx, key)                                    # a movable support under the target (skills/lift_off.py)
        if ctx.stacked_on is not None:                                 # resting on another loose object (bowl on a ramekin, S-06):
            ctx._ctrl0 = ctx.ctrl
            ctx.ctrl = replace(ctx.ctrl, rim_snap_normals=True, rim_radius_bias=ctx.ctrl.stacked_rim_bias,   # a careful rim grasp
                               contact_after=ctx.ctrl.stacked_contact_after, rim_pitch=False, rim_depth_var=(0.0, 0.0))
            if ctx.ctrl.nested_tilt:                                   # S-06 dedicated: the hand pitched / rolled to the leaning wall
                ctx.ctrl = replace(ctx.ctrl, rim_pitch=True, rim_pitch_frac=ctx.ctrl.nested_pitch_frac, rim_pitch_max=ctx.ctrl.nested_tilt_max,
                                   place_path="profile")
                ctx.prm = replace(ctx.prm, carry_path="profile")         # the arc carry's slow first rise drags the ramekin
        if float(getattr(ctx.ctrl, "bp_palm_clear", 0.0) or 0.0) > 0.0:   # bowl on a plate: palm kept over the rim of a bowl
            self._bp_palm(ctx, key)                                      # on a plate
        c = ctx.ctrl
        if c.drawer_grasp:                                             # lying in an open drawer (S-05): drawer.py, 3-D checked
            from ..primitives.pick_and_place.drawer import drawer_support, plan_drawer
            ctx.drawer = drawer_support(ctx.env.sim, key)
            if ctx.drawer is not None and getattr(c, "drawer_interior", False):   # drawer interior: a contact with a drawer is
                from ..primitives.pick_and_place.drawer_interior import really_inside   # not resting in it (e.g. a bottle in a
                ctx.drawer = really_inside(ctx, key, ctx.drawer)                        # bowl beside the open drawer touching it)
            if ctx.drawer is not None:
                plan_d, info = plan_drawer(ctx, key, scaled(ctx.prm, ctx.var["speed"]), c, ctx.var)
                ctx.drawer_info = dict(info, support=ctx.drawer)
                if plan_d is not None:
                    ctx.margin_level = 1.0; ctx.grasp_kind = "rim_drawer"
                    ctx.pitch_deg = max(0.0, float(info["tilt_deg"]))    # a tilt with the wall's flare counts against the sag
                    return plan_d
                if c.drawer_no_fallback:                                 # no column-model grasp inside a drawer
                    if getattr(c, "drawer_interior", False) and c.drawer_gate:   # drawer interior: the ordinary grasp, kept
                        from ..primitives.pick_and_place.drawer_interior import gated_fallback   # only with the fingers
                        plan_g = gated_fallback(self, ctx, key, c)       # inside the drawer's interior
                        if plan_g is not None:
                            return plan_g
                        info = ctx.drawer_info
                    from ..common.infeasible import PlanningInfeasible
                    raise PlanningInfeasible(
                        f"pick_and_place: no admissible drawer grasp for {self.target} ({info.get('reason')}); needs a new skill",
                        dict(primitive="pick_and_place", check="drawer_grasp", target=self.target, needs_skill="drawer_grasp",
                             support=ctx.drawer, combos=info.get("combos"), rejected=info.get("rejected"),
                             depends_on=dict(drawer_no_fallback=True),
                             **({"interior": info.get("interior"), "gate": info.get("gate")} if getattr(c, "drawer_interior", False) else {})))
        if getattr(ctx, "nested", ()):                                 # carry a stack (LIBERO-90 N-64/65): pinch both rims (stack.py)
            from ..primitives.pick_and_place.stack import stack_grasp
            nk = [S.find_body(ctx.scene, n) for n in ctx.nested]
            ctx.touch_keys = {key, *nk}                                # the pads touch the lower and the upper object
            plan_s, ctx.stack_info = stack_grasp(ctx, boxes, key, nk, scaled(ctx.prm, ctx.var["speed"]), c)
            if plan_s is not None:
                ctx.margin_level = 1.0; ctx.grasp_kind = "rim_stack"
                ctx.pitch_deg = max(0.0, -float(ctx.stack_info["chosen"]["lean"]))   # an outward lean (kept tilt) counts against the sag
                return plan_s
        from ..primitives.pick_and_place.moka import is_moka, plan_moka
        if is_moka(key, c):                                            # the moka pot: its own grasp (handle or knob, moka.py)
            plan_m = plan_moka(ctx, key)
            if plan_m is not None:
                ctx.margin_level = 1.0; ctx.grasp_kind = f"moka_{c.moka_grasp}"; self.tkey = key
                return plan_m
        if c.pan_grasp:                                                # a handle rising above the rim (LIBERO-90's frying pan):
            from ..primitives.insert.handle import raised_handle         # pinch the handle (insert's handle grasp), the hand outside
            if raised_handle(ctx.scene.bodies[key]) is not None:         # the pan; objects without such a handle never get here
                plan_p = self._pan_root(ctx, key) if c.pan_root else None   # LIBERO-90 KITCHEN_SCENE3 (task option): the handle's root first
                if plan_p is None:
                    plan_p = self._pan(ctx, key)
                if plan_p is None and c.pan_rim:                         # no grip on the handle at full margins (KITCHEN_SCENE3: the moka pot
                    plan_p = self._pan_rim(ctx, key, boxes)              # beside it): its wall, fitted at the wall top
                if plan_p is not None:
                    return plan_p
        if c.under_tilt:                                               # LIBERO-90 (suite option): a rim object under an overhang,
            from ..primitives.pick_and_place.under_tilt import overhang, plan_tilt   # grasped from outside with a tilted hand
            sc_ov = S.split_large(ctx.scene, keep={key}, max_extent=0.0)
            ov = overhang(sc_ov, key, c.tilt_overhang_h, c.tilt_overhang_xy, sim=ctx.env.sim)
            keep = None
            if ov is not None and c.tilt_keep_turn_deg is not None:       # the ordinary rim grasp needs no (big) wrist turn: keep it
                l0 = c.margin_levels[0]; fold0 = getattr(ctx, "rim_fold", None)
                g0, _ = self._grasp(ctx, boxes, key, replace(ctx.prm, margin_xy=ctx.prm.margin_xy * l0, margin_z=ctx.prm.margin_z * l0))
                ctx.rim_fold = fold0                                     # (the first search's unfold record; the loop below redoes it)
                if g0.bounds.get("feasible", False) and g0.bounds.get("kind", "box") == "rim" and \
                        abs(float(np.degrees(g0.yaw_delta))) <= c.tilt_keep_turn_deg:
                    keep = round(float(np.degrees(g0.yaw_delta)), 1)
                    ctx.rim_tilt_info = dict(skipped="ordinary rim grasp turns %.1f deg" % keep, overhang=ov)
            if ov is not None and keep is None:
                plan_t, info_t = plan_tilt(ctx, key, scaled(ctx.prm, ctx.var["speed"]), c, ctx.var)
                ctx.rim_tilt_info = dict(info_t, overhang=ov, overhang_box=[np.round(sc_ov.bodies[ov].lo, 4).tolist(), np.round(sc_ov.bodies[ov].hi, 4).tolist()])
                if plan_t is not None:
                    ctx.margin_level = c.margin_levels[-1]; ctx.grasp_kind = "rim_tilt"   # posed 3-D margins (as under)
                    ctx.pitch_deg = 0.0                                  # the tilt does not count against the sag: the hand is
                    return plan_t                                        # levelled after the grasp, so the held object turns back
                                                                         # by the tilt
        pre_st = None
        if getattr(c, "stacked_inner_first", False):                   # stacked grasp: a box lying IN a movable support goes
            from ..primitives.pick_and_place.stacked import inner_first  # to the 3-D inner grasp first (before the column
            pre_st = inner_first(self, ctx, key)                         # search below)
            if pre_st is not None:
                g, plan_prm, boxes, level = pre_st[:4]; c = ctx.ctrl
        for level in (c.margin_levels if pre_st is None else ()):      # cramped scenes: shrink the margins only when nothing fits
            base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
            g, plan_prm = self._grasp(ctx, boxes, key, base)
            if g.bounds.get("feasible", False):
                break
            from .lift_off import active as _lift_off_active
            if (level == c.margin_levels[0] and getattr(c, "rim_raise_max", 0.0) > 0.0 and g.bounds.get("kind") == "rim"
                    and _lift_off_active(ctx)):                        # only off a movable support (fixed supports: unchanged)
                self._raise = True                                     # before shrinking: a higher pinch at the full margins
                try:                                                   # (common.grasp_rim.rim_grasp_pose raise_max)
                    g2, prm2 = self._grasp(ctx, boxes, key, base)
                finally:
                    self._raise = False
                if g2.bounds.get("feasible", False):
                    g, plan_prm = g2, prm2
                    g.bounds["rim_raise_why"] = "no rim angle admissible at the full margins at the nominal depth; raised instead of shrinking the margins"
                    break
        if getattr(c, "stacked_plate", False):                         # stacked grasp: plate pinch across a rim slab
            from ..primitives.pick_and_place.stacked import plate_pinch
            plan_pl, ctx.plate_info = plate_pinch(self, ctx, key, boxes, boxes, scaled(ctx.prm, ctx.var["speed"]))
            if plan_pl is not None:
                g, level, ctx.stacked_plan = plan_pl.grasp, c.margin_levels[0], plan_pl
        if (getattr(c, "stacked_preshape", False) or getattr(c, "stacked_support3d", False)) and \
                (level != c.margin_levels[0] or not g.bounds.get("feasible", False)):   # stacked grasp
            from ..primitives.pick_and_place.stacked import stacked_grasp
            r_ps = stacked_grasp(self, ctx, key)
            if r_ps is not None:
                g, plan_prm, boxes, level = r_ps[:4]
                c = ctx.ctrl                                           # (stacked_grasp may switch the rim pitch / lean off)
        if getattr(c, "cc_plate_box", False):                          # cream cheese grasp: a box on a plate, 3-D checked,
            ctx.cc_info = None                                         # square and centred
        if getattr(c, "cc_plate_box", False) and (getattr(c, "cc_first", False) or not g.bounds.get("feasible", False)):
            from ..primitives.pick_and_place.creamcheese import plate_box_grasp
            r_cc = plate_box_grasp(self, ctx, key)
            if r_cc is not None:
                g, plan_prm, boxes, level = r_cc[:4]
        ctx.margin_level = level
        ctx.grasp_kind = g.bounds.get("kind", "box")
        if not g.bounds.get("feasible", False) and getattr(c, "caddy_grasp", False):   # caddy: in a compartment
            from .caddy import exposed_top
            g_c, prm_c, sc_c, ctx.caddy_info = exposed_top(ctx, boxes, key, ctx.prm)
            if g_c is None and getattr(c, "caddy_internal_grasp", False):   # a hollow object: fingers inside its mouth
                from .caddy import internal_top
                g_c, prm_c, sc_c, ctx.caddy_int_info = internal_top(ctx, boxes, key, ctx.prm)
            if g_c is not None:
                g, plan_prm, boxes = g_c, prm_c, sc_c
                ctx.margin_level = 1.0; ctx.grasp_kind = g_c.bounds.get("kind", "box")
            elif ctx.caddy_info.get("enclosure") is not None and getattr(c, "caddy_no_fallback", False):
                from .caddy import infeasible
                infeasible(self.target, ctx.caddy_info)
        if not g.bounds.get("feasible", False) and getattr(c, "box_strip_fit", False):   # G-07 scenes with a close neighbour (task option)
            r = self._box_strip(ctx, key, boxes)
            if r is not None:
                g, plan_prm, boxes, level = r
                ctx.margin_level = level; ctx.grasp_kind = "box"
        if not g.bounds.get("feasible", False) and getattr(c, "rim_on_support", False):   # on an elevated flat support (N-38)
            sup = self._flat_support(ctx, key, c.rim_support_pad)
            if sup is None and getattr(c, "rim_support_part", False):    # a fixture whose own top is higher elsewhere (the stove's
                e_ = inner_env(ctx.env, "objects_dict")                  # burner under a ramekin): its geom part
                sup = self._flat_support_part(boxes, key, c.rim_support_pad, {S.owner(S.find_body(ctx.scene, n)) for n in getattr(e_, "objects_dict", {})})
            if sup is not None:
                ctx._prm0 = getattr(ctx, "_prm0", ctx.prm); prm_keep = ctx.prm      # gentler ramps with the floor-limited grip
                ctx.prm = replace(ctx.prm, a_max=ctx.prm.a_max * c.support_accel)
                boxes_s = replace(boxes, bodies={k: B for k, B in boxes.bodies.items() if S.owner(k) != sup[0] and k != sup[0]}, support_z=max(boxes.support_z, sup[1]))
                ctx.support_floor = sup
                for level in c.margin_levels:
                    base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level,
                                   floor_clear=c.support_floor_clear)
                    g2, prm2 = self._grasp(ctx, boxes_s, key, base, support=sup)
                    if g2.bounds.get("feasible", False):
                        g, plan_prm, boxes = g2, prm2, boxes_s
                        ctx.margin_level = level; ctx.grasp_kind = g.bounds.get("kind", "box")
                        g.bounds["support_floor"] = [sup[0], round(float(sup[1]), 4)]
                        f_app = getattr(c, "support_accel_approach", None)
                        if f_app is not None and c.support_accel > 0:     # the approach at its own acceleration (LIBERO-90 option)
                            ctx._carry_prm = ctx.prm
                            ctx.prm = replace(ctx.prm, a_max=ctx.prm.a_max * f_app / c.support_accel)
                            plan_prm = replace(plan_prm, a_max=plan_prm.a_max * f_app / c.support_accel)
                        break
                else:
                    ctx.prm = prm_keep
        plan = None
        side_first = False                                             # shelf side grasp: a tilted / lying object (wine-rack
        if getattr(c, "shelf_side", False) and not g.bounds.get("feasible", False):   # bottle) goes to the side grasp in its own
            from ..primitives.pick_and_place.shelf import object_frame   # frame first (under.py's rim model assumes it upright)
            side_first = object_frame(ctx.env.sim, key, c.shelf_frame_deg) is not None
        if not g.bounds.get("feasible", False) and c.under_grasp and not side_first:   # something overhangs the object: grasp under it (under.py)
            from ..common.rotation import quat_xyzw_to_mat
            hand = S.refine_fingers(S.refine_hand(ctx.scene, ctx.env.sim), ctx.env.sim)
            prm_u = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * c.margin_levels[-1])  # the cramped margin (vertical kept): the
            plan_u, info = plan_under(S.tables_as_support(S.split_large(ctx.scene, keep={key}, max_extent=0.0)), hand, key,   # hand goes
                                      scaled(prm_u, ctx.var["speed"]), c, ctx.var, quat_xyzw_to_mat(ctx.scene.site_quat),
                                      sim=ctx.env.sim)   # down
            # between the wine bottle and the open drawer unturned (G-04)
            if plan_u is None and info.get("reason") == "arm (wrist) clearance" and c.under_dzs_extra:
                # LIBERO-90 N-09: the bowl under the opened top drawer, every grasp height of under_dzs puts the wrist into the
                # drawer: a second pass with higher grasps only
                plan_u, info2 = plan_under(S.tables_as_support(S.split_large(ctx.scene, keep={key}, max_extent=0.0)), hand, key,
                                           scaled(prm_u, ctx.var["speed"]), replace(c, under_dzs=c.under_dzs_extra), ctx.var,
                                           quat_xyzw_to_mat(ctx.scene.site_quat), sim=ctx.env.sim)
                info = dict(info2, first_pass=info)
            ctx.under_info = info
            if plan_u is not None:
                plan = plan_u; ctx.grasp_kind = "rim_under"
            elif c.under_box and info.get("reason") == "no rim":          # a box under an overhang (LIBERO-90 N-06, under_box.py)
                from ..primitives.pick_and_place.under_box import plan_under_box
                plan_b, info_b = plan_under_box(S.tables_as_support(S.split_large(ctx.scene, keep={key}, max_extent=0.0)), hand, key,
                                                scaled(prm_u, ctx.var["speed"]), c, ctx.var, quat_xyzw_to_mat(ctx.scene.site_quat), g)
                ctx.under_info = dict(info, box=info_b)
                lvl = None
                if plan_b is None and getattr(c, "under_box_level_first", False) and info_b.get("reason") in ("descent", "no admissible slide"):
                    lvl = self._box_level(ctx, c, key, hand, prm_u, g, low=False)   # the over-slide with the level hand before
                    ctx.under_info = dict(ctx.under_info, box_level_first=lvl[1])    # the tilted grasp and the low entry
                    plan_b = lvl[0]
                if plan_b is not None:
                    plan = plan_b; ctx.grasp_kind = "box_under"
                elif c.under_tilt:                                       # LIBERO-90 (suite option): the box grasp approached from
                    from ..primitives.pick_and_place.under_tilt import plan_tilt   # outside, diagonally down (N-06: the pudding
                    plan_t, info_t = plan_tilt(ctx, key, scaled(prm_u, ctx.var["speed"]), c, ctx.var, box=g)   # too deep for the
                    ctx.rim_tilt_info = dict(info_t, box=True)           # vertical descent)
                    if plan_t is not None:
                        plan = plan_t; ctx.grasp_kind = "box_tilt"
                if plan is None and c.under_box_low and info_b.get("reason") == "descent":   # LIBERO-90 (suite option): down
                    plan_l, info_l = plan_under_box(S.tables_as_support(S.split_large(ctx.scene, keep={key}, max_extent=0.0)), hand, key,   # beside
                                                    scaled(prm_u, ctx.var["speed"]), c, ctx.var, quat_xyzw_to_mat(ctx.scene.site_quat), g,   # the
                                                    low=True, sim=ctx.env.sim)   # grasp at its height, level slide in (N-06 pudding before the drawer)
                    ctx.under_info = dict(info, box=info_b, box_low=info_l)
                    if plan_l is not None:
                        plan = plan_l; ctx.grasp_kind = "box_under"
                if plan is None and c.under_box_level and info_b.get("reason") in ("descent", "no admissible slide"):   # LIBERO-90:
                    plan_v, info_v = self._box_level(ctx, c, key, hand, prm_u, g, low=True)   # level hand: over-slide, low entry,
                    ctx.under_info = dict(ctx.under_info, box_level=info_v)                    # grid search (N-06)
                    if plan_v is not None:
                        plan = plan_v; ctx.grasp_kind = "box_under"
        if plan is None and not g.bounds.get("feasible", False) and getattr(c, "shelf_side", False):   # shelf side grasp
            from ..primitives.pick_and_place.shelf import plan_side
            plan_s, ctx.shelf_info = plan_side(ctx, key, scaled(ctx.prm, ctx.var["speed"]), c)
            if plan_s is None and getattr(c, "shelf_no_fallback", False):  # no degraded-margin grasp that closes on air
                from ..common.infeasible import PlanningInfeasible
                raise PlanningInfeasible(
                    f"pick_and_place: no admissible grasp for {self.target} ({ctx.shelf_info.get('reason')}); needs a new skill",
                    dict(primitive="pick_and_place", check="shelf_side", target=self.target, needs_skill="shelf_side",
                         rejected=ctx.shelf_info.get("rejected"), depends_on=dict(shelf_no_fallback=True)))
            if plan_s is not None:
                plan = plan_s; ctx.grasp_kind = plan_s.grasp.bounds["kind"]; ctx.margin_level = 1.0; ctx.pitch_deg = 0.0
                cs = c.shelf_level_carry_scale if plan_s.grasp.bounds.get("level") else c.shelf_carry_scale   # level pinch
                if cs < 1.0:                                             # a shallow side pinch: a gentler carry
                    ctx._prm0 = getattr(ctx, "_prm0", ctx.prm); ctx._carry_prm = scaled(ctx.prm, cs)
        if plan is None:
            plan = plan_grasp(boxes, self.target, plan_prm, ctx.var, grasp=g)
            if ctx.grasp_kind == "rim" and c.rim_lean_deg > 0.0:
                self._lean(ctx, plan)
            if ctx.grasp_kind == "rim" and c.rim_pitch:
                self._pitch(ctx, plan, boxes)
            if getattr(ctx, "stacked_pitch_boxes", None) is not None:   # stacked grasp: pitch checked with the support
                from ..primitives.pick_and_place.stacked import pitch_after
                pitch_after(self, ctx, plan)
            if getattr(ctx, "stacked_face", None) is not None:          # stacked grasp: closing axis along a leaning box's faces
                from ..primitives.pick_and_place.stacked import face_pitch
                face_pitch(ctx, plan)
            if getattr(ctx, "stacked_plan", None) is not None:          # stacked grasp: the plate pinch's own approach
                plan, ctx.stacked_plan = ctx.stacked_plan, None
            if ctx.grasp_kind == "rim" and ctx.stacked_on is not None and c.nested_tilt:
                self._nested_roll(ctx, plan, key)
                if c.rim_arm_nominal_depth and getattr(ctx, "contain", False):   # (In a drawer: N-30)
                    plan = self._arm_nominal_depth(ctx, plan, boxes, key, level)
        return plan

    def _box_strip(self, ctx, key, boxes):
        """ctrl.box_strip_fit: no box grasp is admissible at any margin level. Search once more with the hand levelled in
        mesh bands (S.refine_hand_level), the fit check on the fingers' strip (PlanParams.fit_strip = box_strip_half) and
        up to box_strip_skew off the footprint's axes. Returns (grasp, planning parameters, planning scene, level) of the
        first feasible margin level, else None; the grasp's bounds carry strip_fit=True and strip_level."""
        c = ctx.ctrl
        sc = S.refine_hand_level(boxes, ctx.env.sim, asym=bool(c.box_strip_asym))
        for level in c.margin_levels:
            base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level,
                           max_skew=c.box_strip_skew, fit_strip=c.box_strip_half, turn_clear_z=c.box_strip_turn_z)
            g, plan_prm = self._grasp(ctx, sc, key, base)
            if g.bounds.get("feasible", False) and g.bounds.get("kind", "box") == "box":
                g.bounds.update(strip_fit=True, strip_level=level)
                return g, plan_prm, sc, level
        return None

    def _box_level(self, ctx, c, key, hand, prm_u, g, low: bool):
        """under_box with the hand in levelled off-centre mesh bands (scene.refine_hand_level(asym=True)): the over-slide, with
        low=True also the low entry and then the grid search (under_box.plan_box_cspace). LIBERO-90 N-06."""
        from ..common.rotation import quat_xyzw_to_mat
        from ..primitives.pick_and_place.under_box import plan_box_cspace, plan_under_box
        hand_l = S.refine_hand_level(hand, ctx.env.sim, asym=True)
        boxes_l = S.tables_as_support(S.split_large(replace(ctx.scene, gripper=hand_l.gripper), keep={key}, max_extent=0.0))
        R0 = quat_xyzw_to_mat(ctx.scene.site_quat); prm = scaled(prm_u, ctx.var["speed"])
        plan_v, info_v = plan_under_box(boxes_l, hand_l, key, prm, c, ctx.var, R0, g, low=low, sim=ctx.env.sim)
        if plan_v is None and low:                                       # ... and the grid search (the reference dataset's entry over the box)
            plan_v, info_c = plan_box_cspace(boxes_l, hand_l, key, prm, c, ctx.var, R0, g, sim=ctx.env.sim)
            info_v = dict(info_v, cspace=info_c)
        return plan_v, info_v

    def _pan(self, ctx, key):
        """Handle grasp of a pan (insert.handle.raised_handle_grasp with the pan_* parameters), or None when no grip on the
        handle keeps the margins."""
        from ..primitives.insert.handle import raised_handle_grasp
        c = ctx.ctrl
        boxes = S.tables_as_support(S.refine_hand(S.split_large(ctx.scene, keep={key}, max_extent=0.0), ctx.env.sim))
        g, level = raised_handle_grasp(boxes, self.target, scaled(ctx.prm, ctx.var["speed"]), c.pan_insets, c.pan_depth, c.pan_palm_clear,
                                       c.pan_wall_margin, c.margin_levels, movable=_movable(ctx, self.target), skews=c.pan_skews,
                                       skew_extra=c.pan_skew_extra)
        if g is None:
            return None
        ctx.margin_level = level; ctx.grasp_kind = "pan_handle"; self.tkey = key
        ctx.prm = replace(ctx.prm, a_max=c.pan_a_max)                  # the pan's episode at its own acceleration limit (approach, place;
        # not with the box fallback)
        base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
        return plan_grasp(boxes, self.target, replace(base, palm_clear=c.pan_palm_clear), ctx.var, grasp=g)

    def _pan_root(self, ctx, key):
        """The handle gripped at its root (pick_and_place.pan_root, ctrl.pan_root), or None (ctx.pan_root_info says why)."""
        from ..primitives.pick_and_place.pan_root import plan_root
        c = ctx.ctrl; prm_keep = ctx.prm
        ctx.prm = replace(ctx.prm, a_max=c.pan_a_max)                  # the pan's episode at its own acceleration limit (as _pan)
        plan, info = plan_root(ctx, key, self.target)
        ctx.pan_root_info = info
        if plan is None:
            ctx.prm = prm_keep
            return None
        ctx.margin_level = 1.0; ctx.grasp_kind = "pan_root"; self.tkey = key
        ctx.lean_deg = float(info.get("lean_deg", 0.0))
        return plan

    def _pan_rim(self, ctx, key, boxes):
        """Rim grasp of a pan's wall (common.grasp_rim.rim_grasp_pose with the rim fitted at the wall top: the handle above it hides
        the rim from the fit at the body top, so the pan gets a box grasp across its wall at the handle's root, flagged infeasible),
        at full margins only; None otherwise."""
        from ..primitives.insert.handle import raised_handle, rim_top
        c = ctx.ctrl; B = ctx.scene.bodies[key]; rt = rim_top(B); hg = raised_handle(B)
        if rt is None or hg is None:
            return None
        idx = [i for i in range(len(B.geoms)) if i not in set(hg[2])]      # the wall without the handle: the handle's pieces skew the
        Bw = replace(B, corners=np.vstack([B.corners[8 * i: 8 * i + 8] for i in idx]), geoms=[B.geoms[i] for i in idx])   # rim circle fit
        wall = lambda Bk: replace(Bk, corners=Bw.corners, geoms=Bw.geoms, lo=Bw.corners.min(0), hi=Bw.corners.max(0))   # the target's own
        sc = S.tables_as_support(fine_planning_scene(ctx, ctx.scene, keep={key}, split=False))   # box without its handle: the palm must
        sc = replace(sc, bodies={**sc.bodies, key: wall(sc.bodies[key])})                       # clear the wall top, not the handle 25 cm
        obs = replace(boxes, bodies={**boxes.bodies, key: wall(boxes.bodies[key])})            # away on the other side
        prm = scaled(ctx.prm, ctx.var["speed"])
        g = rim_grasp_pose(sc, self.target,
                           replace(prm, palm_clear=c.rim_palm_clear), yaw_pref=ctx.var["yaw"], obstacles=obs, depth=c.rim_depth,
                           palm_clear=c.rim_palm_clear, base_xy=ctx._base_xy(), w_reach=c.rim_w_reach, reach_soft=c.rim_reach_soft,
                           w_far=c.rim_w_far, radius_bias=c.rim_radius_bias, snap_normals=c.rim_snap_normals, top=rt)
        u = np.asarray(hg[1], float)
        if g is None or not g.bounds.get("feasible", False) or float(np.dot(np.asarray(g.xy) - hg[0], u)) > np.cos(np.radians(45.0)) * \
                float(np.linalg.norm(np.asarray(g.xy) - hg[0])):                 # not at the handle's root
            return None
        ctx.margin_level = 1.0; ctx.grasp_kind = "rim"; self.tkey = key
        ctx.prm = replace(ctx.prm, a_max=c.pan_a_max)
        return plan_grasp(obs, self.target, replace(ctx.prm, palm_clear=c.rim_palm_clear), ctx.var, grasp=g)

    @staticmethod
    def _arm_path(ctx, plan, n: int = 15, every: int = 3) -> float:
        """Smallest clearance (m) of the wrist links (common.arm, contacts) over the approach's last n steps (every `every`-th and
        the grasp itself), the arm solved for each pose."""
        from ..common.arm import arm_clearance
        ks = sorted({len(plan.p) - 1} | set(range(max(0, len(plan.p) - 1 - n), len(plan.p), every)))
        return min(arm_clearance(ctx.env.sim, plan.p[k], plan.R[k], skip={plan.grasp.target}, contacts=True)[0] for k in ks)

    def _arm_nominal_depth(self, ctx, plan, boxes, key, level):
        """Option rim_arm_nominal_depth: when the arm's clearance over the approach's last steps (_arm_path) is under
        rim_arm_margin, the grasp is planned again at the nominal depth and then at the other admissible rim angles
        (rim_arm_tries); the first plan that keeps the margin is kept, else the one with the largest clearance."""
        c = ctx.ctrl
        if c.rim_arm_margin is None:
            return plan
        a0 = self._arm_path(ctx, plan)
        if a0 >= c.rim_arm_margin:
            return plan
        best = (a0, plan, (ctx.pitch_deg, ctx.pitch_info, ctx.lean_deg, ctx.lean_info))
        rec = [dict(deg=plan.grasp.bounds.get("rim_deg"), depth="varied" if self._grasp_u(ctx) is not None else "nominal", arm_mm=round(1000 * a0, 1))]
        variants = ([("nominal", ())] if self._grasp_u(ctx) is not None else [])
        excl = (plan.grasp.bounds.get("rim_deg"),)
        variants += [("alt", None)] * c.rim_arm_tries
        for kind, _ in variants:
            self._nominal_depth = True; self._exclude_degs = excl if kind == "alt" else ()
            try:
                base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
                g2, prm2 = self._grasp(ctx, boxes, key, base)
            finally:
                self._nominal_depth = False; self._exclude_degs = ()
            if g2.bounds.get("kind", "box") != "rim" or not g2.bounds.get("feasible", False):
                break
            plan2 = plan_grasp(boxes, self.target, prm2, ctx.var, grasp=g2)
            if c.rim_lean_deg > 0.0:
                self._lean(ctx, plan2)
            self._pitch(ctx, plan2, boxes)
            a2 = self._arm_path(ctx, plan2)
            rec.append(dict(deg=g2.bounds.get("rim_deg"), depth="nominal", arm_mm=round(1000 * a2, 1)))
            if a2 > best[0]:
                best = (a2, plan2, (ctx.pitch_deg, ctx.pitch_info, ctx.lean_deg, ctx.lean_info))
            if kind == "alt":
                excl = excl + (g2.bounds.get("rim_deg"),)
            if a2 >= c.rim_arm_margin:
                break
        a, plan_b, st = best
        ctx.pitch_deg, ctx.pitch_info, ctx.lean_deg, ctx.lean_info = st
        ctx.pitch_info = dict(ctx.pitch_info or {}, arm_path=rec)
        return plan_b

    def _lean(self, ctx, plan):
        """Lean the rim grasp's approach toward the robot base where an upright hand would stretch the arm (rim_lean_by): the
        site is at the fingertips, so the lean brings the wrist closer."""
        from ..primitives.pick_and_place import rim_pitch
        c = ctx.ctrl; v = np.asarray(plan.grasp.xy)[:2] - np.asarray(ctx._base_xy())[:2]; dist = float(np.linalg.norm(v))
        f = float(np.clip((dist - c.rim_lean_from) / max(c.rim_lean_full - c.rim_lean_from, 1e-6), 0.0, 1.0))
        ctx.lean_info = dict(dist=round(dist, 3))
        if c.rim_lean_by == "elbow":                                   # the elbow of the arm solved for the upright hand at the grasp
            import mujoco
            from ..common import scene as S
            from ..common.arm import solve
            m, d0 = S._raw(ctx.env.sim); d = mujoco.MjData(m); d.qpos[:] = d0.qpos; d.qvel[:] = 0.0
            err = solve(m, d, plan.p[-1], plan.R[-1])
            q4 = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_joint4")]])
            a, b = c.rim_lean_q4
            f = 1.0 if err > 0.002 else float(np.clip((q4 - a) / max(b - a, 1e-6), 0.0, 1.0))   # unreachable upright: full lean
            ctx.lean_info.update(q4=round(q4, 3), ik_err_mm=round(1000 * err, 1))
            if f < 1.0 and c.rim_lean_back > 0.0 and dist >= c.rim_lean_from and q4 > c.rim_lean_back_q4:
                back = self._carry_back(ctx, dist)                       # the carry heads back toward the base from a far grasp
                if back is not None:
                    ctx.lean_info["back_mm"] = round(1000 * back, 1)
                    if back >= c.rim_lean_back:
                        f = 1.0
        ctx.lean_deg = c.rim_lean_deg * f; ctx.lean_info["lean_deg"] = round(ctx.lean_deg, 2)
        if f > 0.0:
            plan.R = rim_pitch.pitched(plan.R, -v / dist, np.radians(ctx.lean_deg))   # kept through the carry

    def _nested_roll(self, ctx, plan, key):
        """S-06: roll the rim grasp toward the target's lean (its body z axis tipped from vertical), about the radial finger
        axis: the fingers follow the leaning wall at a side-rim grasp (the reference dataset: 0.6 x lean)."""
        from ..primitives.pick_and_place import rim_pitch
        import mujoco
        m, d = S._raw(ctx.env.sim)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)
        z = np.array(d.xmat[bid]).reshape(3, 3)[:, 2]
        rest_ax = None
        if getattr(ctx.ctrl, "nested_rest_axis", False):               # lean of the rest axis (nested_lean_axis)
            z, rest_ax = nested_lean_axis(np.array(d.xmat[bid]).reshape(3, 3))
        lean = float(np.degrees(np.arccos(np.clip(z[2], -1, 1))))
        tip = z[:2] / max(np.linalg.norm(z[:2]), 1e-9)                    # the target's axis tips toward +tip
        a = np.asarray(plan.grasp.finger_axis, float)[:2]; a = a / np.linalg.norm(a)
        t = np.array([-a[1], a[0]]); t = t if float(t @ tip) >= 0 else -t   # tangent toward the tip side
        deg = min(lean * ctx.ctrl.nested_roll_frac, ctx.ctrl.nested_tilt_max)
        # pitched(R, u, x): the hand's top leans toward +u, the fingertips toward -u; the fingers must follow the wall:
        # fingertips toward -tip (the wall's foot lies opposite the tip)
        if deg > 0.0:
            plan.R = rim_pitch.pitched(plan.R, t, np.radians(deg))
        ctx.nested_info = dict(lean_deg=round(lean, 1), roll_deg=round(deg, 1), tip_az=int(np.degrees(np.arctan2(tip[1], tip[0]))))
        if rest_ax is not None:
            ctx.nested_info["rest_axis"] = "xyz"[rest_ax]
        ctx.nested_geom = dict(lean=np.radians(lean), tip=tip, axis=np.cross([0.0, 0.0, 1.0], np.r_[t, 0.0]))   # (place_on.nested_lift)
        ctx.pitch_info = dict(ctx.pitch_info or {}, nested=ctx.nested_info)

    @staticmethod
    def _carry_back(ctx, dist: float):
        """How much closer to the robot base (m, horizontal) the destination is than the grasp point at `dist`; None when the
        destination is unknown. A rim grasp near full reach that carries back toward the base stretches the arm to the elbow's
        limit in the lift and the carry stalls (LIBERO-90 N-85)."""
        from .place_on import resolve_destination
        dest = getattr(ctx, "dest", None)
        if not dest:
            return None
        try:
            _, xy, _, _ = resolve_destination(ctx.env, ctx.scene, dest)
        except (KeyError, ValueError):
            return None
        return float(dist - np.linalg.norm(np.asarray(xy)[:2] - np.asarray(ctx._base_xy())[:2]))

    def _pitch(self, ctx, plan, boxes):
        """Pitch the rim grasp's approach to the wall's flare (rim_pitch.py)."""
        from ..common.grasp_rim import rim_points
        from ..common.rotation import quat_xyzw_to_mat
        from ..common.scene import Q_OPEN
        from ..primitives.pick_and_place import rim_pitch
        c = ctx.ctrl; g = plan.grasp; B = ctx.scene.bodies[g.target]
        _, _, centre, _ = rim_points(B, float(B.hi[2]))
        flare = rim_pitch.wall_flare(B, centre, g.finger_axis[:2], float(B.hi[2]))
        if flare is None or np.degrees(flare) * c.rim_pitch_frac < c.rim_pitch_step:
            ctx.pitch_info = dict(flare_deg=(None if flare is None else round(float(np.degrees(flare)), 1)), pitch_deg=0.0)
            return
        gaps = rim_pitch._gaps(plan.T, boxes.pad_gap + 2 * max(0.0, Q_OPEN - boxes.finger_q), g.contact_width or g.width,
                               c.close_profile, c.close_rate)
        arm = None
        if c.rim_arm_margin is not None:                                # the wrist links at the pitched grasp (common.arm)
            from ..common.arm import arm_clearance
            arm = lambda p, R: arm_clearance(ctx.env.sim, p, R, skip={g.target}, contacts=True)
        Rs, ctx.pitch_deg, ctx.pitch_info = rim_pitch.choose(plan, boxes, g.target, quat_xyzw_to_mat(ctx.scene.site_quat), flare,
                                                             c.rim_pitch_frac, c.rim_pitch_max, c.rim_pitch_step, c.rim_pitch_clear, c.rim_pitch_floor, gaps,
                                                             arm=arm, arm_margin=c.rim_arm_margin or 0.0)
        if g.bounds.get("support_floor") is not None and ctx.pitch_deg < c.support_pitch_min:   # floor-limited (elevated support):
            from ..common.timing import mj                                 # raise the grasp so the pitched outer fingertip keeps the floor
            s = mj(np.arange(len(plan.p)) / max(len(plan.p) - 1, 1))
            for dz in c.support_pitch_raise:
                P2 = plan.p.copy(); P2[:, 2] += dz * s
                Rs2, deg2, info2 = rim_pitch.choose(replace(plan, p=P2), boxes, g.target, quat_xyzw_to_mat(ctx.scene.site_quat), flare,
                                                    c.rim_pitch_frac, c.rim_pitch_max, c.rim_pitch_step, c.rim_pitch_clear, c.rim_pitch_floor,
                                                    gaps, arm=arm, arm_margin=c.rim_arm_margin or 0.0)
                if deg2 >= c.support_pitch_min:
                    plan.p = P2; Rs, ctx.pitch_deg, ctx.pitch_info = Rs2, deg2, dict(info2, raise_mm=round(1000 * dz, 1))
                    break
        plan.R = Rs

    @staticmethod
    def aligned(p, gap, g, c):
        """Close-command gate: within 6 mm of the grasp point; for the grasp under an overhang within 6 mm of the slide line
        (the pads then meet the wall as the hand arrives: the hand closes on the move)."""
        if g.bounds.get("level") and g.bounds.get("pre") is not None:   # shelf level pinch (shelf_level.py): on the
            a, b = np.asarray(g.bounds["pre"], float), np.r_[np.asarray(g.xy, float)[:2], g.z]   # straight entry line, within
            d = b - a; t = float(np.clip((p - a) @ d / max(float(d @ d), 1e-9), 0.0, 1.0))      # shelf_level_close_d of the grasp
            return (float(np.linalg.norm(p - (a + t * d))) < float(getattr(c, "shelf_level_close_lat", 0.006))
                    and float(np.linalg.norm(b - p)) < float(getattr(c, "shelf_level_close_d", 0.0)))   # (close on the move)
        if g.bounds.get("kind") == "rim_under" and g.bounds.get("pre") is not None:
            a, b = np.asarray(g.bounds["pre"])[:2], np.asarray(g.xy); d = b - a
            t = float(np.clip((p[:2] - a) @ d / max(float(d @ d), 1e-9), 0.0, 1.0))
            return float(np.linalg.norm(p[:2] - (a + t * d))) < 0.006 and abs(p[2] - g.z) < 0.010
        tol = float(getattr(c, "close_align_rim", 0.0) or 0.0)     # a wider gate for a rim grasp (S-09)
        if tol <= 0.0 or not str(g.bounds.get("kind", "box")).startswith("rim"):
            tol = 0.006
        return float(np.linalg.norm(p[:2] - g.xy)) < tol

    @staticmethod
    def _loose_support(ctx, key):
        """The movable object (not a fixture / table) the target rests nested in (its bottom >= 3 mm below the object's top, so
        the two are coupled sideways: a bowl in a ramekin's rim, S-06, 12.6 mm; closing on the bowl drags the ramekin), or
        None. A bowl lying flat on a cookie box (S-04, 0 mm) is not nested."""
        e = inner_env(ctx.env, "objects_dict")
        objects = {S.find_body(ctx.scene, n) for n in getattr(e, "objects_dict", {})}
        B = ctx.scene.bodies[key]
        for k, O in ctx.scene.bodies.items():
            if k == key or k not in objects:
                continue
            nested = -0.030 <= B.lo[2] - O.hi[2] <= -0.003 and O.lo[2] < B.lo[2] - 0.005
            if nested and np.all(B.lo[:2] < O.hi[:2]) and np.all(O.lo[:2] < B.hi[:2]):
                return k
        return None

    @staticmethod
    def _flat_support(ctx, key, pad):
        """(root name, top z) of the body the target stands on when it can serve as a floor: not a table (already the support),
        its top within 5 mm of the target's bottom and nothing of it higher, its xy extent covering the target's footprint
        grown by `pad` on every side; else None."""
        sc = ctx.scene; B = sc.bodies[key]
        for k, O in sc.bodies.items():
            if k == key or "table" in S.owner(k):
                continue
            if abs(float(O.hi[2]) - float(B.lo[2])) <= 0.005 and np.all(O.lo[:2] <= B.lo[:2] - pad) and np.all(O.hi[:2] >= B.hi[:2] + pad):
                return S.owner(k), float(O.hi[2])
        return None

    @staticmethod
    def _flat_support_part(boxes, key, pad, movable=()):
        """_flat_support on the split planning scene (one body per collision geom, '<body>#<i>'): (part key, top z) of a
        fixture geom the target stands on (top within 5 mm of the target's bottom, xy covering its footprint + pad; no
        table, no part of a movable object: `movable` = their root names), else None. A thin part (<= 2 mm) the target
        stands through also qualifies and wins as the higher top."""
        B = boxes.bodies[key]; best = None
        for k, O in boxes.bodies.items():
            if k == key or "#" not in k or "table" in S.owner(k) or S.owner(k) == S.owner(key) or S.owner(k) in movable:
                continue
            on = abs(float(O.hi[2]) - float(B.lo[2])) <= 0.005
            through = (float(O.hi[2] - O.lo[2]) <= 0.002 and float(O.lo[2]) >= float(B.lo[2]) - 1e-4   # a thin plate the target
                       and float(O.hi[2] - B.lo[2]) <= 0.010 and float(B.hi[2]) > float(O.hi[2]))    # stands through
            if (on or through) and np.all(O.lo[:2] <= B.lo[:2] - pad) and np.all(O.hi[:2] >= B.hi[:2] + pad):
                if best is None or float(O.hi[2]) > best[1]:
                    best = (k, float(O.hi[2]))
        return best

    def _grasp(self, ctx, boxes, key, base, support=None):
        """(grasp, planning parameters): a box grasp when it fits (ctrl.grasp 'auto' / 'box'), else a rim grasp. `support`:
        (root name, top z) of an elevated flat support that serves as the floor (rim_on_support)."""
        c = ctx.ctrl
        prm = scaled(base, ctx.var["speed"])
        g = None
        u_dz = None if getattr(self, "_nominal_depth", False) else self._grasp_u(ctx)
        if c.grasp in ("auto", "box"):
            g = grasp_pose(boxes, self.target, prm, yaw_pref=ctx.var["yaw"], depth_u=u_dz if getattr(prm, "low_box_depth", ()) else None)
            if c.grasp == "auto" and not g.bounds.get("feasible", False):
                g = None
            if g is not None and u_dz is not None and "low_box_depth_mm" not in g.bounds:   # (low_box_depth draws its own depth)
                g = self._vary_box_height(ctx, g, boxes, prm, u_dz)
        if g is None and c.grasp in ("auto", "rim"):
            depth = c.rim_depth if u_dz is None else c.rim_depth + float(np.interp(u_dz, (-1.0, 1.0), c.rim_depth_var))
            axis = None
            if getattr(ctx, "contain", False) and getattr(c, "contain_mode", "drop") in ("slide", "wedge"):
                from .scenes import drawer_frame                             # into a drawer by sliding: fingers across its width
                fr = drawer_frame(ctx.env, ctx.dest)
                axis = fr[4] if fr is not None else None
            rim_sc = S.tables_as_support(fine_planning_scene(ctx, ctx.scene, keep={key}, split=False))
            if support is not None:
                rim_sc = replace(rim_sc, bodies={k: B for k, B in rim_sc.bodies.items() if S.owner(k) != support[0] and k != support[0]},
                                 support_z=max(rim_sc.support_z, support[1]))
            rim = lambda ax: rim_grasp_pose(rim_sc, self.target,
                               replace(prm, palm_clear=c.rim_palm_clear), yaw_pref=ctx.var["yaw"], obstacles=boxes, depth=depth,
                               palm_clear=c.rim_palm_clear, base_xy=ctx._base_xy(), w_reach=c.rim_w_reach, reach_soft=c.rim_reach_soft, w_far=c.rim_w_far, radius_bias=c.rim_radius_bias,
                               snap_normals=c.rim_snap_normals, axis_pref=ax, axis_tol=c.slide_axis_tol,
                               handle_clear=c.rim_handle_clear, handle_offsets=c.rim_handle_offsets, w_offset=c.rim_w_offset, handle_w_rot=c.rim_handle_w_rot,
                               **({"exclude_degs": self._exclude_degs} if getattr(self, "_exclude_degs", ()) else {}),
                               **({"finger_cloud": S.finger_cloud(rim_sc, ctx.env.sim)} if getattr(c, "rim_oblique_mesh", False) else {}),
                               **({"raise_max": c.rim_raise_max, "w_raise": c.rim_w_raise} if getattr(self, "_raise", False) else {}))
            g = rim(axis) if axis is not None else None
            if g is None or not g.bounds.get("feasible", False):
                g = rim(None)
            tr = tuple(getattr(c, "rim_turn_relief", ()) or ())
            if len(tr) == 2 and g is not None and g.bounds.get("feasible", False) and abs(float(np.degrees(g.yaw_delta))) > float(tr[0]) \
                    and axis is None:                                  # rim_turn_relief: a large turn chosen again, clearance cheaper
                prm_r = replace(prm, w_clear_rim=float(tr[1]))
                g2 = rim_grasp_pose(rim_sc, self.target, replace(prm_r, palm_clear=c.rim_palm_clear), yaw_pref=ctx.var["yaw"], obstacles=boxes,
                                    depth=depth, palm_clear=c.rim_palm_clear, base_xy=ctx._base_xy(), w_reach=c.rim_w_reach,
                                    reach_soft=c.rim_reach_soft, w_far=c.rim_w_far, radius_bias=c.rim_radius_bias,
                                    snap_normals=c.rim_snap_normals, axis_pref=None, axis_tol=c.slide_axis_tol,
                                    handle_clear=c.rim_handle_clear, handle_offsets=c.rim_handle_offsets, w_offset=c.rim_w_offset,
                                    handle_w_rot=c.rim_handle_w_rot,
                                    **({"exclude_degs": self._exclude_degs} if getattr(self, "_exclude_degs", ()) else {}),
                                    **({"finger_cloud": S.finger_cloud(rim_sc, ctx.env.sim)} if getattr(c, "rim_oblique_mesh", False) else {}))
                if g2 is not None and g2.bounds.get("feasible", False):
                    g = g2
            if g is not None and c.rim_fold_q4 is not None and g.bounds.get("feasible", False):
                g = self._unfold(ctx, g, rim_sc, prm, c, depth, boxes)
            if g is not None:
                return g, replace(base, palm_clear=c.rim_palm_clear)
        if g is None:
            g = grasp_pose(boxes, self.target, prm, yaw_pref=ctx.var["yaw"])
        return g, base

    @staticmethod
    def _bp_palm(ctx, key):
        """ctrl.bp_palm_clear (bowl on a plate): the target rests on a low movable support (lift_off detection, support
        height < bp_support_h): rim_palm_clear raised to bp_palm_clear for this pick; recorded in lift_off.bp_palm_clear_mm."""
        sup = getattr(ctx, "lift_off_support", None)
        if not sup or sup not in ctx.scene.bodies:
            return
        O = ctx.scene.bodies[sup]
        if float(O.hi[2] - O.lo[2]) >= float(ctx.ctrl.bp_support_h):
            return
        v = max(float(ctx.ctrl.rim_palm_clear), float(ctx.ctrl.bp_palm_clear))
        ctx.ctrl = replace(ctx.ctrl, rim_palm_clear=v)
        if isinstance(getattr(ctx, "lift_off_info", None), dict):
            ctx.lift_off_info["bp_palm_clear_mm"] = round(1000 * v, 1)

    def _unfold(self, ctx, g, rim_sc, prm, c, depth, boxes):
        """A rim grasp close to the robot base whose elbow (robot0_joint4 solved for the upright hand at the grasp) is folded past
        rim_fold_q4: the rim angle chosen again with the reach beyond the object's centre rewarded (rim_fold_w_reach < 0), kept
        when it is feasible and its elbow opens by rim_fold_gain (LIBERO-90 N-65). Records rim_fold."""
        import mujoco
        from ..common.approach import orientation_target
        from ..common.arm import solve
        from ..common.rotation import quat_xyzw_to_mat
        m, d0 = S._raw(ctx.env.sim)
        R0 = quat_xyzw_to_mat(ctx.scene.site_quat)
        jq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_joint4")]

        def q4(gr):
            d = mujoco.MjData(m); d.qpos[:] = d0.qpos; d.qvel[:] = 0.0
            err = solve(m, d, np.r_[gr.xy, gr.z], orientation_target(R0, gr.yaw_delta, ctx.prm.level))
            return float(d.qpos[jq]), float(err)
        q0, e0 = q4(g)
        ctx.rim_fold = dict(q4=round(q0, 3))
        if q0 >= c.rim_fold_q4:
            return g
        g2 = rim_grasp_pose(rim_sc, self.target, replace(prm, palm_clear=c.rim_palm_clear), yaw_pref=ctx.var["yaw"], obstacles=boxes,
                            depth=depth, palm_clear=c.rim_palm_clear, base_xy=ctx._base_xy(), w_reach=c.rim_fold_w_reach,
                            reach_soft=c.rim_reach_soft, w_far=c.rim_w_far, radius_bias=c.rim_radius_bias, snap_normals=c.rim_snap_normals)
        if g2 is None or not g2.bounds.get("feasible", False):
            ctx.rim_fold.update(alt=None); return g
        q2, e2 = q4(g2)
        ctx.rim_fold.update(alt_q4=round(q2, 3), alt_deg=g2.bounds.get("rim_deg"), deg=g.bounds.get("rim_deg"))
        if q2 >= q0 + c.rim_fold_gain and e2 < 0.002:
            ctx.rim_fold["used"] = True
            return g2
        return g

    @staticmethod
    def _grasp_u(ctx):
        """Grasp-height variation draw in [-1, 1] for a varied plan (its own generator from the variation seed, so the
        common.variation draws stay as they are), None for the nominal plan."""
        if ctx.var.get("seed") is None:
            return None
        return float(np.random.default_rng([int(ctx.var["seed"]), 0x6A5]).uniform(-1.0, 1.0))

    @staticmethod
    def _vary_box_height(ctx, g, boxes, prm, u_dz):
        """Box grasp height drawn (u_dz in [-1, 1]) over the part of g.z + grasp_dz_var that keeps its lower bounds (finger tips
        over the support, palm over the object top) and the fingers grasp_var_overlap below the top, at a height whose gripper
        clearance (common.profile.required_z) still holds; otherwise the grasp is kept."""
        from ..common.profile import required_z
        c = ctx.ctrl; b = g.bounds
        lo = max(g.z + c.grasp_dz_var[0], b["z_floor"], b["z_palm"])
        hi = min(g.z + c.grasp_dz_var[1], max(g.z, g.top - ctx.scene.tip_dz - c.grasp_var_overlap))   # never up to a shallow grip
        lo, hi = min(lo, g.z), max(hi, g.z)
        z = lo + 0.5 * (u_dz + 1.0) * (hi - lo)                 # the draw spans the admissible range
        if abs(z - g.z) < 1e-4 or required_z(boxes, g, g.xy, g.finger_axis[:2], prm)[0] > z + 1e-6:
            return g
        g2 = replace(g, z=float(z), z_pre=float(max(z, g.top + prm.margin_z - ctx.scene.tip_dz)),
                     bounds=dict(b, z_varied_mm=round(1000 * (z - g.z), 1), finger_overlap=float(g.top - (z + ctx.scene.tip_dz))))
        return g2


class KnobGrasp:
    """turn_on_off's grasp target: the knob's ridge (knob.knob_grasp), the approach axis leaned back toward the robot base
    near the base. Close when aligned across the ridge only (the ridge is long). Records ctx.knob, ctx.lean."""

    def __init__(self, target: str):
        self.target = target; self.tkey = None

    def plan(self, ctx):
        from ..primitives.turn_on_off.knob import find_knob, knob_grasp, knob_scene
        ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        ctx.knob = find_knob(ctx.env, self.target)
        sc = S.tables_as_support(S.refine_hand(knob_scene(ctx.scene, ctx.knob), ctx.env.sim))
        _, d = S._raw(ctx.env.sim)
        g = knob_grasp(sc, ctx.knob, scaled(ctx.prm, ctx.var["speed"]), offset=ctx.ctrl.grip_offset, base_xy=d.xpos[ctx.body_id("robot0_base")][:2])
        if not g.bounds["feasible"] and getattr(ctx.ctrl, "side_fallback", False):
            # the preferred side (away from the base) is not clear of the fixture: a knob that is already on (LIBERO-90
            # "turn off the stove") turns the ridge so that the far finger hangs over the burner plate; grasp on the
            # base side instead
            g2 = knob_grasp(sc, ctx.knob, scaled(ctx.prm, ctx.var["speed"]), offset=ctx.ctrl.grip_offset, base_xy=d.xpos[ctx.body_id("robot0_base")][:2], flip=True)
            if g2.bounds["feasible"]:
                g = g2
        if getattr(ctx.ctrl, "wrist_guard", False):
            g = self._wrist_guard(ctx, sc, g, d.xpos[ctx.body_id("robot0_base")][:2])
        kp_ = tuple(getattr(ctx.ctrl, "knob_perturb", ()) or ())
        if any(kp_):                                                     # test only: the grasp shifted (along the ridge, across it, z; m)
            u = np.asarray(g.finger_axis[:2], float); u = u / np.linalg.norm(u); t = np.array([-u[1], u[0]])
            g.xy = np.asarray(g.xy, float) + kp_[0] * t + kp_[1] * u; g.z = float(g.z) + kp_[2]; g.bounds["perturb"] = list(kp_)
        plan = plan_grasp(sc, "knob", ctx.prm, ctx.var, grasp=g)
        ctx.lean = self._lean(ctx, plan, g.xy, d.xpos[ctx.body_id("robot0_base")][:2])
        self.tkey = next(k for k, B in ctx.scene.bodies.items() if set(ctx.knob.geoms) & set(B.geoms))   # root body of the fixture
        return plan

    @staticmethod
    def _wrist_guard(ctx, sc, g, base_xy):
        """Take the other half-turn of the ridge pinch when the preferred one and the planned turn would drive joint 7
        past its limit (less wrist_margin) and the other one does not (knob.wrist_plan). The four-suite knobs start at
        q = 0 and turn on (+0.9 rad): their preferred half-turn always fits, so they never switch."""
        import mujoco
        from ..primitives.turn_on_off.knob import J7_LIMIT, knob_grasp, wrist_plan
        c = ctx.ctrl; kn = ctx.knob; on = getattr(ctx, "on", True)
        m, d = S._raw(ctx.env.sim)
        j7 = float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot0_joint7")]])
        turn = c.turn_scale * ((kn.on_min - kn.q + c.turn_margin) if on else (kn.off_max - kn.q - c.turn_margin))
        p0 = ctx.scene.site_pos[:2] - base_xy
        lim = J7_LIMIT - c.wrist_margin

        def excess(gg):
            q = np.asarray(gg.xy) - base_xy
            az = float(np.arctan2(q[1], q[0]) - np.arctan2(p0[1], p0[0]))
            a, e = wrist_plan(j7, gg.yaw_delta, az, turn)
            gg.bounds.update(j7_pred=[j7, a, e])
            return max(0.0, abs(a) - lim, abs(e) - lim)
        if excess(g) <= 0:
            return g
        g2 = knob_grasp(sc, kn, scaled(ctx.prm, ctx.var["speed"]), offset=c.grip_offset, base_xy=base_xy,
                        flip=bool(g.bounds.get("flipped")), alt_yaw=True)
        return g2 if (g2.bounds["feasible"] or not g.bounds["feasible"]) and excess(g2) < excess(g) else g

    @staticmethod
    def _lean(ctx, plan, xy, base_xy) -> float:
        """Lean the approach axis back toward the robot base near the base (the arm cannot hold a vertical hand
        0.25 m from its base, G-08). The plan's
        orientation is re-interpolated to the leaned goal with the same time law (rotation about the horizontal
        axis perpendicular to the base direction)."""
        from ..common.rotation import log_rot, rodrigues
        from ..common.timing import mj
        c = ctx.ctrl; dist = float(np.linalg.norm(np.asarray(xy) - base_xy))
        f = float(np.clip((c.lean_from - dist) / max(c.lean_from - c.lean_full, 1e-6), 0.0, 1.0))
        ang = np.radians(c.lean_deg) * f
        if ang <= 0:
            return 0.0
        dirn = (np.asarray(xy) - base_xy) / max(dist, 1e-9)
        ax = np.array([-dirn[1], dirn[0], 0.0])                          # horizontal, perpendicular to the base direction
        # fingertips toward the base: rotate the approach axis (site z, pointing down) toward -dirn
        P, R = plan.p, plan.R
        Rg = rodrigues(ax * -ang) @ R[-1]
        if float((Rg[:, 2][:2]) @ dirn) > 0:                             # wrong sense: tip moved away from the base
            Rg = rodrigues(ax * ang) @ R[-1]
        w = log_rot(Rg @ R[0].T); u = np.linspace(0, 1, len(R)) if len(R) > 1 else np.zeros(1)
        prog = np.array([float(np.linalg.norm(log_rot(Rk @ R[0].T))) for Rk in R]); tot = prog[-1]
        frac = prog / tot if tot > 1e-6 else mj(u)
        plan.R = np.stack([rodrigues(w * x) @ R[0] for x in frac])
        return float(np.degrees(ang))

    @staticmethod
    def touch_width(g):
        return g.contact_width

    @staticmethod
    def aligned(p, gap, g, c):
        u = g.finger_axis[:2]; tol = max(0.003, 0.5 * (gap - g.contact_width) - c.align_margin)
        return abs(float((p[:2] - g.xy) @ u)) < tol                     # across the ridge only: the ridge is long


class HandleGrasp:
    """insert's grasp target: the object's handle (insert.handle.handle_grasp), margins shrunk only when nothing fits."""

    def __init__(self, target: str):
        self.target = target

    def plan(self, ctx):
        from ..primitives.insert.handle import handle_grasp
        ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        key = S.find_body(ctx.scene, self.target)
        boxes = S.tables_as_support(S.refine_hand(S.split_large(ctx.scene, keep={key}, max_extent=0.0), ctx.env.sim))
        from ..primitives.insert.handle import raised_handle, raised_handle_grasp
        if raised_handle(ctx.scene.bodies[key]) is not None:              # a pan's handle (LIBERO-90): the first grip along it that
            c = ctx.ctrl                                                 # keeps the margins (the mug's grasp below is unchanged)
            g, level = raised_handle_grasp(boxes, self.target, scaled(ctx.prm, ctx.var["speed"]), c.pan_insets, c.handle_depth, c.palm_clear,
                                           c.wall_margin, movable=_movable(ctx, self.target))
            if g is not None:
                ctx.margin_level = level; ctx.raised = True
                ctx.prm = replace(ctx.prm, a_max=c.pan_a_max)          # the pan's episode at its own acceleration limit (approach, carry)
                base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
                return plan_grasp(boxes, self.target, replace(base, palm_clear=c.palm_clear), ctx.var, grasp=g)
        g = None
        for level in (1.0, 0.6, 0.3):
            base = replace(ctx.prm, margin_xy=ctx.prm.margin_xy * level, margin_z=ctx.prm.margin_z * level)
            g = handle_grasp(boxes, self.target, scaled(base, ctx.var["speed"]), ctx.ctrl)
            if g is None:
                raise NotImplementedError(f"insert: {self.target} has no handle")
            if g.bounds["feasible"]:
                break
        ctx.margin_level = level
        return plan_grasp(boxes, self.target, replace(base, palm_clear=ctx.ctrl.palm_clear), ctx.var, grasp=g)

    @staticmethod
    def touch_width(g):
        return g.contact_width

    @staticmethod
    def contact_after(c):
        return 0.0


class TiltedHandleGrasp:
    """insert's tilted handle grasp (primitives/insert/tilted.py): the hand tilted about the finger axis toward the object from
    the approach on, so that the carry into the enclosure needs no push-in. Falls back to HandleGrasp (vertical) when the
    handle does not face the opening or no candidate keeps the margins; records ctx.tilted (bool) and ctx.tilt_info."""

    def __init__(self, target: str, dest: str):
        self.target, self.dest = target, dest

    def plan(self, ctx):
        from ..primitives.insert.tilted import plan_grasp_tilted
        ctx.scene = S.snapshot(ctx.env.sim, finger_q=float(ctx.obs["robot0_gripper_qpos"][0]))
        plan, ctx.tilt_info = plan_grasp_tilted(ctx, self.target, self.dest, ctx.ctrl, scaled(ctx.prm, ctx.var["speed"]))
        ctx.tilted = plan is not None
        if plan is None:
            return HandleGrasp(self.target).plan(ctx)
        ctx.margin_level = 1.0
        return plan

    @staticmethod
    def touch_width(g):
        return g.contact_width

    @staticmethod
    def contact_after(c):
        return float(getattr(c, "tilt_contact_after", 0.0) or 0.0)    # option (0 = off): pad contact this many steps late

    @staticmethod
    def aligned(p, gap, g, c):
        """Close-command gate. Tilted: within 6 mm of the grasp point across the approach axis (the hand lags along the
        diagonal move in and catches up while the pads close, as the vertical approach lags in z, which its xy gate ignores).
        Vertical fallback: approach_pick's default (xy within 6 mm)."""
        if g.bounds.get("kind") != "handle_tilted":
            return float(np.linalg.norm(p[:2] - g.xy)) < 0.006
        a = np.asarray(g.bounds["approach_axis"], float); e = np.asarray(p, float) - np.r_[g.xy, g.z]
        return float(np.linalg.norm(e - a * float(e @ a))) < c.tilt_close_tol and float(e @ a) > -c.tilt_close_lag
