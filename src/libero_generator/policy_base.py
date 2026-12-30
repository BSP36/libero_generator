"""Base class of the policies: primitive tasks (skills.base.SkillChain) and the sequence composer.

A primitive policy has the policy interface (`reset`, `get_action`) and is run by the oracle's episode
loop (EpisodeOracle.run_policy). It may read privileged simulator state, but it only emits ordinary
OSC_POSE delta actions, which the oracle records: that sequence is the demonstration. Subclasses implement

    setup(obs)            snapshot the world and plan (first call, after the settle steps)
    update(k, p, R, gap)  advance the phase machine
    reference(k)          (p_ref[k], p_ref[k+1], R_ref[k], R_ref[k+1])
    gripper(k, p, gap)    gripper command (+1 close / -1 open)
    summary()             primitive-specific record for result.json

and set `self.tkey` (root body of the manipulated object) in setup. The base class provides tracking
(common.control), float32 rounding, per-step logging and optional rendering for the viewer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import scene as S
from .common.control import Gains, Tracker, as_stored
from .common.rotation import log_rot


@dataclass
class StepLog:
    k: int
    phase: str
    p: np.ndarray
    p_ref: np.ndarray
    rot_err_deg: float
    action: np.ndarray
    gap: float
    q_finger: float
    target_pos: np.ndarray
    pad_contacts: int
    other_contacts: list
    clearance: float
    floor_clearance: float


class PrimitivePolicy:
    name = "base"

    def __init__(self, env, prm, ctrl, render: tuple | None = (512, 512), cameras=("agentview", "robot0_eye_in_hand")):
        self.env, self.prm, self.ctrl = env, prm, ctrl
        self.render_size, self.cameras = render, cameras
        self.reset()

    # ---- policy interface ------------------------------------------------------------------
    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        self.k = 0; self.ready = False; self.phase = "start"
        self.log: list[StepLog] = []; self.frames = {c: [] for c in self.cameras}
        c = self.ctrl                                                      # rot_kr > 0: LIBERO-90 gain (runtime/suite_options.py)
        self.tracker = Tracker(Gains(c.g_rot, c.rho_rot, c.kp, c.rot_kr if getattr(c, "rot_kr", -1.0) > 0 else c.kr))
        self._kr_sched = getattr(c, "rot_kr", -1.0) > 0 and getattr(c, "rot_kr_w_lo", 0.0) > 0
        self._w_ref: list[float] = []
        self._reset()

    def get_action(self, obs: dict) -> np.ndarray:
        sim = self.env.sim
        if not self.ready:
            self._setup_common()
            self.setup(obs); self.ready = True
            self._setup_logging()
        k = self.k
        p, Rn = self._site()
        m, d = S._raw(sim)
        _, gap = S.pad_state(m, d)
        self.obs = obs
        self.update(k, p, Rn, gap)
        pr, pr1, Rr, Rr1 = self.reference(k)
        _, _, Rm, _ = self.reference(k - 1) if k > 0 else (pr, None, Rr, None)
        if self._kr_sched:
            self._schedule_kr(Rr, Rr1)
        a = np.zeros(7)
        a[:6] = as_stored(self.tracker.action(pr, pr1, Rr, Rr1, Rm, p, Rn))
        a[6] = self.gripper(k, p, gap)
        self._log(k, p, Rn, pr, Rr, a, gap, obs, d)
        self.k += 1
        return a

    def _schedule_kr(self, Rr, Rr1):
        """LIBERO-90 (rot_kr with rot_kr_w_lo > 0, runtime/suite_options.py): the raised rotation feedback only while the reference
        does not turn. Target gain rot_kr while the largest planned rate over the last rot_kr_hold steps (and this one) is at most
        rot_kr_w_lo (rad/step), kr from rot_kr_w_hi, linear between; the gain follows the target at rot_kr_rate per step. During a
        planned turn the lag is the feed-forward's, and a stiff correction of it drives the yaw action into its clip or presses a laid
        object into the drawer floor."""
        c = self.ctrl; g = self.tracker.g
        self._w_ref.append(float(np.linalg.norm(log_rot(Rr1 @ Rr.T))))
        m = max(self._w_ref[-(c.rot_kr_hold + 1):])
        if m <= c.rot_kr_w_lo:
            target = c.rot_kr
        elif m >= c.rot_kr_w_hi:
            target = c.kr
        else:
            target = c.kr + (c.rot_kr - c.kr) * (c.rot_kr_w_hi - m) / (c.rot_kr_w_hi - c.rot_kr_w_lo)
        if g.kr != target:
            g.kr = g.kr + c.rot_kr_rate * (target - g.kr) if abs(target - g.kr) > 1e-4 else target

    # ---- subclass hooks ------------------------------------------------------------------------
    def _reset(self): ...
    def setup(self, obs): raise NotImplementedError
    def update(self, k, p, R, gap): raise NotImplementedError
    def reference(self, k): raise NotImplementedError
    def gripper(self, k, p, gap) -> float: raise NotImplementedError
    def summary(self) -> dict: return {}
    def result_fields(self, L: dict, n_int: int, done_step: int | None) -> dict: return dict(steps=dict(done=done_step, interest=n_int))
    def log_arrays(self) -> dict: return {}

    def upright_exempt(self) -> dict:
        """{object name: reason} of targets the toppled rule of the acceptance (runtime/upright.py) does not
        judge in this run: the held object when the episode ends with it still in the gripper (grasped, never released: the
        done came during the carry, e.g. G-06's plate hanging from its rim at 70 deg; it was never put down, so it cannot have
        toppled), plus what a primitive turns over on purpose (overrides add a planned lay / pitched insert)."""
        t = getattr(self, "target", None)
        if t and getattr(self, "grasped_at", None) is not None and getattr(self, "released_at", None) is None:
            return {t: "held in the gripper at the end (never released)"}
        return {}

    # ---- helpers ---------------------------------------------------------------------------
    def _setup_common(self):
        import mujoco
        m, _ = S._raw(self.env.sim)
        self._site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")

    def _site(self):
        _, d = S._raw(self.env.sim)
        return d.site_xpos[self._site_id].copy(), d.site_xmat[self._site_id].reshape(3, 3).copy()

    def body_id(self, name: str) -> int:
        import mujoco
        m, _ = S._raw(self.env.sim)
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

    def _setup_logging(self):
        sim = self.env.sim; m, _ = S._raw(sim)
        self.g_grip = S.gripper_collision_geoms(sim)
        held = set(getattr(self, "touch_keys", None) or {self.tkey})        # a carried stack: its nested objects are held too
        self.g_other = [g for k, B in self.scene.bodies.items() if k not in held for g in B.geoms]
        self.g_floor = [g for g in range(m.ngeom) if m.geom_type[g] == S.PLANE]
        self.other_keys = {k for k in self.scene.bodies if k not in held}
        self._tb = self.body_id(self.tkey)
        if self.render_size:
            from robosuite.utils.camera_utils import get_camera_transform_matrix
            w, h = self.render_size
            self.cam_matrix = get_camera_transform_matrix(sim, "agentview", h, w)

    def _render(self):
        if not self.render_size:
            return
        w, h = self.render_size
        for c in self.cameras:
            im = self.env.sim.render(width=w if c == "agentview" else w // 2, height=h if c == "agentview" else h // 2, camera_name=c)
            self.frames[c].append(np.ascontiguousarray(im[::-1]))

    def _log(self, k, p, Rn, pr, Rr, a, gap, obs, d):
        """Privileged, read-only per-step record (clearances, contacts, object pose) for checks and the viewer."""
        sim = self.env.sim
        active = self.phase != "done" or (self.log and self.log[-1].phase != "done")
        clr = S.min_clearance(sim, self.g_grip, self.g_other) if active else np.nan
        fl = S.min_clearance(sim, self.g_grip, self.g_floor) if active else np.nan
        cont = S.contacts_with(sim, {self.tkey})
        other = sorted({b for _, b, _ in S.contacts_with(sim, self.other_keys)})
        self.log.append(StepLog(k, self.phase, p, pr.copy(), float(np.degrees(np.linalg.norm(log_rot(Rr @ Rn.T)))), a.copy(), gap,
                                float(obs["robot0_gripper_qpos"][0]), d.xpos[self._tb].copy(), len({n for n, _, _ in cont}), other, clr, fl))
        if active:
            self._render()

    def arrays(self) -> dict:
        L = self.log
        return dict(k=np.array([s.k for s in L]), phase=np.array([s.phase for s in L]), p=np.array([s.p for s in L]),
                    p_ref=np.array([s.p_ref for s in L]), rot_err_deg=np.array([s.rot_err_deg for s in L]), action=np.array([s.action for s in L]),
                    gap=np.array([s.gap for s in L]), q_finger=np.array([s.q_finger for s in L]), target_pos=np.array([s.target_pos for s in L]),
                    pad_contacts=np.array([s.pad_contacts for s in L]), other_contact=np.array([len(s.other_contacts) > 0 for s in L]),
                    clearance=np.array([s.clearance for s in L]), floor_clearance=np.array([s.floor_clearance for s in L]))
