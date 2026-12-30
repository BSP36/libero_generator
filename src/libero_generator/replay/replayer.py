"""Open-loop replay of a stored action sequence through EpisodeOracle.

The protocol is the oracle's episode loop: reset, fixture poses, the initial state, 10 zero-action steps, then the actions,
cut at the first done or at the episode step budget (LG_MAX_STEPS). The sequence is fed by a recording policy
(`_Recorder`); frame t is the observation before actions[t]. When the sequence ends before done the recorder ends the
episode, so no zero actions are appended.

Measured per replay: done step, non-target displacement (the oracle's collision rule), lift of each object of interest and
the recorded frames. The oracle and model guards are those of runtime/episode.py.
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

COLLISION_M = 0.001          # oracle rule: L1 displacement > 1 mm = collided


class _SequenceEnd(Exception):
    """Raised by the recorder when the stored sequence is exhausted (ends the episode where the sequence stops)."""


def _inner(env):
    return env.env       # the environment wraps the LIBERO robosuite domain in .env


def movable_objects(env) -> list:
    return list(_inner(env).objects_dict.keys())


def flat_state(env) -> np.ndarray:
    return np.asarray(env.sim.get_state().flatten(), np.float64)


def fixture_joints(env) -> list:
    """Hinge / slide joints that are neither robot nor free (drawers, doors, knobs)."""
    m = env.sim.model; out = []
    for j in range(m.njnt):
        n = m.joint_id2name(j)
        if n is None or n.startswith("robot0") or n.startswith("gripper0") or m.jnt_type[j] == 0:
            continue
        out.append(n)
    return out


def fixture_poses_of(env, names) -> dict:
    m = env.sim.model; out = {}
    for n in names:
        try:
            i = m.body_name2id(n)
        except Exception:  # noqa: BLE001
            continue
        out[n] = (np.array(m.body_pos[i], np.float64), np.array(m.body_quat[i], np.float64))
    return out


class _Recorder:
    """Policy replaying `actions` and recording the frames listed in the module docstring (reads only)."""

    def __init__(self, env, actions, ooi, n, record):
        self.env, self.a, self.ooi, self.n, self.record = env, actions, ooi, n, record
        inner = _inner(env)
        self.objs = movable_objects(env); self.bid = [inner.obj_body_id[o] for o in self.objs]
        self.fj = fixture_joints(env); self.inner = inner

    def reset(self, instruction="", seed=None):
        self.t = 0; self.maxd = {}; self.p0 = None
        self.rec = {k: [] for k in ("front", "wrist", "state", "joint_pos", "eef_quat", "object_pos", "object_quat", "joint_qpos")}

    def _post(self, obs):
        """account the post-step observation of the previous action (displacement, lift)."""
        for k, p in self.p0.items():
            cur = obs.get(k + "_pos")
            if cur is not None:
                d = float(np.sum(np.abs(np.asarray(cur) - p)))
                if d > self.maxd.get(k, 0.0):
                    self.maxd[k] = d
        self.post_lift()

    def post_lift(self):
        d = self.env.sim.data
        for k in self.lift:
            self.lift[k] = max(self.lift[k], float(d.body_xpos[self.inner.obj_body_id[k]][2]) - self.z0[k])

    def _frame(self, o):
        from robosuite.utils.transform_utils import quat2axisangle
        d = self.env.sim.data; R = self.rec
        R["front"].append(np.asarray(o["agentview_image"]).copy()); R["wrist"].append(np.asarray(o["robot0_eye_in_hand_image"]).copy())
        q = np.asarray(o["robot0_eef_quat"], np.float64)
        R["state"].append(np.concatenate([o["robot0_eef_pos"], quat2axisangle(q.copy()), o["robot0_gripper_qpos"]]))
        R["joint_pos"].append(np.asarray(o["robot0_joint_pos"], np.float64).copy()); R["eef_quat"].append(q.copy())
        R["object_pos"].append(np.array([d.body_xpos[b] for b in self.bid], np.float64).reshape(len(self.bid), 3))
        R["object_quat"].append(np.array([d.body_xquat[b] for b in self.bid], np.float64).reshape(len(self.bid), 4))
        R["joint_qpos"].append(np.array([d.get_joint_qpos(j) for j in self.fj], np.float64).reshape(len(self.fj)))

    def get_action(self, obs):
        from robosuite.utils.transform_utils import quat2axisangle
        if self.t == 0:                                    # the settled observation (after the 10 settle steps)
            self.p0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                       if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in self.ooi}
            d = self.env.sim.data
            self.z0 = {o: float(d.body_xpos[self.inner.obj_body_id[o]][2]) for o in self.objs if o in self.ooi}
            self.lift = {o: 0.0 for o in self.z0}
            q0 = np.asarray(obs["robot0_eef_quat"], np.float64)
            self.first_state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(q0.copy()), obs["robot0_gripper_qpos"]])
        else:
            self._post(obs)
            if self.t == getattr(self, "snap_at", None):      # release tail: the displacement up to done (through_done replays)
                self.maxd_snap = dict(self.maxd)
        if self.t >= self.n:
            raise _SequenceEnd()
        if self.record:
            self._frame(obs)
        a = self.a[self.t]; self.t += 1
        return a.copy()


class Replayer:
    """EpisodeOracle per BDDL path (LRU of `cache` oracles), the guards and replay."""

    def __init__(self, cache: int = 2, freeze_derived=None):
        """freeze_derived: None (strict: an unfrozen BDDL raises) or a callable(oracle, bddl_path) that freezes a derived task's
        signature for this platform (scripts/freeze_models.freeze_derived) before the strict check."""
        self.cache = max(1, int(cache)); self.freeze_derived = freeze_derived
        self._oracles: "collections.OrderedDict[str, object]" = collections.OrderedDict(); self._sig = {}
        self._frozen_ok = False

    # ---------------------------------------------------------------- oracles + guards
    def oracle(self, bddl_path):
        from libero_cleaner.oracle import EpisodeOracle, assert_frozen
        from ..runtime.fidelity import check as fidelity_check, model_signature
        bddl_path = str(bddl_path)
        if bddl_path in self._oracles:
            self._oracles.move_to_end(bddl_path); return self._oracles[bddl_path]
        if not self._frozen_ok:
            assert_frozen(); self._frozen_ok = True
        while len(self._oracles) >= self.cache:
            _, old = self._oracles.popitem(last=False); old.close()
        p = Path(bddl_path)
        o = EpisodeOracle(str(p.parent.resolve()), p.stem)
        try:
            sig = model_signature(o.env)
            if self.freeze_derived is not None:
                self.freeze_derived(o, bddl_path, sig)
            fidelity_check(p.stem, sig)                                   # raises if the model is not the frozen one
        except Exception:
            o.close(); raise
        self._oracles[bddl_path] = o; self._sig[bddl_path] = sig["sha256"]
        return o

    def _check_after(self, bddl_path, o):
        from ..runtime.fidelity import check as fidelity_check, model_signature
        sig = model_signature(o.env)
        if sig["sha256"] != self._sig[bddl_path]:
            fidelity_check(Path(bddl_path).stem, sig)

    def close(self):
        while self._oracles:
            _, o = self._oracles.popitem(); o.close()

    # ---------------------------------------------------------------- replay
    def replay(self, bddl_path, init_state, fixtures, actions, max_steps: int | None = None, record: bool = True, through_done: bool = False,
               snap_at: int | None = None) -> dict:
        """Open-loop replay in the oracle's episode (module docstring).
        through_done=True (release tail, runtime/release.py): the episode does not stop at the first done; all actions are
        executed (EpisodeOracle stop_at_done=False, max_steps = len(actions), the step budget does not apply); done_step = the first
        done, `done_final` = the goal holds after the last step, `final_quat` = target body quaternions (w,x,y,z) after it;
        snap_at = n: `prefix_max_disp_mm` = the non-target displacement over the first n steps (the recorder's own accounting)."""
        actions = np.asarray(actions, np.float64)
        o = self.oracle(bddl_path); env = o.env
        if max_steps is None:
            from libero_cleaner.oracle.episode_oracle import MAX_STEPS as max_steps    # the episode step budget (LG_MAX_STEPS)
        n = len(actions) if through_done else min(len(actions), max_steps)
        pol = _Recorder(env, actions, o.obj_of_interest, n, record)
        if through_done and snap_at:
            pol.snap_at = int(snap_at)
        ended = False
        try:
            if through_done:
                res = o.run_policy(pol, np.asarray(init_state, np.float64), fixture_poses=fixtures, stop_at_done=False, max_steps=n)
            else:
                res = o.run_policy(pol, np.asarray(init_state, np.float64), fixture_poses=fixtures)
        except _SequenceEnd:
            ended = True
        if ended:                                    # sequence exhausted, no done: the recorder saw every post-step observation
            done_step, maxd, T = None, pol.maxd, n
        else:                                        # the oracle stopped (done or the step budget): its own displacement over the same steps
            pol.post_lift()
            done_step = (res["first_done"] if through_done else (int(res["total_steps"]) if res["done"] else None))
            maxd = res["object_max_disp"]; T = int(res["total_steps"])
            if T > n:
                raise RuntimeError(f"the oracle ran {T} steps for a {n}-step sequence")
        self._check_after(str(bddl_path), o)
        mx = max(maxd.values()) if maxd else 0.0
        out = dict(done_step=done_step, oracle_collided=bool(mx > COLLISION_M), max_disp_mm=1000.0 * mx, worst_obj=(max(maxd, key=maxd.get) if maxd else ""),
                   disp_mm={k: 1000.0 * v for k, v in maxd.items()}, lift_max_m=(max(pol.lift.values()) if pol.lift else None), lift_by_obj=dict(pol.lift),
                   n_steps=T, actions=actions[:T].copy(), first_frame_state=pol.first_state, final_state=flat_state(env),
                   obj_of_interest=sorted(o.obj_of_interest), object_names=pol.objs, joint_names=pol.fj,
                   init_state=np.asarray(init_state, np.float64).copy(), fixtures=fixture_poses_of(env, list((fixtures or {}).keys())),
                   bddl_path=str(bddl_path))
        if through_done:
            d = env.sim.data
            ms = getattr(pol, "maxd_snap", None)
            out.update(done_final=bool(res["done"]), through_done=True, prefix_max_disp_mm=(1000.0 * max(ms.values(), default=0.0) if ms is not None else None),
                       final_quat={nm: np.array(d.body_xquat[b], np.float64) for nm, b in zip(pol.objs, pol.bid)})
        if record:
            out["obs"] = {k: np.stack(v) if v else np.zeros((0,)) for k, v in pol.rec.items()}
        return out
