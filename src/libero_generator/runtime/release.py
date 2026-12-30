"""Release tail after done: the hand opens (if it still holds the object) and retreats straight up by RETREAT_M.
The oracle ends an episode at its first done, so the tail changes no verdict and no metric.

  1. the stored actions up to done are replayed open-loop by `TailPolicy` through EpisodeOracle (stop_at_done=False);
  2. the policy then runs the tail closed-loop: release until the pad gap has opened by RELEASE_GAP_M, then a quintic rise
     of RETREAT_M;
  3. the extended sequence is replayed open-loop once more and must reproduce the tail run;
  4. acceptance (`accept`): the first done at the original step, no oracle collision over the extended episode, the goal
     still holds after the last step, and the toppled rule (runtime/upright.py) on the final state.

Recorded in result.json `release` and, compactly, in the npz meta (META_KEYS).
"""
from __future__ import annotations

import os

import numpy as np

RETREAT_M = 0.025          # straight-up retreat after the release (m)
RISE_V = 0.003             # peak rise speed, m/step (ops/recipe/options.txt release_rise_v: the primitives' post-release rise)
RISE_A = 0.0007            # peak rise acceleration, m/step^2 (the pitched chain's a_max; PlanParams.a_max = 0.0013)
RELEASE_GAP_M = 0.003      # the release ends once the pad gap has grown this much since the open command (the pads are off the
                           # object and the rise's first, < 1 mm, steps overlap the opening) ...
RELEASE_MIN = 4            # ... but not before this many steps after it (insert release_wait = 4)
RELEASE_MAX = 6            # ... and at most this many steps
END_MAX = 3                # the episode ends at most this many steps after the rise profile ...
END_TOL = 0.002            # ... or as soon as the profile is done and the hand has risen RETREAT_M - END_TOL
BRAKE_M = 0.003            # the hand's motion at done is braked over at most this distance (velocity-continuous first tail action)
TAIL_MAX = 86              # upper bound of the tail length (max_steps of the oracle episode)
VERSION = "release_tail 1"   # recorded as release.version


def _quintic(z0: float, v0: float, z1: float, T: int) -> np.ndarray:
    """z(t), t = 0..T: quintic with z(0)=z0, z'(0)=v0, z''(0)=0, z(T)=z1, z'(T)=z''(T)=0."""
    t = np.arange(T + 1, dtype=np.float64)
    M = np.array([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]], np.float64)
    a3, a4, a5 = np.linalg.solve(M, np.array([z1 - z0 - v0 * T, -v0, 0.0]))
    return z0 + v0 * t + a3 * t ** 3 + a4 * t ** 4 + a5 * t ** 5


def rise_profile(v0: float, D: float = RETREAT_M, v_max: float = RISE_V, a_max: float = RISE_A) -> np.ndarray:
    """Heights above the start, steps 0..T, of the shortest quintic rise (T >= 6) starting at vertical speed v0 (clipped to
    [0, v_max]) whose peak speed is <= max(v_max, v0) and peak acceleration <= a_max."""
    v0 = float(np.clip(v0, 0.0, v_max))
    for T in range(6, 61):
        z = _quintic(0.0, v0, D, T)
        v = np.diff(z)
        if v.max() <= v_max + 1e-9 and np.abs(np.diff(v)).max() <= a_max + 1e-9 and v.min() >= -1e-6:
            return z
    return _quintic(0.0, v0, D, 60)


def release_step_of(actions) -> int | None:
    """Index of the action that opened the gripper for the last time (gripper command > 0 = close); None if it never closed;
    len(actions) if it is still closed at the end."""
    g = np.asarray(actions)[:, 6] > 0
    if not g.any():
        return None
    last_closed = int(np.nonzero(g)[0][-1])
    return last_closed + 1


class TailPolicy:
    """Policy: the stored `prefix` (open-loop), then the release + retreat on the measured hand pose. It only
    returns actions (reads the simulator: grip site, pad gap); `episode_over` ends the oracle episode (stop_at_done=False)."""

    def __init__(self, env, prefix, retreat_m: float = RETREAT_M, rise_v: float = RISE_V):
        self.env, self.a = env, np.asarray(prefix, np.float64)
        self.n = len(self.a); self.retreat_m, self.rise_v = float(retreat_m), float(rise_v)
        self.reset()

    def reset(self, instruction: str = "", seed=None):
        from ..common.control import Gains, Tracker
        self.t = 0; self.episode_over = False; self.k = 0; self.hist = []
        self.tracker = Tracker(Gains()); self.phase = "prefix"; self.info = {}

    def _site(self):
        import mujoco
        from ..common import scene as S
        m, d = S._raw(self.env.sim)
        if not hasattr(self, "_sid"):
            self._sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        _, gap = S.pad_state(m, d)
        return d.site_xpos[self._sid].copy(), d.site_xmat[self._sid].reshape(3, 3).copy(), float(gap)

    def get_action(self, obs):
        p, Rn, gap = self._site()
        self.hist.append(p)
        if self.t < self.n:
            a = self.a[self.t]; self.t += 1
            return a.copy()
        return self._tail(p, Rn, gap)

    def _tail(self, p, Rn, gap):
        from ..common.control import as_stored
        k = self.k
        if k == 0:
            g = self.a[:, 6] > 0 if self.n else np.zeros(0, bool)
            open_since = (self.n - 1 - int(np.nonzero(g)[0][-1])) if g.any() else self.n   # steps the gripper has been open before done
            v0 = (self.hist[-1] - self.hist[-2]) if len(self.hist) >= 2 else np.zeros(3)
            sp = float(np.linalg.norm(v0))
            self.Tb = max(2, min(8, int(np.ceil(2 * BRAKE_M / sp)))) if sp > 1e-5 else 1      # ease-out over Tb steps from the speed at done
            self.brake = v0 * self.Tb / 2.0 if sp > 1e-5 else np.zeros(3)
            if np.linalg.norm(self.brake) > BRAKE_M:
                self.brake *= BRAKE_M / np.linalg.norm(self.brake)
            self.p0, self.R0, self.gap0 = p.copy(), Rn.copy(), gap
            self.skip_release = open_since >= 1
            self.info = dict(open_since_done=int(open_since), gap_at_done_mm=round(1000 * gap, 2), was_closed=bool(open_since == 0),
                             speed_at_done_mm_step=round(1000 * sp, 3), brake_mm=round(1000 * float(np.linalg.norm(self.brake)), 3))
            self.phase = "release" if not self.skip_release else "rise"
            self.rel_k = 0
            if self.skip_release:
                self._plan_rise(p)
        if self.phase == "release":
            opened = gap - self.gap0
            if (self.rel_k >= RELEASE_MIN and opened >= RELEASE_GAP_M) or self.rel_k >= RELEASE_MAX:
                self._plan_rise(p)
                self.phase = "rise"
            else:
                self.rel_k += 1
        if self.phase == "release":
            pr, pr1 = self._held(k), self._held(k + 1)
        else:
            j = k - self.rise_k0
            Z = self.Z
            pr = self.pr0 + np.array([0.0, 0.0, Z[min(j, len(Z) - 1)]])
            pr1 = self.pr0 + np.array([0.0, 0.0, Z[min(j + 1, len(Z) - 1)]])
            e = j + 1 - (len(Z) - 1)                                   # steps at the top after this one
            risen = float(p[2] - self.info["z_rise_start"])
            if e >= END_MAX or (e >= 0 and risen >= self.retreat_m - END_TOL):
                self.episode_over = True
                self.info.update(hold_steps=int(self.rise_k0), rise_steps=int(len(Z) - 1), end_hold=int(e))
        a = np.zeros(7)
        a[:6] = as_stored(self.tracker.action(pr, pr1, self.R0, self.R0, self.R0, p, Rn))
        a[6] = -1.0
        self.k += 1
        return a

    def _held(self, k):
        """Release reference: the pose at done plus the brake offset (the motion at done stops within BRAKE_M, quadratic ease-out)."""
        u = min(k / self.Tb, 1.0)
        return self.p0 + self.brake * (1.0 - (1.0 - u) ** 2)

    def _plan_rise(self, p):
        v0 = float(self.hist[-1][2] - self.hist[-2][2]) if len(self.hist) >= 2 else 0.0
        self.Z = rise_profile(v0, self.retreat_m, self.rise_v)
        self.rise_k0 = self.k
        h = self._held(self.k)
        self.pr0 = np.array([h[0], h[1], p[2]])
        self.info.update(rise_v0_mm_step=round(1000 * v0, 3), z_rise_start=float(p[2]))


def body_quats(env, names) -> dict:
    """{name: body_xquat (w,x,y,z)} of movable objects in the env's current state (read-only)."""
    inner = env.env
    return {n: np.array(env.sim.data.body_xquat[inner.obj_body_id[n]], np.float64) for n in names if n in inner.obj_body_id}


def planned_exempt(upright: dict | None) -> dict:
    """The exemptions of a run's toppled rule (result.json `upright`) minus the held-at-end one (released by the tail)."""
    out = {}
    for n, d in ((upright or {}).get("objects") or {}).items():
        r = d.get("exempt")
        if r and not str(r).startswith("held in the gripper"):
            out[n] = r
    return out


def run_tail(o, init_state, fixture_poses, prefix, retreat_m: float = RETREAT_M) -> dict:
    """Closed-loop tail on EpisodeOracle `o`: prefix replayed, then release + retreat. Returns dict(actions (float32, prefix + tail),
    first_done, done_final, total_steps, info)."""
    pol = TailPolicy(o.env, prefix, retreat_m=retreat_m)
    r = o.run_policy(pol, np.asarray(init_state, np.float64), fixture_poses=fixture_poses, stop_at_done=False, max_steps=len(prefix) + TAIL_MAX)
    p_end = pol._site()[0]
    z0 = pol.info.get("z_rise_start")
    return dict(actions=np.asarray(r["actions"], np.float32), first_done=r["first_done"], done_final=r["done"], total_steps=r["total_steps"],
                finished=bool(pol.episode_over), info=dict(pol.info), p_end=p_end, z_rise=(float(p_end[2] - z0) if z0 is not None else None),
                max_disp_m=r["max_disp_m"], final_state=np.asarray(o.env.sim.get_state().flatten(), np.float64))


REASONS = ("replay_mismatch", "tail_incomplete", "collision", "displacement", "goal_lost", "topple_final")   # priority of `reason`
DISP_M = 0.0005            # 'displacement': a non-target moved this much more during the tail than up to done (validity standard)


def finalize(rec: dict) -> dict:
    """ok / reason of a release record from its `reasons` (tokens '<category>[: detail]', category in REASONS)."""
    cats = [r.split(":", 1)[0] for r in rec["reasons"]]
    rec["ok"] = not cats
    rec["reason"] = next((c for c in REASONS if c in cats), None)
    return rec


def accept(done_step_orig: int, first_done, done_final: bool, max_disp_m: float, n_steps: int, actions, targets, q_first: dict,
           q_last: dict, exempt: dict | None = None, z_rise=None, prefix_disp_m: float | None = None) -> dict:
    """The release-tail check (module docstring 4). q_first / q_last: {name: quat w,x,y,z} at the settled frame / after the last
    step; max_disp_m over the whole extended episode, prefix_disp_m up to done (None: not known, 'displacement' not judged).
    Returns the `release` record: ok, reason (REASONS, priority order) + reasons, final tilts (body z and rest axis), fields."""
    from . import upright as U
    reasons = []
    if first_done != done_step_orig:
        reasons.append(f"replay_mismatch: first done {first_done} vs {done_step_orig}")
    if max_disp_m > 0.001:
        reasons.append(f"collision: non-target {1000 * max_disp_m:.2f} mm > 1 mm")
    elif prefix_disp_m is not None and max_disp_m > prefix_disp_m + DISP_M:
        reasons.append(f"displacement: non-target {1000 * prefix_disp_m:.2f} -> {1000 * max_disp_m:.2f} mm during the tail")
    if not done_final:
        reasons.append("goal_lost: the done predicate does not hold after the last step")
    ts = [t for t in targets if t in q_first and t in q_last]
    upr = U.check(ts, [q_first[t] for t in ts], [q_last[t] for t in ts], order="wxyz", exempt=exempt or {})
    if not upr["ok"]:
        reasons.append("topple_final: " + upr["reason"])
    final_tilt = {t: dict(body_z_deg=round(U.tilt_deg(q_last[t]), 2), rest_axis_deg=round(U.rest_tilt_deg(q_first[t], q_last[t]), 2),
                          start_deg=round(U.tilt_deg(q_first[t]), 2)) for t in ts}
    rs = release_step_of(actions)
    rec = dict(version=VERSION, reasons=reasons, done_step=int(done_step_orig), release_step=rs, post_done_steps=int(n_steps - done_step_orig),
               n_steps=int(n_steps), done_final=bool(done_final), max_disp_mm=round(1000 * max_disp_m, 4),
               prefix_disp_mm=(round(1000 * prefix_disp_m, 4) if prefix_disp_m is not None else None), upright=upr, final_tilt_deg=final_tilt,
               retreat_mm=(round(1000 * float(z_rise), 2) if z_rise is not None else None))
    return finalize(rec)


def enabled() -> bool:
    """Default of runtime.episode.run_episode(release_tail=None): off unless LG_RELEASE_TAIL=on
    (scripts/make_demos.py sets it in its environment; four-suite and LIBERO-90 runs are cut at done;
    scripts/generate.py --release-tail on|off sets it)."""
    return os.environ.get("LG_RELEASE_TAIL", "off").lower() in ("on", "1", "true", "yes")


def _xyzw_to_wxyz(q):
    q = np.asarray(q, np.float64)
    return np.array([q[3], q[0], q[1], q[2]])


def extend_in_oracle(o, init_state, fixture_poses, prefix, targets, obs_log, exempt, prefix_disp_m: float | None = None) -> tuple:
    """runtime.episode's release tail on its EpisodeOracle `o` (record_obs): the tail run (run_tail), the open-loop replay of the
    extended float32 sequence (stop_at_done=False, must reproduce the tail run's final state), and `accept`. Returns
    (release record, extended actions float32)."""
    prefix = np.asarray(prefix, np.float32)
    t = run_tail(o, init_state, fixture_poses, prefix)
    ext = t["actions"]
    v = o.run(ext, init_state, fixture_poses=fixture_poses, stop_at_done=False)
    final_state = np.asarray(o.env.sim.get_state().flatten(), np.float64)
    q_last = body_quats(o.env, targets)
    first = obs_log[0] if obs_log else {}
    q_first = {n: _xyzw_to_wxyz(first[f"{n}_quat"]) for n in targets if f"{n}_quat" in first}
    rec = accept(len(prefix), v["first_done"], v["done"], v["max_disp_m"], int(v["total_steps"]), ext, targets, q_first, q_last,
                 exempt=exempt, z_rise=t["z_rise"], prefix_disp_m=prefix_disp_m)
    repro = bool(np.array_equal(final_state, t["final_state"]) and v["first_done"] == t["first_done"] and int(v["total_steps"]) == len(ext))
    if not t["finished"]:
        rec["reasons"].append("tail_incomplete: the tail did not finish within TAIL_MAX steps")
    if not repro:
        rec["reasons"].append("replay_mismatch: the open-loop replay does not reproduce the tail run")
    if float(np.abs(ext).max()) > 1.0:
        rec["reasons"].append("tail_incomplete: action outside [-1, 1]")
    finalize(rec)
    rec.update(tail=t["info"], open_loop_reproduced=repro, original_n_steps=len(prefix))
    return rec, ext


def export_check(res, n_prefix: int, targets, exempt=None, prefix_disp_m: float | None = None) -> dict:
    """The release check on an export replay (replay.replayer.Replayer.replay(..., through_done=True, record=True)) of an extended
    sequence whose prefix (first n_prefix actions) ended at done."""
    names = list(res["object_names"])
    q_first = {nm: np.asarray(res["obs"]["object_quat"][0, i], np.float64) for i, nm in enumerate(names)}
    if prefix_disp_m is None and res.get("prefix_max_disp_mm") is not None:
        prefix_disp_m = res["prefix_max_disp_mm"] / 1000.0
    return accept(n_prefix, res["done_step"], res["done_final"], res["max_disp_mm"] / 1000.0, int(res["n_steps"]), res["actions"], targets,
                  q_first, res["final_quat"], exempt=exempt, prefix_disp_m=prefix_disp_m)


META_KEYS = ("ok", "reason", "reasons", "done_step", "release_step", "post_done_steps", "n_steps", "retreat_mm", "done_final", "final_tilt_deg",
             "max_disp_mm", "prefix_disp_mm", "version")


def meta_of(rel: dict | None, **extra) -> dict | None:
    """The compact `release` block of an npz meta / driver record."""
    if rel is None:
        return None
    return dict({k: rel.get(k) for k in META_KEYS}, **extra)


def cut_verdict(res, n_actions: int) -> tuple:
    """The export rule of a run cut at done: done at the last of the n_actions without an oracle collision."""
    ok = res["done_step"] is not None and not res["oracle_collided"] and res["done_step"] == n_actions
    return ok, (None if ok else "export_not_done" if res["done_step"] is None else "export_collision" if res["oracle_collided"] else "export_steps_differ")


def export_replay(rep, bddl, init_state, fixtures, log, run_result: dict) -> tuple:
    """`log` = the run's log.npz, `run_result` = its result.json. Returns (res, ok, reason, release meta):
      - the run has `actions_release` (its tail passed): the extended sequence is replayed; if the export replay
        confirms the tail (export_check), res is the extended episode and release.ok = True;
      - otherwise: the cut-at-done sequence is replayed and judged by cut_verdict; release = the run's record
        (ok False + reason) or replay_mismatch, None for a run made without the tail.
    ok / reason are the cut-at-done verdict's unless the extended export is used."""
    cut = np.asarray(log["actions"], np.float32)
    rr = run_result.get("release")
    if "actions_release" in getattr(log, "files", log):
        ext = np.asarray(log["actions_release"], np.float32)
        res = rep.replay(bddl, init_state, fixtures, ext, record=True, through_done=True, snap_at=len(cut))
        targets = [n for n in res["object_names"] if n in set(res["obj_of_interest"])]
        rel = export_check(res, len(cut), targets, exempt=planned_exempt(run_result.get("upright")))
        if rel["ok"] and not res["oracle_collided"]:
            return res, True, None, meta_of(rel, retreat_mm=(rr or {}).get("retreat_mm"), extended=True)
        rr = dict(rel, reasons=rel["reasons"] + ["replay_mismatch: export replay of the extended sequence"], ok=False)
        finalize(rr); rr["retreat_mm"] = None
    res = rep.replay(bddl, init_state, fixtures, cut, record=True)
    ok, reason = cut_verdict(res, len(cut))
    return res, ok, reason, (meta_of(rr, extended=False) if rr is not None else None)
