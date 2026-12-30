"""Generate one demonstration: resolve the task to a primitive, run its policy in the
evaluator's episode loop, replay the recorded actions open-loop (must reproduce the run), score the
episode on the metric components against the reference demonstration of the same scene, and save
result.json / log.npz (and frames when rendering)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from .. import primitives
from ..common.variation import Variation
from ..tasks import resolve
from .. import metrics as M
from .collision import attribute
from .fidelity import check as fidelity_check, model_signature
from .metrics import approach_stats, five, official, ratios  # noqa: F401
from .sources import DatasetScene
from . import upright as U
from . import release as RLS


class RenderReplay:
    """ReplayPolicy that also renders the agentview / wrist cameras (read-only) and logs the site path."""

    def __init__(self, env, actions, n_render, size=(512, 512)):
        self.env, self.a, self.n_render, self.size = env, np.asarray(actions, float), n_render, size
        self.reset()

    def reset(self, instruction="", seed=None):
        self.t = 0; self.frames = {"agentview": [], "robot0_eye_in_hand": []}; self.p = []

    def get_action(self, obs):
        if self.t < self.n_render:
            w, h = self.size
            for c in self.frames:
                s = 1 if c == "agentview" else 2
                self.frames[c].append(np.ascontiguousarray(self.env.sim.render(width=w // s, height=h // s, camera_name=c)[::-1]))
        self.p.append(np.asarray(obs["robot0_eef_pos"]).copy())
        a = self.a[self.t] if self.t < len(self.a) else np.zeros(7)
        self.t += 1
        return a.copy()


def goal_literals_state(env) -> list:
    """[(literal, holds)] for every goal literal of the episode's BDDL, read from the environment's own
    predicate evaluation (read-only; e.g. one literal of a two-literal goal reached by a single primitive)."""
    e = env
    while not hasattr(e, "_eval_predicate") and hasattr(e, "env"):
        e = e.env
    return [(list(lit), bool(e._eval_predicate(lit))) for lit in e.parsed_problem["goal_state"]]


def run_episode(scene: DatasetScene, out: Path, prm, ctrl, render: bool, place: bool = True, seed: int | None = None, spec=None,
                release_tail: bool | None = None) -> dict:
    """spec: a tasks.TaskSpec overriding the BDDL resolution (to exercise one primitive on one literal of a
    multi-literal goal; such a run normally does not reach done).
    release_tail (runtime/release.py; None = release.enabled(), off unless LG_RELEASE_TAIL=on): an
    otherwise accepted run is extended past done by the release + retreat (the prefix replayed open-loop, the tail
    closed-loop, then the whole sequence open-loop once more); result.json `release` (ok, reason, final tilts, ...); log.npz
    `actions_release` only when the tail passed. The tail is an annotation (it never reduces yield):
    `accepted` and everything else (actions, metrics, log arrays) are the run cut at done."""
    from libero_cleaner.oracle import EpisodeOracle, assert_frozen
    assert_frozen()
    spec = spec or resolve(scene.bddl_text)
    if spec.primitive == "sequence":                                         # multi-literal goals: the sequence layer
        from ..sequences import SequencePolicy as policy_cls
    else:
        policy_cls, _ = primitives.get(spec.primitive)
    args = dict(spec.args)
    if not place:
        args["dest"] = None
    elif hasattr(ctrl, "lift"):
        ctrl = dataclasses.replace(ctrl, lift=0.0)
    init, fx = scene.init_state, scene.fixture_poses
    o = EpisodeOracle(scene.suite, scene.task_name, record_obs=True)
    try:
        sig = model_signature(o.env)
        fidelity = fidelity_check(scene.task_name, sig)          # raises if the model is not the evaluator's
        pol = policy_cls(o.env, prm=prm, ctrl=ctrl, render=((512, 512) if render else None), variation=Variation(seed=seed), **args)
        res = o.run_policy(pol, init, fixture_poses=fx)
        sig_after = model_signature(o.env)                    # the episode's own (re-built) model
        if sig_after["sha256"] != sig["sha256"]:
            fidelity_check(scene.task_name, sig_after)
        L = pol.arrays()
        n_int = int(res["total_steps"]) if res["done"] else int(np.sum(L["phase"] != "done")) + 1
        acts = np.asarray(res["actions"], np.float32)
        rep = o.run(acts[:n_int], init, fixture_poses=fx)                       # the demonstration must not depend on the closed loop
        literals = goal_literals_state(o.env)                                  # end state of the replay
        replay_dev = float(np.abs(np.asarray(rep["ee_positions"])[:n_int] - np.asarray(res["ee_positions"])[:n_int]).max())
        coll = attribute(o, rep, acts[:n_int], init, fx)                       # who tripped the collision rule (runtime/collision.py)
        upr = U.check_obs(rep.get("obs"), U.targets_of(o.env, o.obj_of_interest),   # toppled rule (runtime/upright.py)
                          exempt=pol.upright_exempt() if hasattr(pol, "upright_exempt") else None)
        ab = scene.reference_actions
        ref = o.run(ab, init, fixture_poses=fx) if ab is not None else None
        rr = RenderReplay(o.env, ab if ab is not None else np.zeros((0, 7)), len(ab) if (render and ab is not None) else 0)
        if render and ab is not None:
            o.run_policy(rr, init, fixture_poses=fx)
        rel, acts_rel = None, None
        if (RLS.enabled() if release_tail is None else release_tail) and res["done"] and rep["first_done"] == n_int and coll["cause"] != "robot" and upr["ok"] and place:
            try:                                                               # the tail is an annotation: an error in it
                rel, acts_rel = RLS.extend_in_oracle(o, init, fx, acts[:n_int], U.targets_of(o.env, o.obj_of_interest), rep.get("obs"),
                                                     RLS.planned_exempt(upr), prefix_disp_m=float(rep["max_disp_m"]))
            except Exception as ex:                                            # never loses the accepted cut run
                rel, acts_rel = dict(ok=False, reason="tail_error", error=f"{type(ex).__name__}: {ex}"[:500]), None
            sig_t = model_signature(o.env)                                     # the tail episodes' model, like sig_after
            if sig_t["sha256"] != sig["sha256"]:
                fidelity_check(scene.task_name, sig_t)
        ref_p = np.vstack([ref["obs"][0]["robot0_eef_pos"], np.asarray(ref["ee_positions"])]) if ref is not None else np.zeros((0, 3))
    finally:
        o.close()
    p_full = np.vstack([L["p"][:1], np.asarray(res["ee_positions"])])
    ours = approach_stats(p_full[: n_int + 1], L["action"][:, 6]); ours["grasp_step"] = getattr(pol, "grasped_at", None)
    m_new = five(rep) if rep["done"] or place else None
    m_ref = five(ref) if ref is not None else None
    off_new = official(rep); off_ref = official(ref) if ref is not None else None
    official_block = dict(
        generated=off_new, reference=off_ref,
        ratios=(M.ratios(off_new["metrics"], off_ref["metrics"]) if off_ref is not None else None),
        proxy_score=(M.proxy_score(off_new["success"], off_new["collided"], off_new["metrics"], off_ref["metrics"]) if off_ref is not None else None),
        reference_proxy_score=(M.proxy_score(off_ref["success"], off_ref["collided"], off_ref["metrics"], off_ref["metrics"]) if off_ref is not None else None))
    res_d = dict(episode_id=scene.episode_id, suite=scene.suite, task=scene.task_name, primitive=spec.primitive, **args, seed=seed,
                 evaluator_model=dict(sha256=sig_after["sha256"], status=fidelity, oracle=o.__class__.__name__),
                 params=dataclasses.asdict(prm), ctrl=dataclasses.asdict(ctrl),
                 success=bool(rep["success"]), done=bool(rep["done"]), literals=literals, reference_success=(bool(ref["success"]) if ref is not None else None),
                 official=official_block, five=m_new, five_reference=m_ref, five_ratio=(ratios(m_new, m_ref) if (m_new and m_ref and rep["done"]) else None),
                 oracle_collided=bool(res["collided"]), max_disp_mm=round(1000 * res["max_disp_m"], 3),
                 collision=coll, accepted=bool(rep["done"]) and coll["cause"] != "robot" and (upr["ok"] or not U.gate_enabled()), upright=upr,
                 **({"reject_reason": upr["reason"]} if (not upr["ok"] and U.gate_enabled()) else {}),
                 **({"release": rel} if rel is not None else {}),
                 object_max_disp_mm={k: round(1000 * v, 3) for k, v in res["object_max_disp"].items()},
                 min_clearance_mm=float(1000 * np.nanmin(L["clearance"][:n_int])), min_floor_clearance_mm=float(1000 * np.nanmin(L["floor_clearance"][:n_int])),
                 other_contact_steps=int(L["other_contact"][:n_int].sum()), replay_dev_mm=round(1000 * replay_dev, 4),
                 ours=ours, reference=(approach_stats(ref_p, ab[:, 6]) if ab is not None else None), reference_steps=(len(ab) if ab is not None else None))
    res_d.update(pol.result_fields(L, n_int, int(rep["total_steps"]) if rep["done"] else None))
    d = out / (scene.episode_id if seed is None else f"{scene.episode_id}_s{seed}"); d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(res_d, indent=1, default=float))
    np.savez_compressed(d / "log.npz", **L, **pol.log_arrays(), actions=acts[:n_int], **({"actions_release": acts_rel} if (rel is not None and rel["ok"]) else {}), ee_post=np.asarray(res["ee_positions"])[:n_int], ref_p=ref_p,
                        ref_actions=(ab if ab is not None else np.zeros((0, 7))), cam=getattr(pol, "cam_matrix", np.zeros((4, 4))),
                        joints=np.asarray(rep["joint_positions"])[:n_int], ref_joints=(np.asarray(ref["joint_positions"]) if ref is not None else np.zeros((0, 7))))
    if render:
        np.save(d / "frames_agentview.npy", np.stack(pol.frames["agentview"])); np.save(d / "frames_eye.npy", np.stack(pol.frames["robot0_eye_in_hand"]))
        if ab is not None:
            np.save(d / "ref_agentview.npy", np.stack(rr.frames["agentview"])); np.save(d / "ref_eye.npy", np.stack(rr.frames["robot0_eye_in_hand"]))
    return res_d
