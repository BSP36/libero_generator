"""Draw and screen initial states of LIBERO tasks with the environment's own env.reset(). Runs inside the simulation environment.

    docker/run_sim.sh python scripts/sample_inits.py --set 1 --task-ids S-01 G-04 --n 150

Needs the LIBERO demonstration files of the task (LG_LIBERO_HDF5). Each draw keeps the reset's x, y and yaw, puts every
object back to its rest height in the demonstrations and settles the state in the oracle's episode loop. A scene is kept when
no object toppled, nothing keeps moving and the scene differs from the task's demonstrations by --min-dist-mm.
Output: <LG_INITS>/<set>/<task_id>/<draw_seed>.npz and index.csv (docs/recipe_four_suites.md, "More scenes of the same tasks").
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def free_adr(model) -> list:
    """qpos addresses of every free joint that is not the robot's (the movable objects)."""
    return [int(model.jnt_qposadr[j]) for j in range(model.njnt)
            if model.jnt_type[j] == 0 and not (model.joint_id2name(j) or "").startswith(("robot", "gripper"))]


def object_pos(model, state: np.ndarray) -> np.ndarray:
    """xyz of every movable object, from a flattened MjSimState [time, qpos, qvel]."""
    qpos = state[1:1 + model.nq]
    return np.asarray([qpos[a:a + 3] for a in free_adr(model)])


def free_names(model) -> list:
    """Object name of every free joint free_adr returns (joint name without its _joint0 suffix)."""
    return [model.joint_id2name(j).rsplit("_joint", 1)[0] for j in range(model.njnt)
            if model.jnt_type[j] == 0 and not (model.joint_id2name(j) or "").startswith(("robot", "gripper"))]


def hinge_joints(model) -> list:
    """(name, qpos address) of every 1-dof (hinge / slide) joint that is not the robot's: drawers, doors, knobs."""
    return [(model.joint_id2name(j), int(model.jnt_qposadr[j])) for j in range(model.njnt)
            if model.jnt_type[j] in (2, 3) and not (model.joint_id2name(j) or "").startswith(("robot", "gripper"))]


def object_tilt(model, state: np.ndarray) -> np.ndarray:
    """Angle (deg) between each movable object's body z axis and the world z axis (quaternion w, x, y, z)."""
    qpos = state[1:1 + model.nq]
    out = []
    for a in free_adr(model):
        w, x, y, z = qpos[a + 3:a + 7] / np.linalg.norm(qpos[a + 3:a + 7])
        out.append(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))
    return np.asarray(out)


class _End(Exception):
    pass


class ZeroThenEnd:
    """Policy: zero actions for n steps, then ends the episode (the episode loop stops at the exception)."""

    def __init__(self, n: int):
        self.n, self.t = n, 0

    def reset(self, instruction: str = "", seed=None):
        self.t = 0

    def get_action(self, obs):
        if self.t >= self.n:
            raise _End
        self.t += 1
        return np.zeros(7)


def zero_episode(o, init_state: np.ndarray, fixture_poses: dict, n: int) -> np.ndarray:
    """Run the oracle's episode from init_state with n zero actions (after the 10 settle steps) and return the
    simulator state it ends in (read-only)."""
    try:
        o.run_policy(ZeroThenEnd(n), init_state, fixture_poses=fixture_poses)
    except _End:
        pass
    return np.asarray(o.env.sim.get_state().flatten(), np.float64)


def goal_pairs(bddl: str) -> list:
    """(object, destination) of every On / In literal of the BDDL goal."""
    import re
    g = bddl[bddl.find("(:goal"):]
    return [(m_.group(1), m_.group(2)) for m_ in re.finditer(r"\((?:On|In)\s+([^\s()]+)\s+([^\s()]+)\)", g, re.I)]


def body_xyz(m, d, name: str):
    """World position of an object or region (read-only): the site of that name, else the body whose name starts with it
    (a region by its fixture's name)."""
    for i in range(m.nsite):
        if (m.site_id2name(i) or "") == name:
            return d.site_xpos[i].copy()
    stem = name.rsplit("_", 1)[0] if name.endswith("region") else name
    best = [i for i in range(m.nbody) if (m.body_id2name(i) or "").startswith(stem)]
    return d.xpos[min(best, key=lambda i: len(m.body_id2name(i)))].copy() if best else None


def project(m, d, cam: str, p) -> tuple:
    """(u, v) of world point p in camera cam's image, [0, 1] inside the image (read-only)."""
    c = m.camera_name2id(cam)
    v = d.cam_xmat[c].reshape(3, 3).T @ (p - d.cam_xpos[c])
    f = 0.5 / np.tan(np.radians(m.cam_fovy[c]) / 2)
    return 0.5 + f * v[0] / -v[2], 0.5 - f * v[1] / -v[2]


def start_class(o, state: np.ndarray, fx: dict, carried: list, n_self: int = 100, n_lean: int = 40, mm: float = 1.0) -> tuple:
    """('leaning' | 'self_moving' | 'clean', detail) of a settled state: self motion over
    n_self zero steps (> mm L1 per object, or a joint drifting > 1 mm / 0.001 rad); leaning: a carried object moved 10 m down
    makes another object move > mm (L1) more than in the unmodified scene over n_lean zero steps."""
    m = o.env.sim.model
    names, adr, hj = free_names(m), free_adr(m), hinge_joints(m)
    l1 = lambda a_, b_: np.abs(object_pos(m, a_) - object_pos(m, b_)).sum(axis=1) * 1000
    base = l1(zero_episode(o, state, fx, n_lean), state)
    for t in carried:
        if t not in names:
            continue
        k = names.index(t)
        st = state.copy()
        st[1 + adr[k] + 2] -= 10.0
        st[1 + m.nq:] = 0.0
        extra = l1(zero_episode(o, st, fx, n_lean), state) - base
        extra[k] = 0.0
        if extra.max() > mm:
            return "leaning", f"{names[int(extra.argmax())]}>{t}:{extra.max():.1f}"
    after = zero_episode(o, state, fx, n_self)
    mv = l1(after, state)
    if len(mv) and mv.max() > mm:
        return "self_moving", f"{names[int(mv.argmax())]}:{mv.max():.2f}"
    jd = max(((jn, abs(after[1 + ad] - state[1 + ad])) for jn, ad in hj), key=lambda x: x[1], default=("", 0.0))
    if jd[1] > 0.001:
        return "self_moving", f"{jd[0]}:{jd[1]:.4f}"
    return "clean", ""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="set label (output folder, episode ids R<set>-...)")
    ap.add_argument("--task-ids", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=150, help="scenes kept per task")
    ap.add_argument("--seed0", type=int, default=100000, help="first draw seed; task k uses seed0 + 10000 k + i")
    ap.add_argument("--min-dist-mm", type=float, default=5.0)
    ap.add_argument("--settle", type=int, default=40, help="zero-action steps after the reset before the state is taken")
    ap.add_argument("--check", type=int, default=20, help="further zero-action steps of the stillness check")
    ap.add_argument("--still-mm", type=float, default=0.2, help="max object displacement (L-inf) allowed during the check")
    ap.add_argument("--lift-mm", type=float, default=2.0, help="height above the demos' rest height an object is released from")
    ap.add_argument("--tilt-deg", type=float, default=5.0, help="max change of an object's tilt from its tilt in the demos")
    ap.add_argument("--demo-relative", nargs="*", default=[], metavar="OBJ:BASE",
                    help="place OBJ at its pose relative to BASE in the demos (median offset, demo orientation)")
    ap.add_argument("--max-drift-mm", type=float, default=None,
                    help="reject a draw where an object ends the settle more than this far (mm, horizontal) from its release point; "
                         "default off")
    ap.add_argument("--near-xy", action="store_true",
                    help="measure the distance to the demos over x, y only (LIVING_ROOM scenes: the demos hold ketchup / milk / "
                         "orange juice / salad dressing 2-12 cm in the air, so a settled scene is always 'far' in z); default xyz")
    ap.add_argument("--min-sweep-room-mm", type=float, default=None,
                    help="Open/Close tasks: reject a draw where the moving part comes closer than this (mm) to a movable object; "
                         "default off")
    ap.add_argument("--rank", choices=("none", "maxmin"), default="none",
                    help="maxmin: draw --pool raw scenes first, then settle / check them in greedy max-min order; default none")
    ap.add_argument("--pool", type=int, default=1000, help="--rank maxmin: raw draws per task")
    ap.add_argument("--min-sep", default="auto",
                    help="--rank maxmin: distance floor in mm (xy, L-inf over objects) to the demos, --exclude-sets and the kept "
                         "scenes; auto = 0.5 x the median nearest-neighbour distance among the task's demos")
    ap.add_argument("--exclude-sets", nargs="*", default=[], help="--rank maxmin: sets whose scenes of the task count as taken")
    ap.add_argument("--support-mm", type=float, default=None, help="reject a scene with an object more than this far from its usual height")
    ap.add_argument("--reach-m", type=float, default=None, help="reject a scene with a carried object / destination farther (xy) from robot0_base")
    ap.add_argument("--view-margin", type=float, default=None,
                    help="reject a scene with a carried object / destination projecting outside the agent view grown by this fraction")
    ap.add_argument("--start-class", action="store_true", help="reject leaning and self_moving scenes")
    ap.add_argument("--diag", action="store_true",
                    help="write <set>/<task_id>/draws.csv: verdict of every draw with the worst object (diagnostics only)")
    return ap


def main():
    import h5py
    from libero_cleaner.oracle import EpisodeOracle, assert_frozen
    from libero_generator.runtime.sources import LIBERO_HDF5, SAMPLED, task_of
    a = build_parser().parse_args()
    for tid in a.task_ids:                                              # before any environment is built
        try:
            suite, task = task_of(tid)
        except KeyError:
            raise SystemExit(f"sample_inits.py: unknown task id {tid} (the ids are the task_id column of ops/libero_tasks.csv)") from None
        if not (LIBERO_HDF5 / suite / f"{task}_demo.hdf5").exists():
            raise SystemExit(f"sample_inits.py: {tid}: no demonstration file {LIBERO_HDF5 / suite / f'{task}_demo.hdf5'} "
                             "(LG_LIBERO_HDF5, docs/configuration.md)")
    assert_frozen()
    short = []
    for k, tid in enumerate(a.task_ids):
        suite, task = task_of(tid)
        out = SAMPLED / a.set / tid; out.mkdir(parents=True, exist_ok=True)
        o = EpisodeOracle(suite, task)
        try:
            env = o.env
            with h5py.File(LIBERO_HDF5 / suite / f"{task}_demo.hdf5", "r") as f:
                ref = [np.asarray(f["data"][d].attrs["init_state"], np.float64) for d in f["data"]]
            m = env.sim.model
            ref = [s for s in ref if len(s) == 1 + m.nq + m.nv]
            ref_pos = [object_pos(m, s) for s in ref]
            rest_z = np.median([p[:, 2] for p in ref_pos], axis=0)
            rest_tilt = np.median([object_tilt(m, s) for s in ref], axis=0)
            adr = free_adr(m); n_tipped = 0
            names_ = free_names(m); rel = []
            for spec in a.demo_relative:
                ob, base = (names_.index(n) for n in spec.split(":"))
                qpos = [s_[1:1 + m.nq] for s_ in ref]
                off = np.median([q[adr[ob]:adr[ob] + 3] - q[adr[base]:adr[base] + 3] for q in qpos], axis=0)
                quat = np.median([q[adr[ob] + 3:adr[ob] + 7] for q in qpos], axis=0)
                rel.append((ob, base, off, quat / np.linalg.norm(quat)))
            if rel:
                EpisodeOracle.seed_draw(a.seed0 + 10000 * k); env.reset()
                rest_tilt = object_tilt(m, zero_episode(o, ref[0], EpisodeOracle.fixture_poses_of(env), a.settle))
            sweep = None                                                   # (target, open) of a single Open / Close goal
            if a.min_sweep_room_mm is not None:
                from libero_generator.runtime.sources import LIBERO_ROOT
                from libero_generator.tasks.bddl import read
                from libero_generator.tasks.resolve import resolve
                spec = resolve(read(LIBERO_ROOT / "bddl_files" / suite / f"{task}.bddl"))
                if spec.primitive == "open_close":
                    sweep = (spec.args["target"], bool(spec.args["open"]))
            rows, i, n_moving, n_drift, n_sweep = [], 0, 0, 0, 0
            n_rule = {"support": 0, "reach": 0, "view": 0, "leaning": 0, "self_moving": 0}
            diag, hj = [], hinge_joints(m)
            ref_hj = np.asarray([[s_[1 + ad] for _, ad in hj] for s_ in ref]) if hj else None
            rules = a.support_mm is not None or a.reach_m is not None or a.view_margin is not None or a.start_class
            if rules:
                from libero_generator.runtime.sources import LIBERO_ROOT
                pairs = goal_pairs((LIBERO_ROOT / "bddl_files" / suite / f"{task}.bddl").read_text())
                carried = list(dict.fromkeys(ob for ob, _ in pairs))
                ends = list(dict.fromkeys([ob for ob, _ in pairs] + [de for _, de in pairs]))
                if a.support_mm is not None:                                # usual height: demos settled in the episode loop
                    EpisodeOracle.seed_draw(a.seed0 + 10000 * k); env.reset()
                    fx_ref = EpisodeOracle.fixture_poses_of(env)
                    usual_z = np.median([object_pos(m, zero_episode(o, s_, fx_ref, a.settle))[:, 2] for s_ in ref[:10]], axis=0)

            def note(verdict, state_, drift, worst="", value=float("nan")):
                if not a.diag:
                    return
                d = dict(draw_seed=seed, verdict=verdict, worst=worst, value=round(float(value), 2),
                         drift_obj=names_[int(drift.argmax())] if len(drift) else "", drift_mm=round(float(drift.max()), 1) if len(drift) else 0.0)
                for (jn, ad), col in zip(hj, (ref_hj.T if hj else [])):
                    d[jn] = round(float(state_[1 + ad]), 4)
                    d[jn + "_demo"] = f"{col.min():.4f}..{col.max():.4f}"
                diag.append(d)

            def draw(seed_):
                """The environment's reset from draw seed_, objects put back to their rest height (nothing run yet)."""
                EpisodeOracle.seed_draw(seed_)
                env.reset()
                fx_ = EpisodeOracle.fixture_poses_of(env)
                st0_ = np.asarray(env.sim.get_state().flatten(), np.float64)
                for a_i, z in zip(adr, rest_z):
                    st0_[1 + a_i + 2] = z + a.lift_mm / 1000
                for ob, base, off, quat in rel:
                    st0_[1 + adr[ob]:1 + adr[ob] + 3] = st0_[1 + adr[base]:1 + adr[base] + 3] + off
                    st0_[1 + adr[ob] + 3:1 + adr[ob] + 7] = quat
                st0_[1 + m.nq:] = 0.0
                return st0_, fx_

            def judge(st0, fx):
                """Settle st0 in the episode loop and check it: (verdict, settled state, worst object, value, nearest demo mm)."""
                nonlocal n_moving, n_drift, n_sweep, n_tipped
                state = zero_episode(o, st0, fx, a.settle)
                p = object_pos(m, state)
                drift = np.abs(p - object_pos(m, st0))[:, :2].max(axis=1) * 1000 if len(p) else np.zeros(0)
                if a.max_drift_mm is not None and len(p) and drift.max() > a.max_drift_mm:
                    n_drift += 1; note("drift", state, drift, names_[int(drift.argmax())], drift.max()); return "drift", state, None
                dt_ = np.abs(object_tilt(m, state) - rest_tilt) if len(p) else np.zeros(0)
                if len(p) and dt_.max() > a.tilt_deg:
                    n_tipped += 1; note("toppled", state, drift, names_[int(dt_.argmax())], dt_.max()); return "toppled", state, None
                after = zero_episode(o, state, fx, a.check)
                moved = float(np.abs(object_pos(m, after) - p).max()) * 1000 if len(p) else 0.0
                if moved > a.still_mm:
                    n_moving += 1
                    note("moving", state, drift, names_[int(np.abs(object_pos(m, after) - p).max(axis=1).argmax())], moved)
                    return "moving", state, None
                ax = slice(0, 2) if a.near_xy else slice(0, 3)
                near = min((float(np.abs(p[:, ax] - q[:, ax]).max()) * 1000 for q in ref_pos if q.shape == p.shape), default=float("nan"))
                if near < a.min_dist_mm:
                    note("near_demo", state, drift, "", near); return "near_demo", state, None
                if sweep is not None:                                      # read-only: the environment's sim after the stillness check
                    from libero_generator.primitives.open_close.articulation import find_joints, sweep_room, sweep_target
                    room = min((sweep_room(env, J_, sweep_target(env, J_, sweep[1])) for J_ in find_joints(env, sweep[0])),
                               key=lambda r_: r_[0])
                    if room[0] * 1000 < a.min_sweep_room_mm:
                        n_sweep += 1; note("sweep", state, drift, room[1] or "", room[0] * 1000); return "sweep", state, None
                if rules:
                    bad = rule_check(state, fx, p)
                    if bad is not None:
                        n_rule[bad[0]] += 1; note(bad[0], state, drift, bad[1], bad[2]); return bad[0], state, None
                note("kept", state, drift, names_[int(dt_.argmax())] if len(p) else "", near)
                return "kept", state, near

            def rule_check(state, fx, p):
                """The start-state rules on a settled state: None, or (rule, worst, value)."""
                if a.support_mm is not None and len(p):
                    dz = np.abs(p[:, 2] - usual_z) * 1000
                    if dz.max() > a.support_mm:
                        return "support", names_[int(dz.argmax())], dz.max()
                if a.reach_m is not None or a.view_margin is not None:
                    zero_episode(o, state, fx, 0)                          # the environment's sim at this state (read-only below)
                    d_ = env.sim.data
                    rb = d_.xpos[m.body_name2id("robot0_base")][:2].copy()
                    for n_ in ends:
                        q_ = body_xyz(m, d_, n_)
                        if q_ is None:
                            continue
                        r_ = float(np.linalg.norm(q_[:2] - rb))
                        if a.reach_m is not None and r_ > a.reach_m:
                            return "reach", n_, r_
                        if a.view_margin is not None:
                            u_, v_ = project(m, d_, "agentview", q_)
                            out_ = max(-u_, u_ - 1, -v_, v_ - 1)
                            if out_ > a.view_margin:
                                return "view", n_, out_
                if a.start_class:
                    cls, det = start_class(o, state, fx, carried)
                    if cls != "clean":
                        return cls, det, float("nan")
                return None

            def save(seed_, state, fx, near, extra=None):
                names = sorted(fx)
                np.savez_compressed(out / f"{seed_}.npz", init_state=state, suite=suite, task_name=task, draw_seed=seed_, settle_steps=a.settle,
                                    fixture_names=np.array(names), fixture_pos=np.array([fx[n][0] for n in names]),
                                    fixture_quat=np.array([fx[n][1] for n in names]), nearest_reference_mm=near)
                rows.append(dict(episode_id=f"R{a.set}-{tid}-{seed_}", draw_seed=seed_, nearest_reference_mm=round(near, 2), **(extra or {})))

            ranked, floor = [], None
            if a.rank == "none":
                while len(rows) < a.n and i < 20 * a.n:
                    seed = a.seed0 + 10000 * k + i; i += 1
                    st0, fx = draw(seed)
                    verdict, state, near = judge(st0, fx)
                    if verdict == "kept":
                        save(seed, state, fx, near)
            else:
                from libero_generator.runtime.spread import MaxMin, auto_floor, nearest, spacing
                demo_xy = np.asarray([q[:, :2] for q in ref_pos])
                excl = []
                for s_ in a.exclude_sets:
                    for f_ in sorted((SAMPLED / s_ / tid).glob("*.npz")):
                        st_ = np.load(f_)["init_state"]
                        if len(st_) == 1 + m.nq + m.nv:
                            excl.append(object_pos(m, st_)[:, :2])
                excl = np.asarray(excl).reshape(-1, len(adr), 2)
                floor = auto_floor(demo_xy) if a.min_sep == "auto" else float(a.min_sep)
                seeds, pool, draws = [], [], []
                for j in range(a.pool):
                    seed = a.seed0 + 10000 * k + j
                    st0, fx = draw(seed)
                    seeds.append(seed); draws.append((st0, fx)); pool.append(object_pos(m, st0)[:, :2])
                pool = np.asarray(pool).reshape(-1, len(adr), 2)
                mm_ = MaxMin(pool, np.concatenate([demo_xy, excl]) if len(excl) else demo_xy, floor)
                g001_nn = nearest(pool, excl)
                while len(rows) < a.n and (j := mm_.next()) is not None:
                    seed = seeds[j]; i += 1
                    nn = float(mm_.nn[j])
                    verdict, state, near = judge(*draws[j])
                    ranked.append(dict(try_=i, draw_seed=seed, verdict=verdict, nn_mm=round(nn, 2), blocked=mm_.blocked()))
                    if verdict == "kept":
                        mm_.accept(j)
                        save(seed, state, draws[j][1], near, dict(rank=len(rows) + 1, nn_mm=round(nn, 2),
                                                                  nearest_excluded_mm=round(float(g001_nn[j]), 2)))
                    else:
                        mm_.reject(j)
                if ranked:
                    with open(out / "ranked.csv", "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(ranked[0])); w.writeheader(); w.writerows(ranked)
            if diag:
                with open(out / "draws.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(diag[0])); w.writeheader(); w.writerows(diag)
            if not rows:
                raise RuntimeError(f"{tid}: no scene kept of {i} draws ({n_moving} still moving, {n_tipped} toppled, {n_drift} drifted)")
            with open(out / "index.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(tid, len(rows), "kept of", i, "draws;", n_moving, "still moving;", n_tipped, "toppled;" + (f" {n_drift} drifted;" if a.max_drift_mm is not None else "")
                  + (f" {n_sweep} sweep-blocked;" if sweep is not None else "")
                  + ("".join(f" {v} {r};" for r, v in n_rule.items() if v) if rules else ""), "nearest reference mm min/median",
                  round(min(r["nearest_reference_mm"] for r in rows), 1), round(float(np.median([r["nearest_reference_mm"] for r in rows])), 1), flush=True)
            if len(rows) < a.n:
                short.append(f"{tid} {len(rows)}/{a.n}")
            if a.rank == "maxmin":
                kept_xy = pool[mm_.kept]
                sp, sp_all = spacing(kept_xy), spacing(kept_xy, np.concatenate([demo_xy, excl]) if len(excl) else demo_xy)
                print(tid, f"maxmin: pool {len(pool)}, floor {floor:.1f} mm; kept spacing min/median {sp.min():.1f}/{np.median(sp):.1f} mm,"
                      f" incl. demos + excluded {sp_all.min():.1f}/{np.median(sp_all):.1f} mm; {mm_.blocked()} draws below the floor left", flush=True)
        finally:
            o.close()
    if short:
        raise SystemExit("sample_inits.py: fewer scenes kept than --n: " + ", ".join(short))


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    main()
