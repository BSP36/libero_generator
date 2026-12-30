"""The acceptance oracle: one episode of a LIBERO-plus task, run and judged by a fixed procedure.

The environment is `OffScreenRenderEnv` of the benchmark for one BDDL file, with the camera size, control rate and seed
of the settings below. An episode is: reset -> the given simulator state is set -> SETTLE_STEPS steps of zero action ->
at most MAX_STEPS policy steps, ended by the first step whose goal holds. Every object that is not an object of interest
of the BDDL is watched from the settled state on: when the L1 distance of one of them from its settled position exceeds
COLLISION_M, the episode has collided. success = goal reached and not collided. One more rule is installed in the
benchmark's predicates (`install_support_rule`): `On` of an object and a region that is not on a movable object holds
only while the object touches the static scene.

Settings, each an environment variable read once (a set variable must hold a valid value) and an argument of `EpisodeOracle`:
  LG_MAX_STEPS     the episode step budget, default 300, from 1 to MAX_STEPS_LIMIT (the environment's horizon minus the
                   settle steps)
  LG_CAMERA        the side of the square camera images in pixels, default 256; it does not change the motion
  LG_ENV_SEED      the seed of the environment, default 42
  LG_CONTROL_FREQ  control steps per second, default 20; the planner and the metrics are written for 20
None of them is part of the fingerprint: the shipped reference episodes and golden record were made with the step budget
300, the seed 42 and 20 Hz.

Use `EpisodeOracle(suite, task_name)` once per task (one environment), then `run(actions, init_state, episode_id)`.
Randomness model: the only stochastic input of a replay is the fixture draw made by `env.reset()` from the numpy global
RNG, which is seeded once when the environment is created; draw k of a task is therefore a fixed scene, and which draw an
episode gets depends on how many resets this environment has done before it (not on `episode_id`, which only seeds the
policy). For 42 of the 130 LIBERO tasks no fixture is placed at random and every draw is the same scene. A verdict is
reproduced by passing the saved `fixture_poses` back in (`oracle.fixtures`). Seeding the RNG before a reset (`draw_seed`)
fixes the scene for 102 of the 130 tasks; in the 28 tasks whose articulated fixture has a SAMPLED joint value (drawers,
microwave, stove: KITCHEN_SCENE4/5/6/7/8/10, S-05 ...) the reset consumes a history-dependent number of draws before the
fixture placement, so the seed alone does not determine the scene: the saved fixture file is the reproduction handle,
the seed is a label.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ORACLE_VERSION = "2.0.0"
DEFAULT_MAX_STEPS = 300
SETTLE_STEPS = 10            # zero-action steps between the reset and the policy's first step
ENV_HORIZON = 1000           # the benchmark environment's horizon: its step() raises once this many steps ran since the reset
MAX_STEPS_LIMIT = ENV_HORIZON - SETTLE_STEPS
COLLISION_M = 0.001          # L1 displacement of a watched object from its settled position that counts as a collision
DEFAULT_CAMERA, DEFAULT_ENV_SEED, DEFAULT_CONTROL_FREQ = 256, 42, 20
SETTING_RANGE = dict(LG_CAMERA=(16, 2048), LG_ENV_SEED=(0, 2 ** 32 - 2), LG_CONTROL_FREQ=(1, 100))


def int_setting(name: str, value, default: int | None = None) -> int:
    """The integer of setting `name` given as `value` (a string from the environment, or a number), inside SETTING_RANGE.
    Anything else raises a ValueError that names the setting and its range."""
    lo, hi = SETTING_RANGE[name]; n = None
    if isinstance(value, str):
        if re.fullmatch(r"\s*\d+\s*", value):
            n = int(value)
    elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        n = int(value)
    if n is None or not lo <= n <= hi:
        raise ValueError(f"{name}={value!r} is not valid: it must be an integer from {lo} to {hi}"
                         + (f"; leave it unset for the default {default}" if default is not None else ""))
    return n


def step_budget(value, source: str = "LG_MAX_STEPS") -> int:
    """The episode step budget given as `value` (a string from the environment, or a number): an integer from 1 to
    MAX_STEPS_LIMIT. Anything else raises a ValueError that names `source` and the range, so that a bad value never
    surfaces later as an unrelated error (an empty episode, a step in a terminated environment)."""
    n = None
    if isinstance(value, str):
        if re.fullmatch(r"\s*\d+\s*", value):
            n = int(value)
    elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        n = int(value)
    if n is None or not 1 <= n <= MAX_STEPS_LIMIT:
        raise ValueError(f"{source}={value!r} is not a valid episode step budget: it must be an integer from 1 to {MAX_STEPS_LIMIT} "
                         f"(the simulated environment ends an episode {ENV_HORIZON} steps after its reset, {SETTLE_STEPS} of which are "
                         f"settle steps); leave LG_MAX_STEPS unset for the default {DEFAULT_MAX_STEPS}")
    return n


# the settings of this process (module docstring); a variable that is set must hold a valid value, also when it is empty
MAX_STEPS = step_budget(os.environ["LG_MAX_STEPS"]) if "LG_MAX_STEPS" in os.environ else DEFAULT_MAX_STEPS
CAMERA = int_setting("LG_CAMERA", os.environ["LG_CAMERA"], DEFAULT_CAMERA) if "LG_CAMERA" in os.environ else DEFAULT_CAMERA
ENV_SEED = int_setting("LG_ENV_SEED", os.environ["LG_ENV_SEED"], DEFAULT_ENV_SEED) if "LG_ENV_SEED" in os.environ else DEFAULT_ENV_SEED
CONTROL_FREQ = (int_setting("LG_CONTROL_FREQ", os.environ["LG_CONTROL_FREQ"], DEFAULT_CONTROL_FREQ) if "LG_CONTROL_FREQ" in os.environ
                else DEFAULT_CONTROL_FREQ)
REPO_ROOT = Path(__file__).resolve().parents[3]


def platform_key() -> str:
    """Local change to the vendored package: the machine key of the frozen record,
    '<machine>-py<maj.min>-mujoco<ver>-numpy<ver>'. Same recipe as libero_generator.runtime.platform.platform_key
    (copied, not imported, so this package stays self-contained)."""
    import platform as _pf
    import re as _re
    def _v(mod):
        try:
            return str(__import__(mod).__version__)
        except Exception:  # noqa: BLE001
            return "none"
    key = f"{_pf.machine() or 'unknown'}-py{sys.version_info.major}.{sys.version_info.minor}-mujoco{_v('mujoco')}-numpy{_v('numpy')}"
    return _re.sub(r"[^A-Za-z0-9._-]", "_", key)


# The frozen record is per platform: ops/oracle/frozen.<platform_key>.json, written by
# scripts/oracle_selftest.py --freeze after the golden self-test passed on that machine.
FROZEN_FILE_PLATFORM = REPO_ROOT / "ops" / "oracle" / f"frozen.{platform_key()}.json"
FROZEN_FILE = FROZEN_FILE_PLATFORM
LIBERO_ROOT = Path(os.environ.get("LIBERO_ROOT", "/workspace/LIBERO-plus")) / "libero" / "libero"

# Everything whose change must change the fingerprint: the three files of this package (FINGERPRINT_FILES) and the whole
# benchmark + robosuite trees as IMPORTED (assets and MJCFs where the masses live, bddl and init files, predicates, arenas,
# objects, controller configs), plus the mujoco version.
_HERE = Path(__file__).resolve()
FINGERPRINT_FILES = [
    _HERE, _HERE.with_name("__init__.py"), _HERE.with_name("fixtures.py"),
]
_TREE_ROOTS = {"libero.libero": ["envs", "assets", "bddl_files", "init_files", "benchmark", "__init__.py"], "robosuite": ["."]}


def _tree_digest(root: Path) -> bytes:
    h = hashlib.sha256()
    if root.is_file():
        h.update(root.name.encode()); h.update(root.read_bytes()); return h.digest()
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"):
            h.update(str(p.relative_to(root)).encode()); h.update(p.read_bytes())
    return h.digest()


_FP_CACHE: dict = {}


def fingerprint() -> str:
    """sha256 over the oracle package and the imported benchmark and robosuite trees. Computed once per process. Missing
    files / modules count as missing (a host without the benchmark gets a different fingerprint)."""
    if "fp" in _FP_CACHE:
        return _FP_CACHE["fp"]
    h = hashlib.sha256()
    for p in FINGERPRINT_FILES:
        h.update(str(p.name).encode())
        h.update(p.read_bytes() if p.exists() else b"<missing>")
    for mod, subs in _TREE_ROOTS.items():
        try:
            m = __import__(mod, fromlist=["__file__"]); base = Path(m.__file__).resolve().parent
            h.update(f"{mod}={getattr(m, '__version__', '')}@{base}".encode())
            for sub in subs:
                h.update(sub.encode()); h.update(_tree_digest(base / sub) if (base / sub).exists() else b"<missing>")
        except Exception:  # noqa: BLE001
            h.update(f"{mod}=<unavailable>".encode())
    for mod in ("mujoco",):
        try:
            h.update(f"{mod}={__import__(mod).__version__}".encode())
        except Exception:  # noqa: BLE001
            h.update(f"{mod}=<unavailable>".encode())
    _FP_CACHE["fp"] = h.hexdigest()
    return _FP_CACHE["fp"]


def frozen_record() -> dict | None:
    return json.loads(FROZEN_FILE.read_text()) if FROZEN_FILE.exists() else None


def assert_frozen() -> dict:
    """Refuse to run unless the live fingerprint equals the frozen one for ORACLE_VERSION."""
    rec = frozen_record()
    if rec is None:
        raise RuntimeError(f"no frozen oracle record at {FROZEN_FILE}; run scripts/oracle_selftest.py --freeze first")
    fp = fingerprint()
    if rec.get("version") != ORACLE_VERSION or rec.get("fingerprint") != fp:
        raise RuntimeError("the acceptance oracle changed (its code, the benchmark or the simulator) since it was frozen: "
                           f"frozen {rec.get('version')}/{rec.get('fingerprint', '')[:12]} vs live {ORACLE_VERSION}/{fp[:12]}. "
                           "If you only run the tools: the image was built from other revisions of LIBERO-plus, robosuite or "
                           "mujoco than the Dockerfile names, or a file of the oracle or the benchmark was edited; rebuild the "
                           "image from the unchanged Dockerfile, or restore the files. If you changed the oracle on purpose "
                           "(maintainer): bump ORACLE_VERSION when what it decides changed, re-run scripts/oracle_selftest.py "
                           "--freeze (ops/oracle/README.md).")
    return rec


class ReplayPolicy:
    """A policy that plays a stored action sequence; zeros once it is exhausted."""

    def __init__(self, actions: np.ndarray):
        self.a = np.asarray(actions, dtype=np.float64)
        self.t = 0

    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        self.t = 0

    def get_action(self, obs: dict) -> np.ndarray:
        a = self.a[self.t] if self.t < len(self.a) else np.zeros(self.a.shape[1])
        self.t += 1
        return a.copy()


def _touches_scene(env, name: str) -> bool:
    """A collision geom of object `name` is in contact with a geom that belongs neither to the robot nor to a movable object.
    An object without collision geoms counts as touching."""
    sim = env.sim; model = sim.model

    def geom_ids(obj) -> set:
        out = set()
        for g in getattr(obj, "contact_geoms", []):
            try:
                out.add(model.geom_name2id(g))
            except Exception:  # noqa: BLE001
                pass
        return out
    not_scene = getattr(env, "_lg_not_scene_geoms", None)          # robot geoms and the geoms of every movable object
    if not_scene is None:
        not_scene = {g for g in range(model.ngeom) if (model.geom_id2name(g) or "").startswith(("gripper", "robot", "mount"))}
        for obj in getattr(env, "objects_dict", {}).values():
            not_scene |= geom_ids(obj)
        env._lg_not_scene_geoms = not_scene
    own = geom_ids(env.get_object(name))
    if not own:
        return True
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        if (c.geom1 in own) != (c.geom2 in own):
            if (c.geom2 if c.geom1 in own else c.geom1) not in not_scene:
                return True
    return False


def install_support_rule() -> None:
    """The support rule of the acceptance: `On` of an object and a region that does not belong to a movable object (a region
    of the table or of a fixture) holds only while the object touches the static scene, so that an object held above the
    region, or resting on another object there, does not count. Installed once, into the benchmark's SiteObjectState."""
    from libero.libero.envs.object_states.base_object_states import SiteObjectState
    if getattr(SiteObjectState, "_support_contact_guard", False):
        return
    plain = SiteObjectState.check_ontop

    def check_ontop(self, other):
        holds = plain(self, other)
        if not holds or self.env.get_object(self.parent_name) is not None:
            return holds
        try:
            return _touches_scene(self.env, other.object_name)
        except Exception:  # noqa: BLE001
            return holds
    SiteObjectState.check_ontop = check_ontop
    SiteObjectState._support_contact_guard = True


def make_env(bddl: str, camera: int, control_freq: int, seed: int):
    """The benchmark environment of one BDDL file."""
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=int(camera), camera_widths=int(camera), control_freq=int(control_freq))
    env.seed(int(seed))
    return env


class EpisodeOracle:
    """One environment per task; every episode runs through `run_episode`."""

    def __init__(self, suite: str, task_name: str, record_obs: bool = False, max_steps: int | None = None, camera: int | None = None,
                 seed: int | None = None, control_freq: int | None = None):
        self.max_steps = MAX_STEPS if max_steps is None else step_budget(max_steps, "EpisodeOracle(max_steps)")
        self.camera = CAMERA if camera is None else int_setting("LG_CAMERA", camera)
        self.seed = ENV_SEED if seed is None else int_setting("LG_ENV_SEED", seed)
        self.control_freq = CONTROL_FREQ if control_freq is None else int_setting("LG_CONTROL_FREQ", control_freq)
        self.record_obs = bool(record_obs)
        # an absolute `suite` is a BDDL directory outside the (fingerprinted) LIBERO-plus tree
        bddl = (Path(suite) if os.path.isabs(suite) else LIBERO_ROOT / "bddl_files" / suite) / f"{task_name}.bddl"
        text = bddl.read_text()
        m = re.search(r"\(:language\s+([^)]*)\)", text)
        self.task_name, self.bddl_file = task_name, str(bddl)
        self.language = m.group(1).strip() if m else task_name
        m = re.search(r"\(:obj_of_interest(.*?)\)\s*\(:init", text, re.S)
        self.obj_of_interest = set(m.group(1).split()) if m else set()
        install_support_rule()
        self.env = make_env(self.bddl_file, self.camera, self.control_freq, self.seed)
        horizon = getattr(getattr(self.env, "env", None), "horizon", None)     # the built environment's own limit
        if horizon is not None and self.max_steps + SETTLE_STEPS > int(horizon):
            self.close()
            raise ValueError(f"the episode step budget {self.max_steps} (LG_MAX_STEPS) plus the {SETTLE_STEPS} settle steps exceeds "
                             f"the horizon {int(horizon)} of the environment: at most {int(horizon) - SETTLE_STEPS}")
        self.n_episodes = 0

    @staticmethod
    def seed_draw(draw_seed: int | None) -> None:
        """Seed the numpy global RNG the benchmark's fixture sampler draws from. For 102 tasks the next
        `env.reset()` scene is then a function of `draw_seed` alone; for the 28 tasks with a sampled
        articulated-fixture joint it is not (module docstring) - always save and pin `fixture_poses`
        when a scene must be reproduced."""
        if draw_seed is not None:
            np.random.seed(int(draw_seed) % (2 ** 32 - 1))

    def _episode(self, policy, init_state, episode_id, fixture_poses, draw_seed, stop_at_done, max_steps) -> dict:
        ep = self.n_episodes if episode_id is None else episode_id
        self.seed_draw(draw_seed)
        e = run_episode(self.env, policy, np.asarray(init_state, np.float64), instruction=self.language, policy_seed=self.seed + ep,
                        watch_except=self.obj_of_interest, budget=self.max_steps, fixture_poses=fixture_poses, record_obs=self.record_obs,
                        stop_at_done=stop_at_done, max_steps=max_steps)
        self.n_episodes += 1
        return e

    def run(self, actions: np.ndarray, init_state: np.ndarray, episode_id: int | None = None, fixture_poses: dict | None = None, draw_seed: int | None = None,
            stop_at_done: bool = True) -> dict:
        """The episode with `actions` replayed (zero actions once the sequence is exhausted, up to the step budget). Returns
        success, collided, the per-object max L1 displacement, the done flag, the step of the first done, `done_in_sequence`
        (done at or before the last action of the sequence), the logged end-effector / joint states (after each step) and
        `fixture_poses`, the joint-less body poses this episode's reset drew. Which draw an episode gets depends on the
        environment's reset count (module docstring); a verdict is reproduced by passing the recorded `fixture_poses` back in;
        the default is the next draw.
        stop_at_done=False: the episode does not end at the first done but runs exactly len(actions) steps (no zero padding,
        the step budget does not apply); `first_done` is then the step of the first done, `done` whether the goal holds after
        the last step, and the displacement covers every step."""
        e = self._episode(ReplayPolicy(actions), init_state, episode_id, fixture_poses, draw_seed, stop_at_done, len(actions))
        omd = e["object_max_disp"]; max_disp = float(max(omd.values(), default=0.0))
        return dict(success=e["success"], collided=e["collided"], done=e["done"], total_steps=e["total_steps"],
                    first_done=e["first_done"] if not stop_at_done else (e["total_steps"] if e["done"] else None),
                    done_in_sequence=bool(e["done"] and e["total_steps"] <= len(actions)),    # goal reached by the sequence itself, not during the zero padding
                    max_disp_m=max_disp, object_max_disp=omd, offender=(max(omd, key=omd.get) if omd and max_disp > 0.0 else None),
                    ee_positions=np.asarray(e["ee_positions"]), ee_orientations=np.asarray(e["ee_orientations"]),
                    joint_positions=np.asarray(e["joint_positions"]), gripper_qpos=np.asarray(e["gripper_qpos"]), actions=np.asarray(e["actions"]),
                    obs=e["obs"], elapsed_s=e["elapsed_s"], fixture_poses=e["fixture_poses"], oracle_version=ORACLE_VERSION)

    @staticmethod
    def fixture_poses_of(env) -> dict:
        """pos / quat of every joint-less, non-robot body of the compiled model (fixtures)."""
        m = env.sim.model
        return {m.body_id2name(i): (np.array(m.body_pos[i]), np.array(m.body_quat[i])) for i in range(m.nbody)
                if m.body_jntnum[i] == 0 and m.body_dofnum[i] == 0 and not m.body_id2name(i).startswith(("robot", "gripper", "world", "mount"))}

    def run_policy(self, policy, init_state: np.ndarray, episode_id: int | None = None, fixture_poses: dict | None = None, draw_seed: int | None = None,
                   stop_at_done: bool = True, max_steps: int | None = None) -> dict:
        """Run any policy (`reset(instruction, seed)`, `get_action(obs)`; e.g. a closed-loop tracker generating a candidate)
        through the same episode; the returned `actions` are what was executed, i.e. the candidate open-loop sequence to
        confirm with `run()` on fresh draws.
        stop_at_done=False: the episode continues past the first done until the policy's `episode_over` attribute is true
        (checked before each step) or `max_steps` (default: the step budget) steps ran; `first_done` = step of the first
        done, `done` = the goal holds after the last step."""
        e = self._episode(policy, init_state, episode_id, fixture_poses, draw_seed, stop_at_done, max_steps)
        return dict(success=e["success"], collided=e["collided"], done=e["done"], total_steps=e["total_steps"],
                    first_done=e["first_done"] if not stop_at_done else (e["total_steps"] if e["done"] else None),
                    max_disp_m=float(max(e["object_max_disp"].values(), default=0.0)), object_max_disp=e["object_max_disp"],
                    ee_positions=np.asarray(e["ee_positions"]), ee_orientations=np.asarray(e["ee_orientations"]),
                    actions=np.asarray(e["actions"], np.float32), fixture_poses=e["fixture_poses"], obs=e["obs"], oracle_version=ORACLE_VERSION)

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass


def _pin_fixtures(model, fixture_poses: dict) -> None:
    """Write a recorded fixture draw into the compiled model: every named joint-less body must be found."""
    found = 0
    for i in range(model.nbody):
        name = model.body_id2name(i)
        if name in fixture_poses and model.body_jntnum[i] == 0 and model.body_dofnum[i] == 0:
            model.body_pos[i], model.body_quat[i] = fixture_poses[name][0], fixture_poses[name][1]; found += 1
    if found != len(fixture_poses):
        raise RuntimeError(f"fixture_poses: {found} of {len(fixture_poses)} bodies matched the compiled model")


def _watched(obs: dict, watch_except) -> dict:
    """Settled position of every object the collision rule watches: each `<object>_pos` observation that is not the robot's,
    not relative to the gripper, and not an object of interest."""
    return {k[:-4]: np.asarray(v).copy() for k, v in obs.items()
            if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in watch_except}


def run_episode(env, policy, init_state, instruction: str = "", policy_seed: int | None = None, watch_except=(), budget: int = DEFAULT_MAX_STEPS,
                fixture_poses: dict | None = None, record_obs: bool = False, stop_at_done: bool = True, max_steps: int | None = None) -> dict:
    """One episode (module docstring). `fixture_poses` pins a recorded fixture draw. stop_at_done=False runs past the first
    done: `max_steps` steps (default `budget`), or until the policy's `episode_over` is true."""
    t0 = time.time()
    env.reset()
    if fixture_poses is not None:
        _pin_fixtures(env.sim.model, fixture_poses)
    drawn = EpisodeOracle.fixture_poses_of(env)
    env.sim.set_state_from_flattened(init_state)
    env.sim.forward()
    rest = np.zeros(env.robots[0].action_dim)
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(rest)
    settled = _watched(obs, watch_except); moved: dict = {}

    policy.reset(instruction=instruction, seed=policy_seed)
    log = dict(joint_positions=[], ee_positions=[], ee_orientations=[], gripper_qpos=[], actions=[])
    frames = [{k: np.asarray(v).copy() for k, v in obs.items()}] if record_obs else None      # first the settled observation
    limit = int(budget) if (stop_at_done or max_steps is None) else int(max_steps)
    done, first_done, n = False, None, 0
    while n < limit:
        if not stop_at_done and getattr(policy, "episode_over", False):
            break
        action = policy.get_action(obs)
        obs, _, done, _ = env.step(action)
        n += 1
        log["joint_positions"].append(obs.get("robot0_joint_pos", np.zeros(7)).copy())
        log["ee_positions"].append(obs.get("robot0_eef_pos", np.zeros(3)).copy())
        log["ee_orientations"].append(obs.get("robot0_eef_quat", np.array([1, 0, 0, 0], dtype=np.float64)).copy())
        log["gripper_qpos"].append(obs.get("robot0_gripper_qpos", np.zeros(2)).copy())
        log["actions"].append(action.copy())
        if frames is not None:
            frames.append({k: np.asarray(v).copy() for k, v in obs.items()})
        for name, p0 in settled.items():
            now = obs.get(name + "_pos")
            if now is not None:
                d = float(np.sum(np.abs(np.asarray(now) - p0)))
                if d > moved.get(name, 0.0):
                    moved[name] = d
        if done and first_done is None:
            first_done = n
        if done and stop_at_done:
            break
    collided = any(d > COLLISION_M for d in moved.values())
    return dict(success=bool(done) and not collided, collided=collided, done=bool(done), total_steps=n, first_done=first_done,
                object_max_disp=moved, fixture_poses=drawn, obs=frames, elapsed_s=time.time() - t0, **log)
