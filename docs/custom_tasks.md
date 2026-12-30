# Custom tasks: making demonstrations for your own BDDL

A task is a BDDL file plus one or more initial states. `scripts/make_demos.py` takes both and writes accepted
demonstrations: it resolves the goal to primitives, plans and executes the motion in the simulator,
replays every episode open-loop in a fresh environment and keeps it only when it reproduces itself. The BDDL may
live in any directory; nothing is written beside it.

A new goal on the scene of one of the examples works with that example's initial states and options, as far as the
skills solve the goal. Any other BDDL needs initial states in the format described under "Inputs"; "Initial states
for a new scene" below shows how to make them. Building the image and running an example are in README.md, the ten
examples in examples/README.md.

## A new goal on the scene of an example

**The init regions of the example BDDLs are placeholders.** LIBERO's BDDL places objects only by `On` a table region
(or a fixture region with a site); it cannot express a mug standing inside the microwave, a bowl in a closed drawer
or a can on a shelf board. In `microwave_mug_to_plate.bddl`, for example, the `:init` block puts the mug `On` a small
table region (`white_yellow_mug_1_safe_region`) beside the other objects; that region only gives the object a
collision-free place when the environment is built. The true layout (the mug inside the microwave, the door open) is
in `inits/*.npz`: the initial state is loaded after the environment's reset and overrides every placement the BDDL made. What
the generator reads from the BDDL is the scene content (fixtures, objects, regions and their sites), the objects of
interest, the goal and the instruction.

So a BDDL with the same `:fixtures`, `:objects` and `:regions` and another goal can use the example's initial
states. Procedure, for "put the cream cheese on the plate" on the scene of `microwave_mug_to_plate`:

1. Copy the BDDL into the workspace:

   ```
   mkdir -p workspace/tasks
   cp examples/microwave_mug_to_plate/microwave_mug_to_plate.bddl workspace/tasks/cheese_on_plate.bddl
   ```

2. Edit three blocks of `workspace/tasks/cheese_on_plate.bddl` and leave the rest (regions, fixtures, objects, init)
   as it is:

   ```
   (:language put the cream cheese on the plate)
   (:obj_of_interest
     cream_cheese_1
   )
   (:goal
     (And (On cream_cheese_1 plate_1))
   )
   ```

3. Run with the example's initial states and options:

   ```
   docker/run_sim.sh python scripts/make_demos.py --bddl /work/tasks/cheese_on_plate.bddl \
       --inits examples/microwave_mug_to_plate/inits/0000.npz examples/microwave_mug_to_plate/inits/0001.npz \
       --options examples/microwave_mug_to_plate/options.json --camera 256 \
       --out /work/demos/cheese_on_plate --n 2
   ```

This ends with `{"accepted": 2, "attempts": 2, "end": "at_target"}`. Objects and fixtures cannot be added or removed
without new initial states, because the state vector belongs to the compiled scene. A table region can be added (the
`*_goal_region` blocks of the other examples show the form): it does not change the state vector. A new goal is
solved only when the skills cover it.

**List every object the motion moves in `:obj_of_interest`.** The collision rule exempts only these
objects; any other object that moves more than 1 mm from its settled pose makes the attempt a `collision`. The
object an `On` or `In` literal moves must be listed, and the block must stand directly before `(:init ...)`, where
the oracle reads it: a BDDL that breaks either rule is refused before the first attempt. The rule also includes
objects the goal does not name, which no check can find for you: one that rides on a part the task moves, and one
that shifts when the
target is put on it or pushed against it (a plate that stays in place needs no entry; one that shifts by more than 1 mm when the target is let go costs the release tail, see "The release tail"). On the scene of
`open_drawer_take_bowl`, the goal
`(And (Open wooden_cabinet_1_top_region) (In cream_cheese_1 wooden_cabinet_1_top_region))` with only `cream_cheese_1`
listed ends as a `collision` (the bowl that lies in the drawer moves 150 mm with it); with `akita_black_bowl_1`
listed as well, 2 of 2 attempts are accepted.

## Inputs

**BDDL** (`--bddl TASK.bddl`). An ordinary LIBERO BDDL problem. The goal is one `On`, `In`, `Open`, `Close`,
`Turnon` or `Turnoff` literal or a conjunction of them ("Goals and primitives" below); a conjunction is executed in
the order of the instruction (docs/sequences.md). The BDDL and the initial states are checked before the first
attempt, and a defect stops the call with a message that names it.

**Initial states** (`--inits A.npz B.npz ...`). One npz per state; the state index of an episode is the position of
its file in the list.

| key | shape, dtype | content |
|---|---|---|
| `init_state` | (1 + nq + nv,), float | the flattened MuJoCo state of the model compiled for this BDDL: time, joint positions `qpos` (robot arm and fingers, fixture joints, and 7 values per movable object: position and quaternion w x y z), joint velocities `qvel`. It is the vector the oracle sets with `set_state_from_flattened` after the reset, before the 10 settle steps |
| `fixture_names` | (k,), str | names of the fixed bodies of the model: every body without a joint that is not part of the robot (e.g. `table`, `microwave_1_main`, `wooden_cabinet_1_base`) |
| `fixture_pos` | (k, 3), float | their `body_pos` in the compiled model (the position relative to the parent body: the world position for a root body), metres |
| `fixture_quat` | (k, 4), float | their `body_quat` in the compiled model, w x y z |

The fixture poses are needed because the environment re-draws fixtures at every reset and `set_state` does not restore them.

Where a state comes from:

- The examples' `inits/*.npz` can be re-used for any BDDL with the same fixtures and objects.
- `ops/scenes/<episode>.npz` are the initial states of the 200 reference scenes of the LIBERO tasks, in the same
  format (docs/recipe_four_suites.md).
- `scripts/sample_inits.py` draws new states for LIBERO tasks only (task ids of `ops/libero_tasks.csv`).
- `ops/scenes/` can be used with `make_demos.py` too: the BDDL of a LIBERO task is in the image, at
  `/workspace/LIBERO-plus/libero/libero/bddl_files/<suite>/<task>.bddl`. The per-task options of the base
  configuration apply only when `--name` ends with the task's id (`--name RU-G-02` for `G-02` of
  `ops/libero_tasks.csv`).
- For a new scene, make the states with the simulator ("Initial states for a new scene" below). A state must be a
  state of the model compiled for the BDDL; with zero actions every object must stay where it is (an object that
  moves by itself is a `collision` whatever the robot does); and the goal must not hold yet.

### Initial states for a new scene

When the `:init` block of your BDDL is the real layout (every object `On` a table region or a fixture region, as in
the LIBERO files), the environment's own reset places the objects, and a state is what the simulator holds after
they have come to rest. Save this as `workspace/tasks/make_inits.py`:

```python
"""Initial states for a BDDL whose :init block is the real layout: python make_inits.py TASK.bddl OUT_DIR [N]"""
import sys
from pathlib import Path

import numpy as np
from libero_cleaner.oracle import EpisodeOracle

bddl, out, n = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 5
out.mkdir(parents=True, exist_ok=True)
oracle = EpisodeOracle(str(bddl.parent), bddl.stem)      # the environment the demonstrations are made and checked in
env = oracle.env
still = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)     # no motion, gripper open
for i in range(n):
    env.reset()                                          # draws the fixtures and places the objects as :init says
    for _ in range(50):                                  # let the objects come to rest
        env.step(still)
    # To change the layout, edit env.sim.data.qpos here (7 values per object: position, quaternion w x y z),
    # call env.sim.forward() and step again until nothing moves.
    fixtures = EpisodeOracle.fixture_poses_of(env); names = sorted(fixtures)
    np.savez(out / f"{i:04d}.npz", init_state=env.sim.get_state().flatten(), fixture_names=np.array(names),
             fixture_pos=np.array([fixtures[k][0] for k in names]), fixture_quat=np.array([fixtures[k][1] for k in names]))
oracle.close()
```

and run it in the image, then the generator on its output:

```
docker/run_sim.sh python /work/tasks/make_inits.py /work/tasks/my_task.bddl /work/inits/my_task 5
docker/run_sim.sh python scripts/make_demos.py --bddl /work/tasks/my_task.bddl \
    --inits /work/inits/my_task/0000.npz /work/inits/my_task/0001.npz --out /work/demos/my_task --n 2
```

Every reset draws another placement inside the regions of the BDDL, so the N states differ. How much they
differ is what the regions allow: the variety of a dataset comes from its initial states. A seed changes the plan
on the same state only a little (the hand's path by about 2 cm on average) and leaves the first image as it is. On a copy of the
libero_goal task `put_the_bowl_on_the_plate` under another file name, three states made this way gave 3 of 3
accepted demonstrations. A layout that `:init` cannot express (an object inside a closed drawer or the microwave,
as in most of the examples) is made at the marked place by setting the object's seven `qpos` values. Give the BDDL
a file name of its own: the model signature is kept by file name, and the name of a LIBERO task or of an example
with another scene is refused.

**Flags.**

| flag | default | meaning |
|---|---|---|
| `--name NAME` | `RU-T-<four digits>` from the BDDL's file name | prefix of the episode ids, of the form `R<set>-<a>-<b>` (letters and digits, exactly two `-`), e.g. `RU-T-0042`. When `<a>-<b>` is the id of a LIBERO task (`G-02`), that task's options of the base configuration apply, with a note |
| `--out DIR` | required | output directory: a path under `/work`, or a relative path, which is taken under the workspace. Any other path inside the container is refused, because it would not be kept (docs/troubleshooting.md) |
| `--n N` | 5 | accepted demonstrations wanted |
| `--options FILE.json` | none | `{"set": [...], "set_task": [...]}`: options added to the base configuration |
| `--set key=value ...` | none | single options, applied last |
| `--camera PIXELS` | `LG_CAMERA`, else 256 | side of the square camera images, from 16 to 2048; does not change the motion |
| `--env-seed N` | `LG_ENV_SEED`, else 42 | seed of the environment |
| `--control-freq HZ` | `LG_CONTROL_FREQ`, else 20 | control steps per second; the planner and the metrics are written for 20, another value runs with a warning and is untested |
| `--attempt-timeout S` | 600 | wall-time cap of one attempt in seconds; 0 = no cap |
| `--wall-cap H` | 3 | the call stops after H hours of attempt time; the next call into the same `--out` continues |
| `--zero-acc-wall S` | 3600 | the task ends after S seconds of attempt time without an acceptance, summed over every call into the same `--out`; 0 = no cap |

`python scripts/make_demos.py --help` lists the rest. For a task on the scene of an example, pass that example's
`options.json`: it switches on the skills the scene needs (docs/configuration.md).

## What one attempt does

One attempt is one initial state with one seed. Attempts go round the initial states with the nominal plan first
(no seed), then with seeds 1, 2, ... An attempt that fails is generated again on the same state with up to three
other seeds. An attempt is accepted when:

1. the generation is valid: the goal (`done`) is reached, no object outside `:obj_of_interest` moved more than 1 mm
   (L1 distance from its pose after the 10 settle steps), and no target toppled (a target that starts within 10° of
   upright must end within 45° of it; a target still held at the end is not judged);
2. the float32 actions, replayed open-loop in a fresh environment, reach the goal at the same step without a
   collision;
3. a target still in the gripper at the end does not hang tilted (a plate is carried on its edge by design and is
   not judged by this rule);
4. every action lies in [-1, 1];
5. the action sequence differs from every accepted one of this task.

One line is printed per finished attempt (`[<name>] accepted a/N attempts k/4N <episode> <reason> <seconds>s`) and
nothing while an attempt runs; `k` does not count `goal_at_start` attempts, which use no budget. A rejected attempt adds the detail, for example
`collision 324.6s (plate_1 moved 220.7 mm, over 1 mm from step 253, touched by white_yellow_mug_1_main (cause: robot))`.

The task ends when `--n` episodes are accepted or a budget ends it; the last line names the end:

| `end` | condition |
|---|---|
| `at_target` | `--n` accepted |
| `cap_4N` | 4 n attempts made |
| `excluded_budget` | no acceptance after 2 n attempts |
| `needs_skill` | every state is out (infeasible, or the goal already held in it) and the planner named a missing skill |
| `wall_cap` | `--wall-cap` hours of attempt time in this call; call again with the same `--out` |
| `excluded_time` | no acceptance after one hour of attempt time, summed over every call into the same `--out`; `--zero-acc-wall SECONDS` moves the limit |
| `infeasible_deterministic` | every state is out: the planner proved it infeasible and named no skill, or the goal already held in it |
| `goal_at_start` | the goal already holds in every initial state given: change the goal or the states |
| `repeated_error` | the same exception ended two consecutive attempts |
| `no_model_signature` | the model signature of the task could not be made (docs/troubleshooting.md) |
| `no_attempt_left` | no state and seed is left to try |
| `interrupted` | Ctrl-C or `docker stop`; call again with the same `--out` |

A state the planner proves infeasible is not tried again with other seeds. Exit statuses:
docs/troubleshooting.md.

## Outputs

```
DIR/npz/<episode>.npz          accepted episodes
DIR/records/<name>.jsonl       one JSON line per attempt (`kind: attempt`); a `header` line when a call brings new initial
                               states, a `resume` line for every call after the first, a `task_end` line per call
DIR/runs/<episode>/            result.json and log.npz of the run kept for every attempt
DIR/runs_cand/, runs_retry/, runs_retry_cand/   the candidate and retry runs
DIR/skill_requests.jsonl       one line per call that ends with needs_skill
```

Episode ids are `<name>-<state:04d>[_s<seed>]`. A call with the same `--out` continues: recorded attempts are not
repeated. A call whose BDDL, initial states, step budget, camera size, environment seed or control rate differ from
the recorded ones stops with a message; use a new `--out`. Options that differ are not refused: the call prints a
note, and the recorded attempts are not made again with the new options. Generation is deterministic, so deleting an npz does not drop a demonstration (the next call makes the
same episode again): exclude the episode downstream instead.

### The demonstration npz

T is the number of frames and of actions. All arrays are sampled at the control rate, 20 Hz unless
`--control-freq` was given (one control step = 0.05 s; `control_freq` in `meta`). Frame t is
the observation before action t. Positions are in metres in the simulator's world frame (z up).

| key | shape, dtype | content |
|---|---|---|
| `front` | (T, S, S, 3) uint8 | RGB image of the `agentview` camera, S = the camera size (256 by default), rotated by 180° (`[::-1, ::-1]`) relative to the array the environment returns |
| `wrist` | (T, S, S, 3) uint8 | RGB image of the wrist camera (`robot0_eye_in_hand`), rotated in the same way |
| `state` | (T, 8) float32 | end-effector position x y z (m, world frame); end-effector orientation as an axis-angle vector (rad); the two finger joint positions (m; opposite signs, about ±0.04 open) |
| `action` | (T, 7) float32 | the action given to the environment, every value in [-1, 1]. Values 0-5 are OSC_POSE deltas: the controller scales them linearly to an offset of its goal pose of ±0.05 m per axis (0-2) and ±0.5 rad as an axis-angle vector (3-5) per control step. Value 6 is the gripper command: -1 = open, +1 = close |
| `joint_pos` | (T, 7) float32 | the seven arm joint angles (rad) |
| `eef_quat` | (T, 4) float32 | end-effector orientation as a quaternion, x y z w |
| `init_state` | (1 + nq + nv,) float64 | the initial state the episode started from |
| `fixture_names`, `fixture_pos`, `fixture_quat` | (k,), (k, 3), (k, 4) float64 | the fixture poses the episode started from (quaternion w x y z) |
| `object_names` | (n,) str | the movable objects |
| `object_pos` | (T, n, 3) float32 | their positions (m, world frame) |
| `object_quat` | (T, n, 4) float32 | their orientations, w x y z |
| `joint_names` | (m,) str | hinge and slide joints of the fixtures (e.g. `microwave_1_microjoint`) |
| `joint_qpos` | (T, m) float32 | their positions (rad for a hinge, m for a slide) |
| `meta` | 0-d str | a JSON object: `instruction` (stored only here), `goal`, `targets`, `obj_of_interest`, `bddl`, `release`, `primitives` (the primitives the episode ran, in order) and bookkeeping fields |

Frame 0 is the state after the oracle's 10 settle steps. Every episode starts there with the fingers half closed
(finger joints at about ±0.021 m), not open at ±0.04 m as in LIBERO's own demonstrations; the first actions open or
close them.

Note the two quaternion orders: `eef_quat` is x y z w, `object_quat` and `fixture_quat` are w x y z. Paths in `meta`
and in the records are container paths (docs/configuration.md).

**The release tail.** The oracle ends an episode at the first step at which the goal holds, often while the hand still
holds the object. `make_demos.py` extends an accepted episode past that step: the gripper opens and the hand
retreats 25 mm straight up. `meta["release"]["done_step"]` is the number of actions up to the goal, which is the
length of the episode as the oracle runs it; frames and actions from that index on are the tail. When the tail's own
checks do not pass, `meta["release"]["extended"]` is false and the npz ends at the step the goal is reached, without
the letting go and the retreat. The episode is still accepted (it is the episode as the oracle judges it); the
attempt line says so (`accepted ... (no release tail, ...)`) and `dataset_qc scan` marks it `ep.no_release`, verdict
`review`. The reason is in `meta["release"]["reasons"]`:

| reason | letting go ... |
|---|---|
| `collision` | moved an object outside `:obj_of_interest` by more than 1 mm, typically the plate or bowl the target is put on: list that object in `:obj_of_interest` and the tail is kept |
| `displacement` | moved such an object by more than 0.5 mm beyond what it had moved up to the goal; same remedy |
| `goal_lost` | made the goal false, e.g. the object held above a region rolled off it |
| `topple_final` | left the target toppled, or the target had already slipped out of the grasp and was falling |

With the last two the episode stops at a state that does not last: leave it out of a training set unless its last
frames show what you want.
Cut the arrays at
`done_step` if you do not want the tail.

Loading one episode:

```python
import json
import numpy as np

z = np.load("workspace/demos/microwave_mug_to_plate/npz/RX-E-0001-0000.npz")
meta = json.loads(str(z["meta"]))
rel = meta.get("release") or {}
done = rel["done_step"] if rel.get("extended") else len(z["action"])
print(meta["instruction"], "| T =", len(z["action"]), "| done at", done)
for t in range(done):                      # the observation before action t, then action t
    image, wrist, state, action = z["front"][t], z["wrist"][t], z["state"][t], z["action"][t]
```

Conversion to a training format (LeRobot, RLDS, LIBERO HDF5) is not part of this repository.
`python scripts/demo_video.py DIR` writes one video per demonstration to `DIR/video/`.

### Records

`DIR/records/<name>.jsonl` holds one JSON line per attempt (`kind: "attempt"`) with the episode, the state, the
seed, `accepted` and `reason`. For a `collision`, `collision_info` says which object moved, how far, from which
step, what touched it and whether the robot or the scene caused it; for an `infeasible` state, `needs_skill` and
`planner_reject` hold the missing skill and the numbers behind the proof.

| `reason` | meaning |
|---|---|
| `infeasible` | the planner proved that its skills cannot do this state |
| `collision` | a non-target object moved more than 1 mm (in the generation or in the replay) |
| `toppled` | a target that started upright ended tilted 45° or more |
| `generation_failed` | the generation was not valid for another reason than the three above; normally the goal was not reached |
| `replay_mismatch` | the replay did not reach the goal at the same step |
| `toppled_held` | a target still held at the end hangs tilted |
| `goal_at_start` | the goal already holds in this initial state before the robot moves; the state is not used, with any seed |
| `action_range` | an action outside [-1, 1] |
| `duplicate_of:<episode>` | the same action sequence was already accepted |
| `timeout` | the attempt hit `--attempt-timeout` |
| `error:<type>:<message>` | an exception; the next call makes the attempt again |

## When a task fails

- `infeasible` with `needs_skill`: the planner names the skill it lacks (for example `drawer_grasp`, `caddy_grasp`,
  `shelf_side`). Check first whether the skill exists as an option that is off (compare with the examples'
  `options.json`). If it does not, the line in `skill_requests.jsonl` is the request for a new skill
  (docs/developing_skills.md).
- `generation_failed` on the scene of an example: check that the example's `options.json` was passed with
  `--options`.
- `generation_failed` with `(step budget N reached; LG_MAX_STEPS)`: the motion is longer than the step budget
  (docs/configuration.md).
- `collision`: when the object named in the line belongs to the task (it rides on a drawer the task opens, or the
  target is put on it), add it to `:obj_of_interest`. When it does not, the motion hit something.
- `timeout`: a wide grasp search can take longer than the cap on a slow machine. Raise `--attempt-timeout` once
  before concluding (docs/troubleshooting.md).
- `error:...`: the traceback is printed; the same exception in two consecutive attempts ends the task.
- For every other failure, docs/failure_feedback.md describes how to collect what is known about a failed attempt,
  have it judged and retry.

## Goals and primitives

`tasks/resolve.py` reads the goal literals and applies its rules in order; the first rule that matches decides the
primitive. The rules match predicates and the names of regions and objects, never the task name.

| goal literal | primitive | motion |
|---|---|---|
| `In(obj, <container>_contain_region)` | `pick_and_drop` | top grasp, carry, release over an open container (basket, tray, caddy compartment) |
| `In(<bowl>, <container>_contain_region)` | `pick_and_place` | a bowl is wider than the open gripper: rim grasp, set down in the container |
| `On(obj, X)`, X an object or a region with a site | `pick_and_place` | grasp (box, rim, handle, under an overhang), carry, set down in contact |
| `In(obj, <drawer region>)` | `pick_and_place`, after an implicit `Open` of the drawer | set down inside the open drawer |
| `In(obj, <region of an enclosure>)` | `insert` | through a side opening under a ceiling; the enclosures are the microwave and the two-layer shelf (`tasks.resolve.ENCLOSURES`) |
| `Open(X)`, `Close(X)` | `open_close` | drawers (slide joints) and hinged doors |
| `Turnon(X)`, `Turnoff(X)` | `turn_on_off` | a knob hinge with a grip ridge (the stove) |
| a conjunction of these | a sequence | one step per literal, in the order of the instruction (docs/sequences.md) |

What the predicates test: `In` holds when the object's body origin is inside the region box, with or without
contact (a held object counts). `On` an object requires contact in LIBERO; `On` a region is LIBERO's box test, to
which the oracle adds that the object must rest in contact with the region's surface, so that an object held above
a region does not count. Neither tests the orientation, which is why the upright check exists.

Limits:

- An object is grasped across a width below the pad opening (79 mm), by a rim (bowls, plates, mugs), or by a handle
  (mugs, the moka pot, the frying pan). An object that offers none of these is not covered.
- The grasp and carry planners check the gripper and the held object against the scene. The arm links are checked
  only by the planners for enclosed places (shelves, the microwave, under an overhang).
- `pick_and_drop` releases from the carry height; a lowered release exists for fixture compartments only.
- An object put into a drawer can be let go a few centimetres above the drawer floor (seen with the butter: about 5 cm).
  Such an episode is accepted, and `dataset_qc scan` gives it `ep.fall` with the verdict `fail`; no option changes this.
- `insert`: a microwave door opened less than about 76° blocks the carry. A fixture that is not in `ENCLOSURES` is
  not treated as an enclosure.
- The upright check judges only objects whose body z-axis is vertical at the start. The bottles and cartons of
  libero_object are modelled lying in their own frame and are not judged.
- All steps of a sequence share one step budget.

## Terms

| term | meaning |
|---|---|
| task | a BDDL problem: scene (objects, fixtures, regions), goal literals and language instruction |
| goal literal | one predicate of the BDDL goal, e.g. `(On akita_black_bowl_1 plate_1)` |
| primitive | a task unit that achieves one family of goal literals; an ordered chain of skills |
| skill | one motion shared by primitives: an approach and grasp, a carry, a drawer pull (docs/skills.md) |
| initial state | the flattened simulator state an episode starts from, plus the poses of the fixtures |
| demonstration | the float32 actions of one accepted episode with its observations. An action is 7-D, for robosuite's `OSC_POSE` controller: the end-effector's position change (3), its rotation change as an axis-angle vector (3), both scaled to [-1, 1], and the gripper command (-1 open, 1 close), at 20 Hz |
| episode id | `<name>-<state:04d>[_s<seed>]`, e.g. `RX-E-0001-0000_s1`: the task's name (`--name`; `RX-E-<nnnn>` for the examples, `RU-T-<nnnn>` by default), the index of the initial state, and the seed when the attempt was not the first one of the state. The reference episodes are `L-<suite letter>-<task>-<scene>` |
| seed, nominal plan | an attempt without a seed runs the plan the planner prefers (the nominal plan); a seed selects another variant of it (other grasp, path or timing choices), so that a failed state can be tried again and accepted demonstrations differ |
| candidate run | a run the generator makes and may discard while it searches for an accepted one (`runs_cand/`, `runs_retry/`) |
| model signature | a hash of the compiled simulator model of a BDDL, kept by the BDDL's file name; generation refuses a model that is not the recorded one (docs/troubleshooting.md). Messages call the oracle's environment "the evaluator's" |
| SPARC | spectral arc length of the end-effector speed, a smoothness measure (more negative = less smooth) |
| oracle | `EpisodeOracle` in `vendor/libero_cleaner`: runs and judges an episode in a LIBERO-plus environment (reset, initial state, 10 settle steps, the policy steps up to the step budget, the goal and the 1 mm collision rule), and runs only when its code, the benchmark and the simulator are the ones the shipped hashes were made with (docs/troubleshooting.md) |
| workspace | `$LG_WORKSPACE` (default `workspace/` in the checkout; `/work` in the container): everything generation writes |
| release tail | the steps added after the goal (`done`): the gripper opens and the hand retreats |
