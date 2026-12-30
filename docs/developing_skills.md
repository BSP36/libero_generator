# Developing skills: what to do when the existing skills cannot solve a task

The generator covers a task only when its goal resolves to primitives (docs/custom_tasks.md, "Goals and
primitives") and the skills of those primitives can plan the motion for the given initial state. This document
describes how the lack of a skill shows up, where a skill lives and what it must satisfy, and when a new skill is
done. The catalog of the existing skills is in docs/skills.md.

## How the need shows up

| signal | where | meaning |
|---|---|---|
| `NotImplementedError` naming a goal | `tasks/resolve.py` | no rule maps the goal literal to a primitive (add a rule to `RULES` there) |
| `reason: "infeasible"` with `needs_skill` | the attempt lines of `<out>/records/<name>.jsonl` | the planner proved from the geometry that none of its skills applies, and names the missing one (for example `drawer_grasp`, `caddy_grasp`, `shelf_side`, `shelf_place`, `handle_place`, `stacked_inner_grasp`) |
| `end: "needs_skill"` and a line in `<out>/skill_requests.jsonl` | `scripts/make_demos.py` | every initial state of the task ended that way; the line holds the BDDL, the instruction, the skill names, the states and example rejections |

The planner raises `common.infeasible.PlanningInfeasible` with the numbers of the proof in `info` (`check`,
`target`, `needs_skill`, `depends_on`, measured gaps).

Before writing anything, rule out the cheaper explanations:

- The skill may exist as an option that is off. Compare with `examples/*/options.json` and docs/skills.md
  ("Optional skills").
- A timeout is not an infeasibility: raise `--attempt-timeout` once.
- The scene may be impossible at zero margin or rejected only by the generator's own margins
  (docs/failure_feedback.md, classes A and B); neither needs a new skill.
- Measure whether the motion is possible at all: does the object fit the open gripper, can the hand reach the pose,
  does the object stand where the goal wants it.

## Where a skill lives and what it must satisfy

**Files.**

| path | content |
|---|---|
| `src/libero_generator/skills/base.py` | `Skill`, `SkillChain`, the shared tracking parameters |
| `src/libero_generator/skills/__init__.py` | `CATALOG`: the skills listed in docs/skills.md |
| `src/libero_generator/skills/grasp_targets.py` | the grasp-target planners used by `approach_pick` (`TARGETS`) |
| `src/libero_generator/skills/<name>.py` | one skill, or a hook called from a catalogued skill |
| `src/libero_generator/primitives/<name>/policy.py` | the chain: `build()`, `CHAIN` |
| `src/libero_generator/primitives/<name>/params.py` | `CtrlParams`: the flat execution parameters of the primitive |
| `src/libero_generator/common/` | planning code shared by skills and primitives (geometry, clearances, timing) |
| `src/libero_generator/tasks/resolve.py` | `RULES`: goal literal to primitive |

**Contract** (`skills/base.py`). A skill is a subclass of `Skill` with a `name` and

- `start(k, p, R, gap)`: plan from the current state, called once in the step the previous skill finished;
- `update(k, p, R, gap) -> bool`: advance its own phases; True when it is finished;
- `reference(k)`: `(p_ref[k], p_ref[k+1], R_ref[k], R_ref[k+1])`;
- `gripper(k, p, gap)`: the gripper command (default: closed between the close and the release events);
- `summary()`: its entry in `result.json`.

`SkillChain` runs the list returned by `build()`. When a skill reports done, the next one starts and is updated in
the same step. An entry of the list may be a factory `f(k, p, R, gap) -> Skill | None` that is resolved when the
chain reaches it; None skips the entry. Skills share state through the chain: `env`, `prm`, `ctrl`, `var`, `obs`,
`scene`, `tkey`, `gaps`, the gripper events `closed_at`, `touched_at`, `touch_run`, `grasped_at`, `released_at`, and
`hand_ref`, the reference pose where the last motion skill ended.

A skill returns references only. It does not step, reset or set the simulator (`tests/test_invariants.py` scans the
source for such calls). A skill boundary goes only where the motion waits for an event (the grip established, the
object released): the next skill plans from the state at the hand-over, so the hand would slow down at a boundary
inside one continuous motion. When the existing skills do not cover a case, add a skill instead of a branch inside
an existing one.

**Metadata.** Every skill in `CATALOG` carries `META` with the keys `does`, `starts`, `ends`, `applies`,
`variation` and `used_by`, and every primitive carries `CHAIN` (the chain in words). `python scripts/skills_table.py`
regenerates the catalog of docs/skills.md from these fields; `--check` only compares.

**Options.** New behaviour is a field of a parameter dataclass with a default that leaves the existing behaviour
unchanged: a bool that is False, a length or gain that is 0.0, a tuple of zeros, a mode string whose default is the
old mode. Put the field in the primitive's `CtrlParams` (or `common.params.PlanParams` for planning parameters) with
a comment that says what it does and what the default means. The parameters are flat, so `--set key=value` reaches
the field. The code path reads the field and does nothing when it has its default:

```python
if ctrl.my_option:                                   # default False: the existing plan below is untouched
    plan = my_skill.plan(ctx, ...)
```

Gate the new path by the geometry it was written for, not only by the flag: a condition that is too wide changes
scenes that already work. Where the planner can prove that neither the old nor the new path applies, raise
`PlanningInfeasible` with a `needs_skill` name and `depends_on` naming the options the proof depends on. Planning
margins are not reduced to make a plan fit, and speed or jerk limits are not raised to shorten an episode.
Behaviour wanted for one suite only is switched on in `runtime/suite_options.py`, not by a changed default.

**Properties of the simulator and the oracle that a plan must respect.**

- An action is a target, not a motion. The controller moves about a quarter of the commanded offset per step, and
  cruise speeds above about 13 mm/step saturate the actions. Feed-forward inverts the plant model of
  `common/plant.py` on the reference, not on measured velocities.
- Gripper timing depends on the pad gap: closing has 1 step of dead time and 2 steps of ramp, then the gap shrinks
  9.4 mm per step; after an open command the object starts to fall 1.32 + 0.108 × gap [mm] steps later. Use
  `common/gripper.py`, not a constant lead. The command ramp starts at zero in every episode (the fingers are half
  open for the first steps).
- The hand is about 21 cm long along the finger axis (its collision box spans 24-126 mm above the grip site). It,
  not the fingers, decides most grasp-pose collisions.
- Closing off-axis on a box turns the box into alignment with the fingers; the turned footprint must clear the
  neighbours.
- `mj_geomDistance` sometimes returns exactly 0.0 for distant mesh pairs: discard an exact zero without an active
  contact (`common/scene.min_clearance`).
- The goal predicates test positions and contact, not orientation: an `On` goal must end with the object resting in
  contact, and a toppled object still satisfies `In`.
- A speed-up of a search must keep the same floats and the same order of candidates, so that the actions stay
  bit-identical.
- Each `scripts/generate.py` call imports the code afresh: do not edit `src/` while a batch of runs is in progress.

**Working with a coding agent.** The acceptance below is mechanical, so the work suits a coding agent. Hand over
the command that fails, the BDDL, the initial states and the options, the line of `skill_requests.jsonl`, and this
document. Tell it not to edit `vendor/libero_cleaner/`, `ops/oracle/`, `ops/evaluator_models*`,
`metrics/trajectory.py`, `runtime/fidelity.py` or the guard calls in `runtime/episode.py`. Look at the frames of an
accepted episode yourself before accepting the result: the criteria show that nothing else changed, not that the
new motion is a good demonstration.

## Acceptance criteria

1. **Off by default.** Every new field has a default that selects the old behaviour, and the new path is reached
   only through it.
2. **The 200 reference episodes stay bit-identical** (docs/recipe_four_suites.md):

   ```
   scripts/recipe.sh chk ops/recipe/episodes.txt 10
   python3 scripts/recipe_check.py chk --require-all
   ```

3. **The examples stay identical.** For every directory under `examples/`,
   `docker/run_sim.sh python scripts/make_demos.py --example examples/<name> --camera 256 --out /work/demos/<name>`
   must end with all attempts identical to `expected.json`. Use a new `--out` each time.
4. **Tests pass.** `docker/run_sim.sh python -m pytest -q`. Add host tests for the planning parts of the new skill
   (synthetic scenes, no simulator), as the existing files under `tests/` do.
5. **A changed grasp is at least as robust as the one it replaces.** Where the change touches how an object is
   grasped, run a perturbation sweep on the scenes it affects with the old and the new grasp and compare the number
   of valid episodes. `PlanParams.rb_grasp` (dx, dy, dz in m, yaw in deg) shifts every first-contact pose as an
   unmodelled pose error and `rb_place` shifts the release point, for example
   `--set "rb_grasp=(0.003,0.0,0.0,0.0)"`. Sweep a few millimetres and degrees in each direction. Check round
   objects as well as boxes when a grasp planner changes.
6. **The new demonstrations pass quality control.** No `fail` row, and every `review` row looked at
   (`src/dataset_qc/README.md`):

   ```
   docker/run_sim.sh python -m dataset_qc scan /work/demos/<name> /work/demos/<name>/findings.csv
   ```

7. **The result is documented.** The comment at the option's field, a line in docs/skills.md for an optional skill,
   and a regenerated catalog when `META` or `CHAIN` changed.

## Adding an example

An example directory holds `<task>.bddl`, `inits/0000.npz ...`, `options.json` and `expected.json`
(examples/README.md). Copy the BDDL and the initial states into `examples/<task>/` and write `options.json`. Run
`make_demos.py` with `--bddl`, `--inits`, `--options`, `--name` and `--n 5` into two new output directories and
check that both give the same attempts. Write `expected.json` by hand from the attempt lines of
`<out>/records/<name>.jsonl`, in the format of the existing files (`steps` is the record's `done_step`); rejected
attempts are part of it, with `actions_sha16` and `steps` null. Then run the
example with `--example examples/<task>`: it must report every attempt identical. `expected.json` is the record
of aarch64; the record of another platform is `expected.<platform>.json` beside it, made the same way on that
platform (`platform` in the file is the platform key). To ship the example's model
signature, copy its entry from `$LG_WORKSPACE/evaluator_models/<platform>.derived.json` into
`ops/evaluator_models/<platform>.derived.json`.
