<h1 align="center">LIBERO Generator</h1>

<p align="center">
  <b>LIBERO-like robot demonstrations from a BDDL file.</b><br>
  Planned from the simulator's geometry, executed in evaluation physics, kept only when an open-loop replay
  reproduces them. No teleoperation.
</p>

<p align="center">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="platform: Linux aarch64 | x86_64" src="https://img.shields.io/badge/platform-Linux%20aarch64%20%7C%20x86__64-lightgrey">
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-3776ab">
  <img alt="MuJoCo 3.7.0" src="https://img.shields.io/badge/MuJoCo-3.7.0-orange">
</p>

<p align="center">
  <img src="docs/media/hero.gif" width="100%" alt="The ten example tasks, each with its language instruction, generated and verified by LIBERO Generator">
</p>

<p align="center"><sub>
  The ten tasks of <a href="examples/README.md"><code>examples/</code></a>, as generated: front camera, real time.
</sub></p>

A task is a BDDL file plus initial states (Franka Panda, LIBERO scenes). The motion is planned from the simulator's
object poses and collision geometry, and executed and verified in a LIBERO-plus environment.

## Highlights

- **BDDL in, demonstrations out.** `scripts/make_demos.py` takes a BDDL file and initial states and writes the
  accepted demonstrations.
- **Verified, not just generated.** An episode is kept only when its actions alone, replayed in a fresh
  environment, reach the goal and move no other object by more than 1 mm.
- **Five primitives from shared skills.** `pick_and_place`, `pick_and_drop`, `insert`, `open_close` and
  `turn_on_off`, with a composer for goals with several literals.
- **Ten example tasks that are not LIBERO tasks**, each with its BDDL, five initial states, options and expected
  result ([`examples/`](examples/README.md)).
- **Reproducible.** The 200 reference scenes of libero_spatial / object / goal / 10 ship with the hashes of their
  reference episodes, for aarch64 and for x86_64, as a reproduction and regression check.
- **Quality control.** `dataset_qc` finds defects that pass the acceptance but hurt a policy trained on the data:
  still runs, gripper artefacts, objects that move after the goal, broken images.
- **A failure feedback loop.** Failure packets, a judge prompt for a coding agent, and remedies, up to the request
  for a new skill.

Not included: a converter to a training format (LeRobot, RLDS, LIBERO HDF5). For a scene of your own you make the
initial states with a short script ([`docs/custom_tasks.md`](docs/custom_tasks.md)).

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/architecture-dark.svg">
    <img src="docs/media/architecture-light.svg" width="100%" alt="Pipeline: inputs (BDDL task, initial states, options), plan, execute through the frozen oracle, verify by open-loop replay, demonstrations, quality control; rejected attempts go through a failure packet, a judge and a remedy back into planning">
  </picture>
</p>

1. **Plan.** The goal literals of the BDDL file select the primitives; each primitive plans its motion from the
   object poses and the collision geometry with skills from a shared catalog
   ([`docs/skills.md`](docs/skills.md), [`docs/sequences.md`](docs/sequences.md)).
2. **Execute.** The actions run in the episode loop of the acceptance oracle, within a step budget (300 steps by
   default).
3. **Verify.** The actions are replayed open-loop in a fresh environment. The attempt is accepted when the goal is
   reached and no object outside the task moved more than 1 mm.
4. **Quality control.** `dataset_qc` scans the written demonstrations
   ([`src/dataset_qc/README.md`](src/dataset_qc/README.md)).

## What a demonstration holds

<p align="center">
  <img src="docs/media/demo.gif" width="100%" alt="One demonstration of the first example: front camera, wrist camera and the seven action channels over time">
</p>

One npz file per accepted demonstration: front and wrist camera images, robot state, 7-D actions at 20 Hz, object
poses, the scene the episode started from and the language instruction. The image size is set by `--camera` (256 ×
256 by default). The animations on this page are re-rendered for display.

## Requirements

- Linux on aarch64 or x86_64. The records of both ship; the action hashes differ between the two in the last
  bits, so each has its own ([`docs/troubleshooting.md`](docs/troubleshooting.md), "Platforms").
- Docker and an NVIDIA GPU with the NVIDIA container toolkit.
- Disk for the simulation image: about 19 GB on aarch64, about 34 GB on x86_64. One demonstration npz of the
  first example is about 20 MB at 256 × 256.

## Quick start

Build the simulation image once, from the root of the checkout:

```
docker build -f docker/Dockerfile -t libero-generator-sim .
```

Make the demonstrations of one example. `docker/run_sim.sh` runs a command in the image, one core and about 3 GiB of memory per container;
`/work` in the container is `workspace/` in the checkout:

```
docker/run_sim.sh python scripts/make_demos.py --example examples/microwave_mug_to_plate \
    --camera 256 --out /work/demos/microwave_mug_to_plate
```

`--camera` is the side of the stored camera images in pixels (256 by default; the LIBERO datasets use 128).

The run takes about ten minutes and ends with

```
{"accepted": 5, "attempts": 6, "end": "at_target"}
expected.json (aarch64-py3.10-mujoco3.7.0-numpy1.26.4): 6 / 6 attempts identical
```

(`x86_64-py3.10-mujoco3.7.0-numpy1.26.4` on x86_64.)

One rejected attempt is expected; it takes about five silent minutes. The demonstrations are in
`workspace/demos/microwave_mug_to_plate/npz/`. Problems: [`docs/troubleshooting.md`](docs/troubleshooting.md).

## Look at the result

```
docker/run_sim.sh python scripts/demo_video.py /work/demos/microwave_mug_to_plate
```

writes one mp4 per demonstration to `workspace/demos/microwave_mug_to_plate/video/`: the front and the wrist camera
side by side, with the instruction below. Images smaller than 256 pixels are enlarged (128 × 128 to 384 × 384;
`--scale`). `--format gif` writes GIF files.

## Scan the result

```
docker/run_sim.sh python -m dataset_qc scan /work/demos/microwave_mug_to_plate \
    /work/demos/microwave_mug_to_plate/findings.csv
```

A clean result starts with `5 demos scanned, 0 with at least one flag, 0 flags`, and `findings.csv` holds the header
only. This example gives one flag: an `ep.no_release` row with the verdict `review`, an accepted episode that ends at
the goal without the release ("The release tail" in [`docs/custom_tasks.md`](docs/custom_tasks.md)).

## Your own task

Copy an example's BDDL, change the goal, `:obj_of_interest` and the language line, and reuse its initial states and
`options.json`. A new scene needs its own initial states (an npz with the flattened simulator state and the fixture
poses): a 20-line script in the guide makes them from the BDDL's `:init` block. `scripts/sample_inits.py` draws and
screens new initial states for LIBERO tasks only, and needs the LIBERO demonstration files of the task. Full
procedure:
[`docs/custom_tasks.md`](docs/custom_tasks.md).

## With a coding agent

The generator itself calls no language model and needs no API key. Where a model helps, the repository ships
[Claude Code](https://claude.com/claude-code) skills in `.claude/skills/`; open the checkout in Claude Code and ask
in plain words:

| skill | ask for example |
|---|---|
| `new-task` | "make demonstrations for: put the cream cheese on the plate, on the microwave scene" |
| `judge-failures` | "why were the attempts in workspace/demos/my_task rejected?" |
| `develop-skill` | "the task ends with needs_skill; add the missing skill" |

## Reproducing the reference episodes

```
scripts/recipe.sh chk ops/recipe/episodes.txt 10
docker/run_sim.sh python scripts/recipe_check.py chk --require-all
```

The first command generates the 200 reference scenes, ten containers in parallel. The second compares every
action array with the shipped hashes of the platform and prints `200 of 200 present, all present ones
identical to the reference and successful without collision`. The same check is the regression test for a change to
the generator. Details: [`docs/recipe_four_suites.md`](docs/recipe_four_suites.md).

The tests run in the image: `docker/run_sim.sh python -m pytest -q`. The repository is used from its checkout
(`docker/run_sim.sh` puts `src/`, `vendor/` and `scripts/` on the Python path); it is not made to be installed with
`pip install .`, because the code reads `ops/` and `vendor/` beside it.

## Documentation

| document | content |
|---|---|
| [`docs/custom_tasks.md`](docs/custom_tasks.md) | your own BDDL: formats, flags, reject reasons |
| [`docs/configuration.md`](docs/configuration.md) | workspace, environment variables, option files |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | build, oracle check, timeouts, resuming, exit statuses |
| [`examples/README.md`](examples/README.md) | the ten example tasks and their expected results |
| [`docs/recipe_four_suites.md`](docs/recipe_four_suites.md) | reproducing the 200 reference episodes |
| [`src/dataset_qc/README.md`](src/dataset_qc/README.md) | the quality-control checks |
| [`docs/failure_feedback.md`](docs/failure_feedback.md) | failure packets, the judge and remedies |
| [`docs/developing_skills.md`](docs/developing_skills.md) | adding or changing a skill |
| [`docs/skills.md`](docs/skills.md) | the skill catalog and the optional skills |
| [`docs/sequences.md`](docs/sequences.md) | goals with several literals |
| [`ops/README.md`](ops/README.md) | the data files the generator reads |

## Licence and acknowledgements

Apache-2.0 (`LICENSE`). Files in `ops/` derived from the LIBERO datasets are CC BY 4.0 (`ops/README.md`).
Built on
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus),
[robosuite](https://github.com/ARISE-Initiative/robosuite) and [MuJoCo](https://github.com/google-deepmind/mujoco).
