# Configuration: workspace, environment variables and options

## Workspace and paths

Everything that needs the simulator runs through `docker/run_sim.sh <command>`. It mounts

- the workspace at `/work`. The workspace is `$LG_WORKSPACE`; the default is `workspace/` in the checkout, which git
  ignores;
- the checkout at `/work/libero_generator`, which is the working directory.

So inside the container `/work/<x>` is `<workspace>/<x>` on the host and `/work/libero_generator/<x>` is
`<checkout>/<x>`. Paths stored in output files are container paths. Generation writes to the workspace only.

## Environment variables

Set on the host. `docker/run_sim.sh` reads them and passes the `LG_` ones into the container.

| variable | default | meaning |
|---|---|---|
| `LG_WORKSPACE` | `<checkout>/workspace` | the workspace on the host |
| `SIM_IMAGE` | `libero-generator-sim` | the image tag |
| `SIM_GPUS` | `all` | value of docker's `--gpus`; empty (`SIM_GPUS=`) runs without a GPU |
| `SIM_DOCKER_ARGS` | none | extra `docker run` arguments, split on spaces |
| `LG_MAX_STEPS` | `300` | the step budget: an episode whose goal is not reached ends after this many steps. An integer from 1 to 990; set it to the budget of the evaluation you make data for |
| `LG_CAMERA` | `256` | the side of the square camera images in pixels, from 16 to 2048 (`--camera` of `make_demos.py`). It does not change the motion or the action hashes |
| `LG_ENV_SEED` | `42` | the seed of the environment (`--env-seed` of `make_demos.py`) |
| `LG_CONTROL_FREQ` | `20` | control steps per second (`--control-freq` of `make_demos.py`). The planner, the step budget and the metrics are written for 20 Hz: another value runs with a warning and is untested, and an example is then not compared with its expected result |
| `LG_VERBOSE` | unset | `1` sends the warnings of robosuite and Gym to the terminal instead of `<workspace>/logs/third_party.log` |
| `LG_RELEASE_TAIL` | `on` in `make_demos.py`, else `off` | the release tail after the goal (docs/custom_tasks.md) |
| `LG_UPRIGHT_GATE` | `on` in `make_demos.py`, else `off` | reject a run whose target toppled |
| `LG_LIBERO_HDF5` | `<workspace>/datasets/libero` | LIBERO demonstration files (`<suite>/<task>_demo.hdf5`, from the [LIBERO datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)), read by `scripts/sample_inits.py` |
| `LG_INITS` | `<workspace>/inits` | sampled initial states, written by `scripts/sample_inits.py` |

Rarely needed, and passed through as well: `LG_POSED_PRUNE` (`on` in `make_demos.py`, else `off`: a faster clearance
query in the grasp planner), `LG_CAND_EARLY` (`off`: the attempt budget of the candidate loop in `generate.py`) and
`LG_COMMIT` (the commit id written into the records when git cannot tell it). `LG_REFERENCE_DATASET`,
`LG_REFERENCE_ACTIONS` and `LG_EXPORTED_ACTIONS` name a dataset of reference demonstrations to compare a run with;
none ships, and nothing in these documents needs one.

The last two of the table are host paths that must exist: a path inside the workspace or the checkout is mapped to its place
under `/work`, any other path is mounted (`LG_LIBERO_HDF5` read-only). The flags of `make_demos.py` override the
variables; the values are written into the records and the npz files.

## Options

The generator's behaviour is set by `key=value` options. They are applied in this order, a later one overriding an
earlier one:

1. The defaults in the code.
2. The base configuration `ops/recipe/options.txt` and `ops/recipe/task_options.txt` (per-task items for LIBERO
   tasks): the options the 200 reference episodes were made with. `scripts/recipe.sh` applies them, and
   `scripts/make_demos.py` applies them by default (`--config`).
3. `--options FILE.json` of `make_demos.py` (`{"set": [...], "set_task": [...]}`). Each example has such a file,
   `examples/<task>/options.json`, with the skill options its scene needs.
4. `--set key=value` and `--set-task key=value` on the command line.

Most skills for enclosed places (drawer interiors, caddy compartments, shelves, the microwave) are options that are
off in the code, so start a new task from the `options.json` of the example on whose scene it runs.

Every option is a field of a parameter dataclass, with a comment at the field that says what it does and what its
default means: `common/params.py` (`PlanParams`), `primitives/*/params.py` (`CtrlParams`), `skills/*.py`
(`<Name>Params`) and `sequences/composer.py` (`SequenceParams`), all under `src/libero_generator/`. `make_demos.py`
stops before the first attempt on a key that no parameter class has.

## Tools that run on the host

Three scripts read finished runs and need no simulator. They run in the image like every other tool, or on the host
with the packages named:

| script | does | needs on the host |
|---|---|---|
| `scripts/summarize.py <tag>` | one line per run set of `<workspace>/runs/`: successes, collisions, mean length, medians of the trajectory metrics | Python only |
| `scripts/recipe_metrics.py <tag>` | the trajectory metrics of a recipe run set and its action lengths against the reference | numpy |
| `scripts/viz.py <run directory>` | an analysis video and plan figures of one run | matplotlib, imageio, imageio-ffmpeg |
