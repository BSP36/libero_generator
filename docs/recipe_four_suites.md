# Recipe: the 200 reference scenes of the four suites

How to reproduce the reference demonstrations of the four suites (libero_spatial / object / goal / 10: 40 tasks, five
scenes each) on your machine. The 200 scenes ship with the repository, so no dataset is needed. The recipe is also
the regression test of the generator: a change that is meant to leave the four suites alone must reproduce the same
actions.

## What ships

| file | content |
|---|---|
| `ops/scenes/<episode>.npz` | the 200 scenes: `init_state`, fixture poses, suite, task name |
| `ops/recipe/episodes.txt` | the 200 episode ids, one per line (`L-G-01-0000`, ...) |
| `ops/recipe/options.txt` | the options for every task, as `key=value` tokens |
| `ops/recipe/task_options.txt` | per-task options on top, as `--set-task TASK:key=value` items |
| `ops/recipe/actions_sha256.txt`, `actions_sha256.x86_64.txt` | per episode: the number of actions and the sha256 of the float32 action array, on aarch64 and on x86_64 |
| `ops/libero_tasks.csv` | task id -> suite and task name |

The two option files switch options on that are off in the code and change tuned values, so the code without them
generates different actions (docs/configuration.md).

## Run and check

Needed: the simulation image (README.md), and `LG_MAX_STEPS`, `LG_ENV_SEED` and `LG_CONTROL_FREQ` unset. The check
needs numpy: run it through `docker/run_sim.sh`, or with a host Python that has numpy (`python3
scripts/recipe_check.py ...`).

```
scripts/recipe.sh chk ops/recipe/episodes.txt 10
docker/run_sim.sh python scripts/recipe_check.py chk --require-all
```

`scripts/recipe.sh TAG EPFILE [PAR]` runs `scripts/generate.py` with the two option files over a list of episode
ids, one container per episode, `PAR` in parallel (default 8), and writes to `<workspace>/runs/<TAG>/` and
`<workspace>/logs/`. `PAR` may be left out, also when arguments for `generate.py` follow. `recipe_check.py`
compares every episode's action array (length and sha256) with the reference file of the machine's architecture
(`ops/recipe/actions_sha256.<machine>.txt` when there is one, else `ops/recipe/actions_sha256.txt`) and requires
every run to be successful and without a collision. Expected:
`200 of 200 present, all present ones identical to the reference and successful without collision`, after about 40
minutes at 10 parallel containers. A mismatch means that the code or the options are not the reference's.

Without `--require-all` only the episodes present under the tag are checked; `--episodes FILE` checks exactly the
ids of FILE. A smoke test with three episodes:

```
mkdir -p workspace
printf 'L-O-01-0000\nL-S-01-0000\nL-G-01-0000\n' > workspace/three_ids.txt
scripts/recipe.sh smoke workspace/three_ids.txt 3
docker/run_sim.sh python scripts/recipe_check.py smoke --episodes /work/three_ids.txt
```

## More scenes of the same tasks

`docker/run_sim.sh python scripts/sample_inits.py --set <s> --task-ids <t> --n <N> --seed0 <seed>` draws new initial
states of LIBERO tasks with the environment's own reset and writes them to `<workspace>/inits/<s>/<task id>/`. It reads the
LIBERO demonstration files, which are not shipped (`LG_LIBERO_HDF5`, docs/configuration.md). Generate them with
episode ids `R<set>-<task>-<draw seed>` from the `index.csv` of each task directory:
`scripts/recipe.sh <tag> <idfile> <PAR> --fail-retries 5`.

For libero_90 (task ids `N-01` to `N-90`) the options ship (in `src/libero_generator/runtime/suite_options.py`, not
in `ops/recipe/`), but no scenes and no reference hashes.
