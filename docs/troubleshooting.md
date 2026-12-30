# Troubleshooting

Problems with the build, the oracle check, long attempts and interrupted runs, and what the exit statuses mean.
What to do when a task itself fails is in docs/custom_tasks.md ("When a task fails").

## The build

- The build downloads the base image, the Python packages (including PyTorch) and the asset archive. It needs
  network access to Docker Hub, GitHub, PyPI and Hugging Face, and about 19 GB (aarch64) or 34 GB (x86_64) of disk
  for the result.
- While it runs, the build needs about 15 GB more than the result: the asset archive (6.4 GB) and its unpacked
  copy lie beside the image's layers until the step ends.
- The build context is the root of the checkout (the last argument of `docker build` is `.`).
- The build takes no arguments: `docker build -f docker/Dockerfile -t libero-generator-sim .`
- The image is for local use; do not publish it.

## No GPU, or software rendering

`docker/run_sim.sh` passes `--gpus all`; without the NVIDIA container toolkit docker does not start the container.
The image is built on CUDA 13: with a host driver older than the 580 series docker stops with
`unsatisfied condition: cuda>=13.0`; update the driver.
`SIM_GPUS=` runs without a GPU: the physics is the same, rendering is done in software and is much slower, and
rendered pixels may differ. With a GPU, rendering can still fall back to software without an error when the EGL
driver is not picked up; a sign of this is run times many times longer than those quoted below.

## The oracle check fails

Every tool that builds an environment compares a fingerprint of the oracle's code, the benchmark and the simulator
with `ops/oracle/frozen.<platform>.json` and stops with `the acceptance oracle changed (its code, the benchmark or
the simulator) since it was frozen` when they differ. `scripts/make_demos.py` prints the message as
`refused: the acceptance oracle check failed: ...` before any attempt. The message shows the frozen and the live
version and fingerprint. Causes:

- the image was built from an edited Dockerfile, or from other revisions of LIBERO-plus, robosuite or mujoco than
  the Dockerfile names: rebuild it from the unchanged Dockerfile;
- one of the three files of `vendor/libero_cleaner/oracle/` or a file of the benchmark was edited (a comment
  counts): restore it.

## Platforms

The same BDDL and MuJoCo version compile to arrays that differ in the last bits on different CPU architectures, and
so do the planned actions. The records that depend on it are therefore kept per platform, named by the platform key
(`<machine>-py<version>-mujoco<version>-numpy<version>`), and ship for two:

| platform | key |
|---|---|
| aarch64 | `aarch64-py3.10-mujoco3.7.0-numpy1.26.4` |
| x86_64 | `x86_64-py3.10-mujoco3.7.0-numpy1.26.4` |

| record | file |
|---|---|
| the oracle record | `ops/oracle/frozen.<key>.json` |
| model signatures of the LIBERO tasks | `ops/evaluator_models/<key>.json` (aarch64: `ops/evaluator_models.json`) |
| model signatures of the examples | `ops/evaluator_models/<key>.derived.json` |
| expected result of an example | `examples/<task>/expected.<key>.json` (aarch64: `expected.json`) |
| action hashes of the 200 reference episodes | `ops/recipe/actions_sha256.<machine>.txt` (aarch64: `actions_sha256.txt`) |

Should another x86_64 CPU give other last bits, an example ends with `actions differ` although its verdicts are
the expected ones; the demonstrations are valid all the same.

### Another platform

On a platform without `ops/oracle/frozen.<key>.json` (another architecture, or an image with another Python, mujoco
or numpy version) the tools stop with `no frozen oracle record at ...`. To make the records there:

1. Get the four LIBERO demonstration files the self-test replays (about 2.5 GB), from the LIBERO datasets on the
   Hugging Face Hub, into `<workspace>/datasets/libero/<suite>/<task>_demo.hdf5`:

   ```
   docker/run_sim.sh python -c "
   from huggingface_hub import hf_hub_download
   for f in ('libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate',
             'libero_goal/put_the_bowl_on_the_stove',
             'libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate',
             'libero_90/KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet'):
       hf_hub_download('yifengzhu-hf/LIBERO-datasets', f + '_demo.hdf5', repo_type='dataset', local_dir='/work/datasets/libero')
   "
   ```

2. Run the self-test with `--freeze`. It replays seven demonstrations and writes the oracle record of the platform
   when they reproduce `ops/oracle/golden.json` (under a minute):

   ```
   docker/run_sim.sh python scripts/oracle_selftest.py --libero /work/datasets/libero --freeze
   ```

3. Write the model signatures of the LIBERO tasks, one call per suite (a few minutes together):

   ```
   for s in libero_spatial libero_object libero_goal libero_10 libero_90; do
     docker/run_sim.sh python scripts/freeze_models.py --suite $s
   done
   ```

After that everything runs. The model signature of an example or of your own BDDL is made at its first use. With no
`expected.<key>.json` an example compares the verdicts of its attempts with `expected.json` and not the action
hashes, and `recipe_check.py` reports the reference episodes as different from the aarch64 hashes: both are
expected on a platform without records of its own.

## Long attempts and `timeout`

`make_demos.py` prints one line per finished attempt and nothing in between. Attempts of three examples took
between 17 s and 122 s each; an attempt that fails is generated again with up to three other seeds, which took 413 s
for the first attempt of `open_drawer_take_bowl`. The cap of one attempt is `--attempt-timeout` (600 s). On a slower
or busier machine a long attempt can reach it and end as `timeout`; the attempts that follow then differ from
`expected.json`. Run again with a new `--out` and a larger cap (for example `--attempt-timeout 1800`; the flag may be
given together with `--example`).

What happened is in `<out>/records/<name>.jsonl` and in the run directories under `<out>/runs/`.

## Stopping and resuming

Press Ctrl-C, or stop the container from another terminal with `docker stop <id>`. The attempt that was running is
not recorded; finished attempts keep their records and their npz files, and `<out>/npz/` never holds a partial file.

Calling `make_demos.py` again with the same `--out` continues the task:

- recorded attempts are not repeated; the interrupted attempt and attempts that ended with an exception are made
  again;
- a task that reached its target prints `nothing left to do`;
- a call whose BDDL, initial states, `LG_MAX_STEPS`, camera size, environment seed or control rate differ from the
  recorded ones stops with a message. Options that differ are not refused: the call prints a note.

Use a new `--out` for a fresh run. `scripts/recipe.sh` skips an episode whose log already holds a result; use a new
tag for a fresh run.

## Exit statuses

`scripts/make_demos.py` (also in `--help`):

| status | meaning |
|---|---|
| 0 | at least one demonstration is accepted and, with `--example`, every attempt is identical to the expected result of the platform |
| 1 | nothing was accepted, the model signature could not be made, the same exception ended two consecutive attempts, or the comparison with `expected.json` found a difference |
| 2 | the call was stopped before any attempt (a line starting with `refused:`, or an argument error), for example an `--out` that would not be kept (below) |
| 3 | the call stopped at `--wall-cap` with fewer than `--n` accepted; call again with the same `--out` |
| 130, 143 | interrupted by Ctrl-C or `docker stop`; call again with the same `--out` |

## `--out` is refused

Inside `docker/run_sim.sh` only the mounted directories are on the host: the workspace at `/work`, and the checkout.
`make_demos.py` and `demo_video.py` stop with `refused: --out ...: inside docker/run_sim.sh this path is on a
temporary filesystem` (or `the container's own filesystem`) for any other absolute path, such as `/tmp/demos` or a
path in your home directory, because the files would be gone when the container ends. Give `/work/<x>`, which is
`<workspace>/<x>` on the host, or a relative path, which is taken under `/work`. A host path that lies in the
workspace is accepted and mapped to its place under `/work`.

## Model signatures

On first use of a new BDDL, the model compiled for it is summarised (masses, counts and a hash) in
`$LG_WORKSPACE/evaluator_models/<platform>.derived.json` under the BDDL's file name, and every later call compares
the compiled model with that entry. A call whose model differs (the BDDL's objects or fixtures were edited, or
another BDDL has the same file name) stops with a message: rename the BDDL file. A BDDL with the file name of a
LIBERO task or of an example and another scene is refused in the same way. `no_model_signature` means the entry
could not be made; the cause is printed. The usual one is `body masses not seen for their class in any frozen
record`: the BDDL uses an object class that none of the 130 LIBERO tasks and ten examples contains, or one whose
mass was changed. A new class is recorded on purpose with
`docker/run_sim.sh python scripts/freeze_models.py --suite /work/tasks --tasks <file name without .bddl>` (the
absolute directory of the BDDL), which writes the workspace record without that comparison; do this only for an
object you added yourself, never to pass over a mass that differs from a known one.

## Parallelism

One container uses one core and 2 to 3 GiB of memory (measured at camera size 256; plan 3.5 GiB each), so memory, not the number
of cores, usually limits how many run at once. Run several containers for several tasks, each with its own `--out`;
`scripts/recipe.sh` does this for the reference episodes. Two processes writing into the same `--out` at the same
time are not supported. To split one task over several containers, give each call its own part of the initial states,
its own `--out` and its own `--name` (for example `RU-T-0001`, `RU-T-0002`): the episode id is the name plus the
position of the state in `--inits`, so two calls with the same name write npz files with the same names.
