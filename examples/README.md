# Examples

Ten tasks that are not LIBERO tasks. Each one is a complete input for `scripts/make_demos.py` together with the
result it must give, so the examples are both a starting point for your own tasks and a regression check.

## What a directory contains

| file | content |
|---|---|
| `<task>.bddl` | the task: scene content (fixtures, objects, regions), objects of interest, goal and instruction |
| `inits/0000.npz` ... `0004.npz` | five initial states (format in `docs/custom_tasks.md`). The objects stand at the same places in all five; the states differ in the objects' rotation about the vertical (about 20°) and in the robot's start pose |
| `options.json` | `{"set": [...], "set_task": [...]}`: the skill options the task needs in addition to the base configuration in `ops/recipe/`. The `set` block is nearly the same in all ten (it switches on the skills for enclosed places and tight scenes at once); what is specific to a task is in `set_task` |
| `expected.json`, `expected.<platform>.json` | the expected verdict, action hash and step count of every attempt: `expected.json` on aarch64, `expected.x86_64-py3.10-mujoco3.7.0-numpy1.26.4.json` on x86_64 (the actions differ in the last bits between the two) |

## The tasks

Six tasks take an object out of a place or off another object (microwave, drawer, shelf, caddy compartment, stove top,
a box):

| example | instruction | accepted / attempts | scan of the five demonstrations |
|---|---|---|---|
| `microwave_mug_to_plate` | take the yellow and white mug out of the microwave and put it on the plate | 5 / 6 | 1 `review` (`ep.no_release`, `displacement`) |
| `open_drawer_take_bowl` | open the top drawer of the cabinet, take out the black bowl and put it to the right of the cream cheese box | 5 / 5 | 5 `review` (`ep.tail_disp`, 11-14 mm) |
| `shelf_soup_to_plate` | take the alphabet soup off the cabinet shelf and put it on the plate | 5 / 5 | no flag |
| `caddy_mug_to_table` | take the red mug out of the right compartment of the caddy and put it at the front of the table | 5 / 5 | 2 `review` (`ep.no_release`, `topple_final`: the mug slips out of the grasp above the table and is still falling when the episode ends) |
| `moka_pot_between` | take the moka pot off the stove and put it between the other moka pot and the stove | 5 / 5 | 1 `review` (`ep.tail_disp`, 11 mm) |
| `pudding_to_cabinet_top` | take the chocolate pudding off the cookies box and put it on top of the cabinet | 5 / 5 | no flag |

Four tasks put an object somewhere:

| example | instruction | accepted / attempts | scan of the five demonstrations |
|---|---|---|---|
| `wine_bottle_between` | put the wine bottle between the black bowl and the cabinet | 5 / 5 | no flag |
| `bowl_to_table_back` | put the black bowl at the back of the table | 5 / 5 | no flag |
| `ramekin_to_drawer_close` | put the ramekin in the middle drawer of the cabinet and close the drawer | 5 / 5 | no flag |
| `red_mug_to_microwave_close` | put the red mug in the microwave and close the microwave | 5 / 5 | no flag |

A rejected attempt is part of the expected result (`microwave_mug_to_plate`: 5 / 6). The counts are those of
aarch64; on x86_64 they are the same except for `open_drawer_take_bowl`, which is 5 / 7 there (its first initial
state is not solved, with and without a seed). The last column is the result
of `python -m dataset_qc scan` on the accepted demonstrations (`src/dataset_qc/README.md`); the `ep.tail_disp`
`review` rows are objects that settle by more than 10 mm after the release, the `ep.no_release` rows episodes that end
at the goal without the release tail (measured on x86_64).

## Running one

```
docker/run_sim.sh python scripts/make_demos.py --example examples/microwave_mug_to_plate \
    --camera 256 --out /work/demos/microwave_mug_to_plate
```

`--example DIR` takes the BDDL, the initial states, the name, the number of demonstrations and the options from the
directory, writes the accepted demonstrations to `<out>/npz/` and ends with a line such as

```
expected.json (aarch64-py3.10-mujoco3.7.0-numpy1.26.4): 6 / 6 attempts identical
```

(on x86_64 the line names `x86_64-py3.10-mujoco3.7.0-numpy1.26.4`). An attempt is identical when its verdict and
its action hash equal the recorded ones of the platform; the exit status is 0 only when every attempt is identical.
On a platform without a record of its own the verdicts are compared with `expected.json` and the hashes are not. Use a new `--out` directory for a fresh run: an existing one is resumed
(`docs/custom_tasks.md`). An example takes two to fifteen minutes on one core; `open_drawer_take_bowl` takes about
half an hour on x86_64, where two of its attempts fail after eight to ten minutes each.

**`timeout` in an example.** The cap of one attempt is 600 s of wall time (`--attempt-timeout`). On a slower or
busier machine a long attempt, such as the first one of `open_drawer_take_bowl`, can reach it and be rejected as
`timeout`; the following attempts then differ from `expected.json` although nothing is wrong. Run again with a new
`--out` and a larger cap, for example `--attempt-timeout 1800` (the flag may be combined with `--example`).

## The init regions of the BDDL files are placeholders

LIBERO's BDDL places objects by `On` a table region or a fixture region with a site. It cannot express a mug
standing inside the microwave, a bowl in a closed drawer or a can on a shelf board. In these examples the `:init`
block therefore puts every object on a small table region (named `<object>_safe_region`) that only gives it a
collision-free place when the environment is built. The true layout is in `inits/*.npz`: the initial state is loaded
after the reset and overrides every placement the BDDL made.
