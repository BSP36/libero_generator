# dataset_qc: quality control of generated demonstrations

`dataset_qc` checks the demonstrations that `scripts/make_demos.py` writes (`<demos dir>/npz/*.npz`). The generator already
rejects an attempt that misses the goal, collides or topples the target. The checks here look for defects that pass that
acceptance but hurt a policy trained on the data: pauses, gripper artefacts, objects that move after the goal, broken
images, and demonstrations whose outcome depends on the last bits of floating-point arithmetic.

There are two layers:

| layer | what | needs | cost |
|---|---|---|---|
| L1 filter | pure functions on the arrays of one episode (`episode.py`), run by `scan` | numpy, pandas | well under a second per episode |
| L2 verify | perturbed replay of an episode in the simulator (`replay/stability.py`) | the simulation image | a few seconds per replay |

The package is importable as `dataset_qc` when `src/` is on the `PYTHONPATH` (`docker/run_sim.sh` sets this up inside the
image; on the host use `PYTHONPATH=src` from the checkout, with numpy and pandas installed).

## The checks

`python -m dataset_qc catalog [L1|L2]` prints the registry (`dataset_qc.REGISTRY`); any other layer name is refused (exit status 2).

| check | what it flags | threshold | why it matters for imitation learning |
|---|---|---|---|
| `ep.nonfinite` | values no rule can judge | a NaN or inf in `state`, `eef_quat`, `action`, `object_pos` or `object_quat`, or a quaternion whose norm differs from 1 by more than 1e-3 (an all-zero quaternion), fails; no other check is run on the episode | every other rule compares with `<` / `>`, which is false for NaN, so such an episode would pass everything; a training run that reads it ends in NaN losses |
| `ep.still_v2` | a run of still steps before done | a step is still when the grip site moves < 1 mm and the end effector turns < 0.5 deg; >= 10 observed still steps in a row before done fail, also when the run goes on after done | a policy that predicts chunks of 10 actions sees a whole chunk of "do nothing" and can learn to stall |
| `ep.still_tail` | a run of still steps that crosses done or lies after it, or that ends an episode | the same still step; a run of >= 10 steps with fewer than 10 observed steps before done, where a run that reaches the last frame counts one step more; verdict `review` | see below |
| `ep.lead_wait` | leading steps whose arm command is zero | >= 2 steps fail | the first observation is paired with "do not move"; the policy may never start |
| `ep.gripper_stick` | an object rises with the opening fingers | after an open command (the first command < 0 after a close, with or without a hold in between) the object and the hand both rise > 8 mm within 30 steps while the fingers are open (a finger joint > 0.03, i.e. that finger more than 30 mm from the centre); fails | the release did not release; the frames show an outcome the actions do not explain |
| `ep.air_close` | a close and reopen that grasps nothing | a close of <= 8 steps that moves no object >= 5 mm and is followed by an open; verdict `review` | gripper commands without an effect are noise in the action labels |
| `ep.fall` | a target falls after done | a drop > 20 mm in the frames after done fails; verdict `review` when the last primitive of the episode is `pick_and_drop` (`meta["primitives"]`) | done fired while the object was still held above its place; the episode teaches a drop. `pick_and_drop` does this by design (`In` a basket, tray or caddy holds while the object is still in the hand above it), so there it is only a look |
| `ep.no_release` | the episode has no release tail | `meta["release"]["extended"]` is false; verdict `review` | the episode ends at the step the goal is reached, without the letting go and the retreat; the detail gives the reason (`docs/custom_tasks.md`, "The release tail"). `goal_lost` and `topple_final` mean that the end state does not last |
| `ep.tail_disp` | the steps after done move an object the task names | > 10 mm, L1 distance from the frame at done; verdict `review` | the released object settles and its support can give way; a large move deserves a look |
| `ep.tail_disp_other` | the steps after done move any other object | > 1 mm, L1 distance from the frame at done, fails | the release must not disturb the scene it has just completed |
| `ep.prefix_disp` | an object the task does not name moves before done | > 1 mm L1 distance from frame 0 fails | the oracle counts such a displacement as a collision |
| `ep.front_blank` | the front camera sees only the wall | wall-coloured fraction of the upper three quarters of the rows of the first frame > 0.95 fails | the images carry no information about the scene |
| `ep.sky` | a broken front view (sky or floor only) | blue fraction of the stored top half of the first frame > 0.3; verdict `review` | a broken render; the check is cheap and misses flipped images |
| `replay.stability` | a demonstration that breaks under numeric differences | replays from the initial state + N(0, 1e-9) must reach the goal at the same step, keep it and not collide | such an episode does not reproduce on another CPU, so it cannot be re-rendered or verified elsewhere, and it usually passes an obstacle or a grasp with no margin |

A still run of >= 10 steps before done is a `fail` (`ep.still_v2`); one that crosses done, lies in the release tail
or ends the episode is a `review` (`ep.still_tail`), because the wait for the fingers to open is part of the release.
`ep.air_close` has one exception: when the instruction puts a book into a caddy the verdict is `keep`, since the brief
close before the compartment narrows the fingers on purpose.

## Scan a demos directory

```
PYTHONPATH=src python -m dataset_qc scan <demos dir> findings.csv [--workers N] [--strict]
```

`<demos dir>` is the `--out` directory of `scripts/make_demos.py`; a directory that holds the npz files directly also
works. No simulator is needed. In the image the same command runs with container paths
(`docker/run_sim.sh python -m dataset_qc scan /work/demos/<name> /work/demos/<name>/findings.csv`). Every `ep.*` check
runs on each episode; the command writes the findings table and prints a summary:

```
5 demos scanned, 3 with at least one flag, 4 flags
  ep.nonfinite           0
  ep.still_v2            1  (fail: 1)
  ep.still_tail          0
  ep.lead_wait           1  (fail: 1)
  ep.gripper_stick       0
  ep.air_close           0
  ep.fall                1  (fail: 1)
  ep.no_release          0
  ep.tail_disp           1  (review: 1)
  ep.tail_disp_other     0
  ep.prefix_disp         0
  ep.front_blank         0  [not run on 1: input missing or malformed]
  ep.sky                 0  [not run on 1: input missing or malformed]
```

Exit status: 0 scanned, 1 an npz could not be checked, 2 nothing scanned, 3 (`--strict`) a `fail`.

The scan needs `state`, `eef_quat`, `action`, `object_pos`, `object_names` and `meta` in each npz; without `front` the
two image checks are not run. The checks on the frames after done (`ep.fall`, `ep.tail_disp`, `ep.tail_disp_other`)
apply only to an episode stored with its release tail. An npz that cannot be read or is inconsistent gets one
`scan.error` row with the verdict `review` and a detail that says what is wrong.

## Stability probe

```
docker/run_sim.sh python -m dataset_qc.replay.stability /work/demos/<name>/npz/<episode>.npz
docker/run_sim.sh python -m dataset_qc.replay.stability /work/demos/<name> --log /work/logs/stability.jsonl
```

Arguments: one or more npz files or demos directories; `--sigmas 1e-9,1e-6` and `--reps 2` (defaults) set the
perturbation levels and the replays per level; `--bddl TASK.bddl` replaces the BDDL path stored in the npz meta;
`--log` appends one JSON line per episode and skips an episode whose verdict is already in it.

The probe replays the stored actions open-loop from the stored initial state, once exactly and then with Gaussian
noise of the given sigma added to the simulator state. A replay passes when the goal is first reached at the same
step, still holds after the last step and no non-target object moved > 1 mm.

```
<episode> stable  reference ok  sigma 1e-09: 2/2 sigma 1e-06: 2/2
1 episodes: 1 stable, 0 fragile, 0 with an error
```

- `reference FAIL`: the exact replay does not reproduce the stored outcome on this machine. Look at this first.
- `FRAGILE`: the reference or a replay at the smallest level (1e-9) failed, so the episode succeeds by numeric
  coincidence; exclude it or generate it again. Use `--sigmas 1e-9 --reps 4` for a decision.
- The level 1e-6 is reported for information only: it also breaks about 10 % of sound demonstrations.
- `error ...`: the episode could not be replayed; it is never counted as stable.

The exit status is 0 only when every episode is stable, 1 when one is fragile or has an error, 2 for bad arguments.

## Reading findings

`findings.csv` has one row per (demo, check) flag; a demo without a row passed every check that ran.

| column | meaning |
|---|---|
| `demo_id` | the npz file name without `.npz` |
| `check` | the id of the check (`catalog`); `scan.error` when an npz could not be read |
| `layer` | `L1 filter` for the scan |
| `value`, `limit` | the measured value and the threshold it crossed (mm, steps, a fraction or a count) |
| `detail` | where it happened, e.g. `name+12mm@85` (object, rise, step) for a stick, `[[5, 9]]` (step ranges) for air closes, the objects over the limit for `ep.tail_disp`, the problem for `scan.error` |
| `verdict` | `fail` = the rule rejects the episode; `review` = look at it; `keep` = flagged but allowed by a rule |
| `decided_by` | `rule` for automatic rows |

The filters favour recall, so expect false positives and look at a flagged episode before dropping it. To record what was
decided, keep a decision table (`demo_id, check, verdict, note, decided_by`) and apply it:

```python
import pandas as pd
from dataset_qc.findings import apply_decisions, excluded
F = apply_decisions(pd.read_csv("findings.csv"), pd.read_csv("decisions.csv"))
drop = excluded(F)          # demo ids whose verdict is fail or exclude
```

A decision changes the row with its own `(demo_id, check)` and no other row: the row takes the decision's verdict
and note. A `fail` or `exclude` decision without a matching finding is added as a row, so an exclusion decided by eye
counts too; any other decision without a matching finding raises `ValueError`.
