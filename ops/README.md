# ops: data files the generator reads

Generation writes nothing here; everything that is written goes to the workspace.

| path | content |
|---|---|
| `scenes/` | the 200 reference scenes: initial states of LIBERO demonstrations (`scenes/README.md`) |
| `libero_tasks.csv` | the 130 LIBERO tasks: task id (`S-`, `O-`, `G-`, `L-`, `N-` + two digits), suite, task name |
| `pace_reference.json` | per-task median step count and end-effector jerk for libero_90, used with `--set pace_ref=task` |
| `strategy_pref.json` | per-task strategy preferences for libero_90 |
| `oracle/golden.json` | verdicts of seven LIBERO demonstrations replayed through the oracle (`oracle/README.md`) |
| `oracle/frozen.<platform>.json` | the oracle record of one platform: version, fingerprint, platform (`oracle/README.md`) |
| `evaluator_models.json`, `evaluator_models/` | signatures of the compiled simulator models (`docs/troubleshooting.md`) |
| `recipe/` | options, episode ids and action hashes of the 200 reference episodes (`docs/recipe_four_suites.md`) |

## LIBERO-derived files (CC BY 4.0)

`scenes/`, `libero_tasks.csv`, `pace_reference.json` and `oracle/golden.json` are derived from the
[LIBERO datasets](https://github.com/Lifelong-Robot-Learning/LIBERO) by Bo Liu, Yifeng Zhu, Chongkai Gao,
Yihao Feng, Qiang Liu, Yuke Zhu and Peter Stone, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and are provided under CC BY 4.0.
Changes: only initial simulator states and fixture poses (scenes), task names with this repository's ids (csv),
per-task medians (pace reference) and replay verdicts (golden) were kept; no images, actions or trajectories.
