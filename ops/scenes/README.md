# Reference scenes

200 initial states, five per task of libero_spatial, libero_object, libero_goal and libero_10, named
`L-<task id>-<scene>.npz`. Each file is an initial state in the format of `docs/custom_tasks.md` (`init_state`,
`fixture_names`, `fixture_pos`, `fixture_quat`) plus `suite`, `task_name` and `demo`, which name the LIBERO
demonstration the state comes from. Used by `scripts/generate.py` and `scripts/recipe.sh`
(`docs/recipe_four_suites.md`).

Derived from the LIBERO datasets, CC BY 4.0: see `../README.md`.
