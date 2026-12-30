---
name: new-task
description: Make demonstrations for a task the user describes in words or gives as a BDDL file. Use when asked to generate demos for a new or custom task, to write a BDDL for this generator, or to check whether the existing skills solve a task.
---

# New task: from a description to accepted demonstrations

Read `docs/custom_tasks.md` first; it is the reference for everything below.

1. **Pick the scene.** A new goal can re-use the scene of one of `examples/` (same fixtures, objects and regions)
   with that example's `inits/*.npz` and `options.json`. Read `examples/README.md` and the example BDDLs and choose
   the scene that holds the objects the user names. If no shipped scene fits, the initial states of a new scene
   are made with the script in `docs/custom_tasks.md` ("Initial states for a new scene"); say that this is a new
   scene before you start.
2. **Write the BDDL** under `workspace/tasks/<name>.bddl` (`$LG_WORKSPACE/tasks/` when that variable is set), as a copy of the example's BDDL with three blocks
   changed: `:language`, `:obj_of_interest`, `:goal`. The goal is a conjunction of `On`, `In`, `Open`, `Close`,
   `Turnon`, `Turnoff` literals ("Goals and primitives"). List in `:obj_of_interest` every object the motion moves.
   Do not add or remove objects or fixtures; a table region may be added.
3. **Run** through the image, never on the host:

   ```
   docker/run_sim.sh python scripts/make_demos.py --bddl /work/tasks/<name>.bddl \
       --inits examples/<scene>/inits/0000.npz ... --options examples/<scene>/options.json \
       --camera 256 --out /work/demos/<name> --n 5
   ```

   Use a new `--out` for a fresh run. One attempt can be silent for minutes.
4. **Check the result.** Report the final line (`accepted`, `attempts`, `end`). Scan the accepted demonstrations
   and make the videos; give the user the paths under `<out>/video/`:

   ```
   docker/run_sim.sh python -m dataset_qc scan /work/demos/<name> /work/demos/<name>/findings.csv
   docker/run_sim.sh python scripts/demo_video.py /work/demos/<name>
   ```

   A `fail` row means the demonstration should not be used; show `review` rows to the user.
5. **When it does not work**, read the attempt lines of `<out>/records/*.jsonl`. `end: "needs_skill"` or
   `NotImplementedError` means the skills do not cover the task: use the `develop-skill` skill. Other failures:
   use the `judge-failures` skill.

Do not edit `src/` to make a single task pass, and do not change `examples/` or `ops/`.
