---
name: develop-skill
description: Add a new motion skill or goal rule when the existing skills cannot solve a task. Use when make_demos.py ends with needs_skill, a goal raises NotImplementedError, a row appears in needs_skill.csv or skill_requests.jsonl, or the user asks for a new skill.
---

# Develop a skill

Read `docs/developing_skills.md` completely before changing code; it defines where a skill lives, the contract it
must satisfy and the acceptance criteria. `docs/skills.md` is the catalog of what exists.

1. **Collect the evidence**: the command that fails, the BDDL, the initial states, the options, the attempt lines
   of `<out>/records/*.jsonl` and the line of `<out>/skill_requests.jsonl`. Run the command yourself if you have
   not seen it fail; when no attempt is rejected, stop and report that nothing is missing. A goal no rule maps is
   refused before the first attempt: the `refused:` line is the evidence.
2. **Rule out the cheaper explanations** listed under "How the need shows up": an existing option that is off, a
   timeout, an infeasible scene or a margin rejection (the `judge-failures` skill). Measure whether the motion is
   possible at all before writing a skill for it.
3. **Implement behind an option that is off by default.** A new field with a default that keeps the existing
   behaviour, a path gated by the geometry it was written for, a new skill instead of a branch inside an existing
   one. A new goal rule in `tasks/resolve.py` needs no option: it only matches goals that were refused before. Do
   not reduce planning margins to make a plan fit and do not raise speed or jerk limits.
4. **Never edit** `vendor/libero_cleaner/`, `ops/oracle/`, `ops/evaluator_models*`,
   `src/libero_generator/metrics/trajectory.py`, `src/libero_generator/runtime/fidelity.py` or the guard calls in
   `src/libero_generator/runtime/episode.py`. Never weaken a test or an `expected.json` to make a change pass.
5. **Run the acceptance criteria** of the document, all of them: tests, the 200 reference episodes bit-identical,
   every example identical, the scan of the new demonstrations, and the robustness sweep when a grasp changed.
   This takes one to several hours; tell the user before starting. Do not edit `src/` while a batch of runs is in progress.
6. **Report** the option name, the results of each criterion with the output lines, and the path of a video of an
   accepted episode (`scripts/demo_video.py`) for the user to look at. The criteria show that nothing else
   changed, not that the new motion is a good demonstration; that judgement is the user's.
