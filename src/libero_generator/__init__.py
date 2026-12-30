"""libero_generator: LIBERO demonstrations synthesised from privileged world state.

A task (BDDL) is resolved to a primitive (tasks/), whose policy (primitives/<name>/) plans from the
simulator's ground truth and is executed closed-loop in the oracle's episode loop (runtime/);
the recorded actions are the demonstration.

    skills/      primitive skills (docs/skills.md); a task is a chain of skills
    common/      shared helpers, models and planners
    primitives/  one sub-package per primitive task
    sequences/   multi-literal goals as an ordered list of primitive steps
    tasks/       BDDL goal -> primitive resolution
    metrics/     evaluation metrics
    runtime/     scene sources, episode generation, metric records
    replay/      open-loop replay of stored action sequences
    export/      demonstration writer (npz)
    viz/         episode visualisation
"""
