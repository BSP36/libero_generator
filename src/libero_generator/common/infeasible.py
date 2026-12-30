"""A planning rejection proven from the scene's geometry before any search.

`PlanningInfeasible` is a NotImplementedError (the kind every primitive raises for a configuration it cannot plan) that
carries the numbers of the proof in `info`. It is deterministic: it depends only on the initial state and the execution
parameters named in `info["depends_on"]`, never on the variation seed, so generate.py records the attempt as failed
(result.json `infeasible`) and does not re-run it for other candidate modes or fail-retry seeds that leave those
parameters unchanged (`skipped_candidates`, `skipped_retries`)."""
from __future__ import annotations


class PlanningInfeasible(NotImplementedError):
    def __init__(self, reason: str, info: dict | None = None):
        super().__init__(reason)
        self.info = dict(info or {}, reason=reason)
