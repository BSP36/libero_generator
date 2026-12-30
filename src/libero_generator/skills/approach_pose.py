"""Skill approach_pose: move the free hand along a planned approach path to a pre-contact pose (no grasp: the gripper
command comes from the task, e.g. closed fingers for a push). The path is planned by the task's planner (open_close:
motions.approach with the posed gripper). Ends at the path's end."""
from __future__ import annotations

from .base import Skill


class ApproachPose(Skill):
    name = "approach_pose"
    META = dict(
        does="free-space approach of the hand to a planned pre-contact pose (no close command)",
        starts="hand free", ends="at the pre-contact pose (path end)",
        applies="before a contact skill that does not grasp first (drawer pull / push, door push)",
        variation="speed scale (in the planned path)",
        used_by=("open_close",),
    )

    def __init__(self, ctx, path, grip=None, phase: str = "approach"):
        super().__init__(ctx)
        self.path, self.grip = path, grip                     # grip(k) -> command, or None: open
        self.phase = phase

    def start(self, k, p, R, gap):
        self.ctx.hand_ref = (self.path.p[-1], self.path.R[-1])

    def update(self, k, p, R, gap) -> bool:
        return k >= self.k0 + self.path.T

    def reference(self, k):
        P, R, T = self.path.p, self.path.R, self.path.T; j = k - self.k0
        return P[min(j, T)], P[min(j + 1, T)], R[min(j, T)], R[min(j + 1, T)]

    def gripper(self, k, p, gap) -> float:
        return self.grip(k) if self.grip is not None else -1.0
