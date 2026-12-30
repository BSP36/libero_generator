"""Skills for the microwave (default off; flags in primitives/open_close/params.py mw_*).

    grasp_open_door   open a hinged door by pinching its handle bar and swinging it along the arc, then release and back out
"""
from __future__ import annotations

from .articulate import BY_MODE, Articulate


class GraspOpenDoor(Articulate):
    name = "grasp_open_door"
    META = dict(
        does="open a hinged door by its handle bar: the horizontal hand straddles the vertical bar (finger axis along the door), "
             "closes on it, follows the door rigidly along the opening arc past the open threshold, opens the fingers and "
             "backs out along the door's normal",
        starts="hand at the pre-contact pose in front of the bar", ends="backed out of the bar, then release_wait steps",
        applies="Open(hinged door) with a vertical bar handle standing off its outer face, e.g. the microwave (KITCHEN_SCENE6)",
        variation="speed scale", used_by=("open_close",),
    )

    def update(self, k, p, R, gap) -> bool:
        k_rel = self.k_move + self.ctx.mw_k_rel
        if self.phase == "contact" and k >= self.k_move:
            self.phase = "move"
        if self.phase == "move" and k >= k_rel:
            self.phase = "release"
        if self.phase == "release" and k >= self.path.T:
            self.phase = "wait"; self.done_wait = k
        return self.phase == "wait" and k >= self.done_wait + self.ctx.ctrl.release_wait


BY_MODE.setdefault("open_door_grasp", GraspOpenDoor)
