"""Articulation skills (open_close): from the pre-contact pose, move into contact with the moving part and drive it along
its joint past the predicate's threshold + over_travel. The moves are planned by open_close's planner at the start of the
task; these skills run them.

    pull_drawer   open a drawer by its handle bar ('hook', 'press', 'slot' or 'pinch')
    push_drawer   close a drawer: closed fingertips on the bar's front face
    push_door     close a hinged door: push its outer face along the closing arc
    open_door     open a hinged door: press its handle toward the hinge and follow the door along the opening arc
"""
from __future__ import annotations

import numpy as np

from .base import Skill


class Articulate(Skill):
    """Shared execution: phases contact -> move -> wait over the task's precomputed path (global step index)."""

    def __init__(self, ctx, path, k_contact: int, k_move: int, grip, mode: str):
        super().__init__(ctx)
        self.path, self.k_contact, self.k_move, self.grip, self.mode = path, k_contact, k_move, grip, mode
        self.done_wait = None
        self.phase = "contact"

    def update(self, k, p, R, gap) -> bool:
        if getattr(self.ctx, "crossing", None) is not None:
            return self._update_warp(k)
        if self.phase == "contact" and k >= self.k_move:
            self.phase = "move"
        if self.phase == "move" and k >= self.path.T:
            self.phase = "wait"; self.done_wait = k
        if self._rc_stalled(k, p):                                         # stalled cabinet turn (CtrlParams.rc_stall_n)
            self.ctx.info["rc_stall_k"] = int(k)
            return True
        return self.phase == "wait" and k >= self.done_wait + self.ctx.ctrl.release_wait

    def _rc_stalled(self, k, p) -> bool:
        """A push on a turned cabinet's drawer (open_close rc_rot) whose drawer and hand have both stopped over rc_stall_n steps."""
        n = int(getattr(self.ctx.ctrl, "rc_stall_n", 0) or 0)
        if n <= 0 or self.mode != "push_drawer" or not getattr(self.ctx, "rc_rot", False) or self.phase not in ("move", "wait"):
            return False
        from ..primitives.open_close.articulation import joint_q
        h = self.__dict__.setdefault("_rc_hist", [])
        h.append((float(joint_q(self.ctx.env, self.ctx.joint.name)), np.asarray(p, float).copy()))
        if len(h) <= n:
            return False
        q0, p0 = h[-1 - n]; q1, p1 = h[-1]
        return abs(q1 - q0) < 0.0005 * n and float(np.linalg.norm(p1 - p0)) < 0.001 * n

    def reference(self, k):
        if getattr(self, "_s", None):
            return self._reference_warp(k)
        P, R = self.path.p, self.path.R; T = self.path.T
        return P[min(k, T)], P[min(k + 1, T)], R[min(k, T)], R[min(k + 1, T)]

    # ---- crossing the threshold slowly (open_close crossing: LIBERO-90, something stands in the drawer's way) ----------------
    def _update_warp(self, k) -> bool:
        """The move runs the planned path at a rate (path steps per control step) set closed-loop from the joint: the drawer brakes
        at a_pull toward ctx.crossing['v'] as it nears the open threshold, and the path stops ('wait') once the joint is
        crossing['past'] beyond it. Path positions in between are interpolated (self._s: step -> path parameter)."""
        from ..primitives.open_close.articulation import joint_q
        cr = self.ctx.crossing; T = self.path.T
        if not hasattr(self, "_s") or self._s is None:
            self._s = {}; self._rate = {}
        if self.phase == "contact" and k >= self.k_move:
            self.phase = "move"
        s_prev = self._s.get(k - 1, float(k - 1)); r_prev = self._rate.get(k - 1, 1.0)
        if self.phase == "contact":
            self._s[k] = float(k); self._rate[k] = 1.0
        elif self.phase == "move":
            J = self.ctx.joint
            q = joint_q(self.ctx.env, J.name)
            rem = cr.get("sign", J.open_sign) * (cr.get("goal", J.open_target) - q)   # joint distance still to the threshold
            dq = abs(q - self._q_prev) if getattr(self, "_q_prev", None) is not None else 0.0
            self._q_prev = q
            rem_next = rem - cr.get("pred", 0.0) * dq                        # ... after this step at the last step's joint speed
            if rem <= -cr["past"]:
                rate = 0.0
            else:
                j = min(int(s_prev), T - 1); v_path = float(np.linalg.norm(self.path.p[j + 1] - self.path.p[j]))
                sc = cr.get("scale", 1.0)                                    # joint units -> m at the driven point (hinge: its radius)
                v_des = max(cr["v"], float(np.sqrt(2.0 * cr["a"] * max(sc * rem_next, 0.0))))
                if "contact" in cr:                                          # contact allowance (open_close._allow_crossing): also brake
                    v_des = min(v_des, max(cr["v_contact"], float(np.sqrt(2.0 * cr["a"] * max(sc * (rem_next - cr["contact"]), 0.0)))))
                tgt = min(1.0, v_des / v_path) if v_path > 1e-6 else 1.0
                rate = float(np.clip(tgt, r_prev - cr["dr"], r_prev + cr["dr"]))
            self._rate[k] = rate; self._s[k] = min(s_prev + rate, float(T))
            if rate == 0.0 or self._s[k] >= T:
                self.phase = "wait"; self.done_wait = k
        else:
            self._s[k] = s_prev; self._rate[k] = 0.0
        return self.phase == "wait" and k >= self.done_wait + self.ctx.ctrl.release_wait

    def _at(self, s):
        from ..common.rotation import log_rot, rodrigues
        P, R = self.path.p, self.path.R; T = self.path.T
        s = min(max(s, 0.0), float(T)); j = min(int(s), T - 1) if T > 0 else 0; f = s - j
        if T == 0 or f <= 0.0:
            return P[min(j, T)], R[min(j, T)]
        return P[j] + f * (P[j + 1] - P[j]), R[j] @ rodrigues(f * log_rot(R[j].T @ R[j + 1]))

    def _reference_warp(self, k):
        if k not in self._s:                                               # steps before the skill (the chain asks for k - 1)
            s0 = float(k); s1 = float(k + 1)
        else:
            s0 = self._s[k]; s1 = s0 + self._rate[k]
        p0, R0 = self._at(s0); p1, R1 = self._at(s1)
        return p0, p1, R0, R1

    def gripper(self, k, p, gap) -> float:
        return self.grip(k)


class PullDrawer(Articulate):
    name = "pull_drawer"
    META = dict(
        does="open a drawer by its handle bar (hook: closed fingertips behind the bar's back edge, hand pitched; or slot: "
             "one open finger behind the bar, hand unturned), pulling along the slide past the open threshold + over_travel",
        starts="hand at the pre-contact pose in front of the bar", ends="past the threshold, then release_wait steps",
        applies="Open(drawer) (slide joint with a handle bar)",
        variation="speed scale", used_by=("open_close",),
    )


class PushDrawer(Articulate):
    name = "push_drawer"
    META = dict(
        does="close a drawer: closed fingertips on the bar's front face at mid height, hand pitched so the tips lead, push in",
        starts="hand at the pre-contact pose in front of the bar", ends="past the close threshold, then release_wait steps",
        applies="Close(drawer)", variation="speed scale", used_by=("open_close",),
    )


class PushDoor(Articulate):
    name = "push_door"
    META = dict(
        does="close a hinged door: push its outer face at door_frac of its width along the closing arc",
        starts="hand at the pre-contact pose beside the door", ends="past the close threshold, then release_wait steps",
        applies="Close(hinged door), e.g. the microwave", variation="speed scale", used_by=("open_close",),
    )


class OpenDoor(Articulate):
    name = "open_door"
    META = dict(
        does="open a hinged door: closed fingers on the handle's face toward the free edge (the hand box just over the door's top) "
             "press it toward the hinge and follow the door along the opening arc, the hand's yaw turning by half the door's angle and "
             "tilting at the end (reach)",
        starts="hand at the pre-contact pose beyond the handle (radially)", ends="past the open threshold + door_open_over, then release_wait steps",
        applies="Open(hinged door) with a handle on its outer face, e.g. the microwave (LIBERO-90 KITCHEN_SCENE7)",
        variation="speed scale", used_by=("open_close",),
    )


BY_MODE = {"pull_hook": PullDrawer, "pull_press": PullDrawer, "pull_slot": PullDrawer, "pull_pinch": PullDrawer,
           "push_drawer": PushDrawer, "push_door": PushDoor, "open_door": OpenDoor}
