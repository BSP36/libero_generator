"""Insert skills (insert, L-10): put an object held by its handle into an enclosure with a ceiling through the side
opening, the hand staying outside.

    insert_carry   from a fresh snapshot: turn the object so its handle points out of the opening, lift it into the
                   opening's height window and move it in on a straight line (the lift overlapped with the move as far as
                   the posed clearances allow), lower it to floor_gap above the floor, open, wait release_wait
    push_in        then push the object deeper with the closed fingers above the handle (pushin.plan_push_in), or, when no
                   push is planned, retreat straight up
"""
from __future__ import annotations

import numpy as np

from ..common.paths import linear
from .base import Skill


class InsertCarry(Skill):
    name = "insert_carry"
    META = dict(
        does="carry a handle-held object into an enclosure through its side opening (turned handle-out, lifted into the "
             "height window, straight in), lower it, release, wait",
        starts="object held by its handle", ends="released inside, release_wait steps later",
        applies="In(obj, enclosure with a ceiling and a side opening), e.g. a mug into the microwave",
        variation="speed scale", used_by=("insert",),
    )

    def __init__(self, ctx):
        super().__init__(ctx)
        self.phase = "carry"

    def start(self, k, p, R, gap):
        self.ctx._plan_carry(k, p, R)
        self.ctx.hand_ref = (self.ctx.carry.p[-1], self.ctx.carry.R[-1])

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx
        if self.phase == "carry" and k >= ctx.k_lowered:
            self.phase = "release"; ctx.released_at = k
        return self.phase == "release" and k >= ctx.released_at + ctx.ctrl.release_wait

    def reference(self, k):
        Q = self.ctx.carry; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]


class PushIn(Skill):
    name = "push_in"
    META = dict(
        does="after the release: push the object deeper with the closed fingers above its handle, or retreat straight up",
        starts="object released inside the enclosure", ends="push / retreat path done",
        applies="after insert_carry", variation="speed scale", used_by=("insert",),
    )

    def __init__(self, ctx):
        super().__init__(ctx)
        self.path = None
        self.phase = "retreat"

    def start(self, k, p, R, gap):
        ctx = self.ctx; c = ctx.ctrl
        q = ctx.carry.p[-1]; Rq = ctx.carry.R[-1]
        path = ctx._plan_push(q, Rq)
        if path is None:
            path = linear(q, Rq, q + np.array([0.0, 0.0, c.retreat]), Rq, ctx.prm.v_max, ctx.prm.a_max)
        self.path = path; ctx.retreat_path = path; ctx.retreat_from = k
        self.phase = "retreat" if ctx.push_info.get("pitch") is None else "push"

    def update(self, k, p, R, gap) -> bool:
        return k >= self.k0 + self.path.T

    def reference(self, k):
        Q = self.path; j = min(k - self.k0, Q.T); j1 = min(j + 1, Q.T)
        return Q.p[j], Q.p[j1], Q.R[j], Q.R[j1]

    def gripper(self, k, p, gap) -> float:
        if self.phase == "push" and not self.ctx.finished and k >= self.k0 + self.path.info.get("k_close", 0):
            return 1.0                                                  # fingers closed for the push (above the handle by then)
        return super().gripper(k, p, gap)
