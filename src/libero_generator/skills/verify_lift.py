"""Skill verify_lift: lift the held object straight up by `lift` and hold it `lift_hold` steps (a grasp check when no
destination is given)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common.timing import mj, mj_duration
from .base import Skill


@dataclass
class VerifyLiftParams:
    lift: float = 0.10            # grasp-only mode: verification lift height (m; 0 = none)
    lift_hold: int = 10           # steps to hold at the top


class VerifyLift(Skill):
    name = "verify_lift"
    META = dict(
        does="lift the held object straight up and hold it (grasp verification)",
        starts="grip established", ends="held at the top for lift_hold steps",
        applies="grasp-only runs (no destination)", variation="none",
        used_by=("pick_and_drop (no destination)",),
    )

    def __init__(self, ctx):
        super().__init__(ctx)
        self.phase = "lift"; self.ref = None

    def start(self, k, p, R, gap):
        ctx = self.ctx; c = ctx.ctrl
        Tl = mj_duration(c.lift, ctx.prm.v_max, ctx.prm.a_max)
        u = mj(np.arange(Tl + 1) / Tl)
        base = ctx.hand_ref[0]; self.R = ctx.hand_ref[1]
        self.ref = np.vstack([base + np.outer(u, [0, 0, c.lift]), np.repeat((base + [0, 0, c.lift])[None], c.lift_hold, 0)])

    def update(self, k, p, R, gap) -> bool:
        return k >= self.k0 + len(self.ref) - 1

    def reference(self, k):
        j = min(k - self.k0, len(self.ref) - 1); R = self.R
        return self.ref[j], self.ref[min(j + 1, len(self.ref) - 1)], R, R
