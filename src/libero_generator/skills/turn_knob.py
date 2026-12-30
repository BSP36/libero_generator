"""Skill turn_knob: with the knob's ridge held, rotate the grip site and the hand together about the knob's hinge by
turn_scale x (the remaining angle to the Turnon / Turnoff threshold + turn_margin), S-curve (ramp to w_turn, cruise);
the goal normally ends the episode while the turn is still running. If the threshold is not reached the turn is
extended once by turn_extra; then it waits release_wait steps."""
from __future__ import annotations

import numpy as np

from ..common.rotation import rodrigues
from ..common.timing import Law
from ..common.variation import scaled
from .base import Skill


class TurnKnob(Skill):
    name = "turn_knob"
    META = dict(
        does="turn a held knob about its hinge until the on / off threshold (one extension if short), then wait",
        starts="knob ridge held (grip established)", ends="threshold passed or extension done, then release_wait steps",
        applies="Turnon / Turnoff of a stove knob (hinge joint with on / off thresholds)",
        variation="speed scale",
        used_by=("turn_on_off",),
    )

    def __init__(self, ctx, on: bool):
        super().__init__(ctx)
        self.knob, self.on = None, on
        self.turn = None; self.extended = False; self.turn_end = None; self.wait_from = None
        self.phase = "turn"
        self.rise_from = None                                            # turn_rise: step the rise starts (None: off)

    def start(self, k, p, R, gap):
        self.knob = self.ctx.knob                                        # found by the grasp target (KnobGrasp)
        self._plan_turn(k)
        c = self.ctx.ctrl
        if float(getattr(c, "turn_rise_v", 0.0) or 0.0) > 0 and getattr(self.ctx, "seq_next", False):
            self.rise_from = self.turn_end - int(c.turn_rise_lead)      # rise into the next step's lift-out (turn_rise_v)

    def rise(self, k) -> float:
        """Height (m) of the turn_rise at step k (0 when off or before it starts)."""
        if self.rise_from is None:
            return 0.0
        from ..common.timing import release_rise
        c = self.ctx.ctrl
        return release_rise(k - self.rise_from, c.turn_rise_max, c.turn_rise_v, c.turn_rise_ramp)

    def _plan_turn(self, k, extra: float | None = None):
        """Rotation of the site and hand about the hinge by the remaining angle (or `extra`), min-jerk."""
        ctx = self.ctx; c = ctx.ctrl; q = ctx._q()
        if extra is None:
            dq = c.turn_scale * ((self.knob.on_min - q + c.turn_margin) if self.on else (self.knob.off_max - q - c.turn_margin))
        else:
            dq = extra if self.on else -extra
        prm = scaled(ctx.prm, ctx.var["speed"]); k_v = prm.v_max / ctx.prm.v_max
        a_turn = c.a_turn if self.on or getattr(c, "a_turn_off", None) is None else c.a_turn_off
        law = Law(abs(dq), c.w_turn * k_v, a_turn * k_v, "scurve"); T = max(law.T, 2)
        p0 = self.turn["p"][-1] if self.turn is not None else ctx.hand_ref[0]
        R0 = self.turn["R"][-1] if self.turn is not None else ctx.hand_ref[1]
        ax, a = self.knob.axis, self.knob.anchor
        u = law(np.arange(T + 1))
        Rs = np.stack([rodrigues(ax * dq * x) for x in u])
        P = np.stack([a + Rk @ (p0 - a) for Rk in Rs]); P[:, 2] = p0[2]
        self.turn = dict(p=P, R=np.stack([Rk @ R0 for Rk in Rs]), T=T, dq=float(dq), q0=q, from_=k)
        self.turn_from = k; self.turn_end = k + T; self.phase = "turn"

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx; c = ctx.ctrl
        fq = float(getattr(c, "turn_rise_q", 0.0) or 0.0)
        if self.rise_from is not None and fq > 0 and k < self.rise_from and self.turn is not None:   # the rise starts once the
            q0, q = self.turn["q0"], ctx._q()                                # knob has covered turn_rise_q of the way to its threshold
            thr = self.knob.on_min if self.on else self.knob.off_max
            if abs(thr - q0) > 1e-6 and (q - q0) / (thr - q0) >= fq:
                self.rise_from = k
        if self.phase == "turn" and k >= self.turn_end:
            q = ctx._q(); ok = (q >= self.knob.on_min) if self.on else (q < self.knob.off_max)
            if not ok and not self.extended:
                self.extended = True; self._plan_turn(k, extra=c.turn_extra)
            else:
                self.phase = "wait"; self.wait_from = k
        return self.phase == "wait" and k >= self.wait_from + c.release_wait

    def reference(self, k):
        if k < self.turn_from:
            # only after an extension (turn_from moved on): steps before the current turn's start are answered
            # with the approach plan, so the tracker's previous-step rotation at the extension step is the grasp pose's
            # (not the previous turn's rotation).
            return self.ctx.skills[0].reference(k)
        Q, QR = self.turn["p"], self.turn["R"]; j = min(k - self.turn_from, len(Q) - 1); j1 = min(j + 1, len(Q) - 1)
        if self.rise_from is not None:                                   # turn_rise: the hand rises while turning / waiting
            z0, z1 = self.rise(k), self.rise(k + 1); self.ctx._rise_v = z1 - z0; self.ctx._rise_z = z1
            self.ctx._rise_p = Q[j1] + np.array([0.0, 0.0, z1])
            return Q[j] + np.array([0.0, 0.0, z0]), Q[j1] + np.array([0.0, 0.0, z1]), QR[j], QR[j1]
        return Q[j], Q[j1], QR[j], QR[j1]
