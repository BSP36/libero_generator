"""Connector skill grip_settle: between a grasp and the next motion. Holds the hand at the grasp pose until the grip is
established, then hands over. Mode "touch" (followed by a carry): both pads have touched the object for more than
`grip_hold` steps. Mode "settle" (nothing follows but a check): the pad gap has stopped changing and the pads touch."""
from __future__ import annotations

from dataclasses import dataclass

from .base import Skill


@dataclass
class GripSettleParams:
    grip_hold: int = 1            # touch: the carry starts this many steps after both pads first touch the object
    settle_tol: float = 0.0003    # settle: pad gap change per step below which the grip has settled (m)


class GripSettle(Skill):
    name = "grip_settle"
    META = dict(
        does="connector: hold still at the grasp pose until the grip holds, then hand over to the next skill",
        starts="close command given (approach skill finished)",
        ends="touch: both pads on the object for > grip_hold steps | settle: gap steady and pads touching",
        applies="after any closing grasp, before a carry (touch) or a verification (settle)",
        variation="none",
        used_by=("pick_and_drop", "pick_and_place", "turn_on_off", "insert"),
    )

    def __init__(self, ctx, mode: str = "touch", min_gaps: bool = True, deadline=None):
        super().__init__(ctx)
        self.mode, self.min_gaps = mode, min_gaps              # min_gaps: at least 3 logged gaps (pick_and_drop's check)
        self.deadline = deadline                               # () -> step from which it hands over anyway (never wait forever)
        self.phase = "hold"

    def start(self, k, p, R, gap):
        self.hold = self.ctx.hand_ref                            # captured: later skills move hand_ref on

    def update(self, k, p, R, gap) -> bool:
        ctx = self.ctx; c = ctx.ctrl
        ctx.track_touch(k)
        if ctx.closed_at is None or (self.min_gaps and len(ctx.gaps) < 3):
            return False
        g = ctx.gaps
        if self.mode == "touch":
            hold = c.flow_grip_hold if getattr(c, "flow", False) else c.grip_hold
            ready = ctx.touch_run > hold or (self.deadline is not None and k >= self.deadline())
            from .approach_pick import rim_gated
            if (getattr(c, "flow", False) and getattr(ctx, "touch_pred", None) is not None and c.flow_lift_lead > 0
                    and not rim_gated(ctx, "lead") and not getattr(ctx, "low_box", False)
                    and not str(getattr(ctx, "grasp_kind", "") or "").endswith("_side")):   # shelf side grasps: no early lift
                ready = ready or k >= ctx.touch_pred - c.flow_lift_lead   # flow: the lift's slow first steps overlap the pads' last travel
            ml = int(getattr(c, "mw_take_lift_lead", 0) or 0)             # microwave take-out: a handle side grasp (microwave_take.py)
            if (ml > 0 and getattr(c, "mw_take_handle", False) and getattr(ctx, "touch_pred", None) is not None
                    and (getattr(getattr(getattr(ctx, "plan", None), "grasp", None), "bounds", None) or {}).get("handle")):
                ready = ready or k >= ctx.touch_pred - ml                # the slide-out's slow first steps overlap the pads' last travel
            ll = int(getattr(c, "tilt_lift_lead", 0) or 0)
            if ll > 0 and getattr(ctx, "tilted", False) and getattr(ctx, "touch_pred", None) is not None:
                ready = ready or k >= ctx.touch_pred - ll                # insert, tilted handle: the carry starts before contact
            tl = int(getattr(c, "turn_start_lead", 0) or 0)
            if tl > 0 and getattr(ctx, "seq_next", False) and getattr(ctx, "touch_pred", None) is not None:
                ready = ready or k >= ctx.touch_pred - tl                # turn_on_off in a sequence: the knob turn's slow first
                                                                         # steps overlap the pads' last travel
            from .lift_off import active as _lift_off_active
            if _lift_off_active(ctx):                                    # off a movable support: no early lift (skills/lift_off.py)
                ready = ctx.touch_run > max(hold, int(c.lift_off_hold)) or (self.deadline is not None and k >= self.deadline())
        else:
            settled = abs(g[-1] - g[-2]) < c.settle_tol and abs(g[-2] - g[-3]) < c.settle_tol
            ready = settled and ctx.touch_run >= 1 and k > ctx.closed_at + 2
        if ready:
            ctx.grasped_at = k
        return ready

    def reference(self, k):
        p, R = self.hold
        return p, p, R, R
