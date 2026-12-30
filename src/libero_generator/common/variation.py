"""Bounded per-episode variation (diversity) of a plan; every varied plan passes the same checks
as the nominal one."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import PlanParams

@dataclass
class Variation:
    """Ranges of the per-episode diversity; seed None = nominal plan (no variation)."""
    seed: int | None = None
    speed: tuple = (0.85, 1.0)    # scale on v_max, a_max and v_app (v_max already sits at the actuator cap)
    bulge: float = 0.025          # max sideways bow of a horizontal move (m), 4u(1-u) shape
    delay: float = 0.25           # extra descent delay, up to this fraction of T_h
    lift_extra: float = 0.03      # extra transport clearance (m)
    yaw_jitter: float = 5.0       # preferred yaw offset (deg), admissible yaws only

    def draw(self) -> dict:
        if self.seed is None:
            return dict(speed=1.0, bulge_a=0.0, bulge_t=0.0, delay=0.0, lift_extra=0.0, yaw=0.0, seed=None)
        r = np.random.default_rng(self.seed)
        return dict(speed=float(r.uniform(*self.speed)), bulge_a=float(r.uniform(-1, 1) * self.bulge), bulge_t=float(r.uniform(-1, 1) * self.bulge),
                    delay=float(r.uniform(0, self.delay)), lift_extra=float(r.uniform(0, self.lift_extra)),
                    yaw=float(r.uniform(-1, 1) * self.yaw_jitter), seed=int(self.seed))


def scaled(prm: PlanParams, k: float) -> PlanParams:
    from dataclasses import replace
    return replace(prm, v_max=min(prm.v_max * k, prm.v_cap), a_max=prm.a_max * k, v_app=prm.v_app * k)
