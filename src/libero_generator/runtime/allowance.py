"""Per-episode contact allowance: a scene whose goal itself requires contact with a specific object may move / touch
exactly that object.

The policy decides the allowance at planning time and records it in result.json as `contact_allowance`:

    bodies          oracle object names
    sim_bodies      the simulator body names
    reason          "fixture_sweep" (the fixture's own motion overlaps the object) or "push_blocked"
    robot_contact   whether the robot itself may touch the object (False for fixture_sweep)
    evidence        the numbers behind the decision
    measured        filled after the run: touched_by, min_clearance_other_mm, min_clearance_allowed_mm, ...

The oracle's verdict is never changed; scripts/generate.py uses `verdict(r)` when the record is present.
"""
from __future__ import annotations

RULES_VERSION = 1
ROBOT_PREFIXES = ("robot0_", "gripper0_")
ALLOWED_DZ_MM = 15.0            # the allowed body stays on its support: height change (any step) at most this
ALLOWED_TILT_DEG = 30.0         # ... and upright: its z axis turns at most this far (a pinched mug can be thrown off the table)


def oracle_name(sim_body: str, names) -> str | None:
    """Oracle object name of a simulator body (the body itself or its `<name>_main` / `<name>_<part>` children)."""
    best = None
    for k in names:
        if sim_body == k or sim_body.startswith(k + "_"):
            if best is None or len(k) > len(best):
                best = k
    return best


def verdict(r: dict) -> dict | None:
    """Validity of a run under its contact_allowance (None when the run has none). See the module docstring for the rule."""
    from .suite_options import STRICT_CLEARANCE_MM, STRICT_DISP_MM
    ca = r.get("contact_allowance")
    if not ca:
        return None
    allowed = set(ca.get("bodies") or [])
    meas = ca.get("measured") or {}
    disp = r.get("object_max_disp_mm") or {}
    other = {k: v for k, v in disp.items() if k not in allowed}
    other_disp = max(other.values()) if other else 0.0
    coll = r.get("collision") or {}
    offenders = sorted((coll.get("objects") or {}).keys())
    oracle_ok = (not r.get("oracle_collided")) or (bool(offenders) and set(offenders) <= allowed)
    clr = meas.get("min_clearance_other_mm")
    clr_ok = clr is None or clr >= STRICT_CLEARANCE_MM
    touch = meas.get("touched_by") or {}
    robot_touch = sorted(b for b in touch if b.startswith(ROBOT_PREFIXES))
    for k in allowed:                                       # the replay's own contact log     (runtime/collision.py, robot touchers)
        robot_touch += sorted(b for b in ((coll.get("objects") or {}).get(k, {}).get("touched_by") or {}) if b.startswith(ROBOT_PREFIXES))
    ca_mm = meas.get("min_clearance_allowed_mm")
    if ca_mm is not None and ca_mm <= 0.0:                  # contacts are sampled once per control step: the gripper's distance to the
        robot_touch.append("gripper (clearance %.2f mm)" % ca_mm)   # allowed body (every step, geometric) catches a touch in between
    robot_touch = sorted(set(robot_touch))
    touch_ok = bool(ca.get("robot_contact")) or not robot_touch
    moved = {k: disp.get(k) for k in sorted(allowed)}
    dz = meas.get("max_abs_dz_mm") or {}; tl = meas.get("max_tilt_deg") or {}
    upright = all(dz.get(k, 0.0) <= ALLOWED_DZ_MM and tl.get(k, 0.0) <= ALLOWED_TILT_DEG for k in allowed)
    done = bool(r.get("done"))
    reasons = [x for x, bad in (("goal", not done), ("oracle collision outside the allowance", not oracle_ok),
                                ("other object moved", other_disp > STRICT_DISP_MM), ("clearance to another body", not clr_ok),
                                ("robot touched the allowed body", not touch_ok),
                                ("allowed body lifted / knocked over", not upright)) if bad]
    return dict(rules=RULES_VERSION, valid=not reasons, failed=reasons, allowed_moved_mm=moved, other_max_disp_mm=round(other_disp, 3),
                other_min_clearance_mm=clr, oracle_offenders=offenders, robot_touch=robot_touch)
