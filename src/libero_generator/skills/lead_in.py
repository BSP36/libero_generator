"""Lead-in: a straight lift-out that a sequence's previous step asks for (open_close's slot pull: the rear finger out of
the slot over the drawer front, `retreat_after`), joined into the next step's approach instead of run as its own
rest-to-rest move by the composer (G-04: after the opening the motion flows straight into the next
action). The lift starts at once; the next step plans once the scene's joints have settled (the slot-pulled drawer
coasts ~4 steps to its stop; planned earlier, the wrist can meet the drawer's side wall), from the lift's end
(the snapshot's site moved there), and the lift is prepended and
blended (common.paths.blend): the approach starts while the lift still decelerates. Guard: the joined path follows the
lift exactly until the hand clears every other body by `lead_in_margin` (the finger above the drawer front), and from
there keeps min(lead_in_margin, the chain's own clearance) - lead_in_tol."""
from __future__ import annotations

import numpy as np

from ..common import posed
from ..common import scene as S
from ..common.paths import Path, blend
from ..common.timing import mj, mj_duration


def lift_path(p0, R0, rise, v, a, tail: Path | None = None, overlap: float = 0.0, v0: float = 0.0, p_ref=None) -> Path:
    """The composer's straight lift (min-jerk, peak speed v), as a Path. With `tail` (the rest of the previous step's move, from
    the step it finished on: G-04's pull still runs when the drawer passes its open threshold) the lift starts from the tail's
    end and is blended into it, starting `overlap` x min(tail, lift) steps before the tail ends (no stop at the release)."""
    if tail is not None:
        L = lift_path(tail.p[-1], tail.R[-1], rise, v, a)
        J, starts = blend([tail, L], [int(round(overlap * min(tail.T, L.T)))])
        return Path(J.p, J.R, dict(T=J.T, tail_T=tail.T, lift_start=starts[1]))
    if p_ref is not None:                                            # turn_rise_ref: from the previous step's reference
        p0 = p_ref
    if v0 > 5e-4:                                                    # the hand already rises at v0 (release_rise): one quintic
        from .bridge import quintic                                  # from that speed to rest at the lift's top (no dip and restart)
        T = max(4, min(int(np.ceil(2.0 * rise / v0)), mj_duration(rise, v, a)))   # as fast as the rest-to-rest lift
        P = quintic(np.asarray(p0, float), [0.0, 0.0, v0], [0.0, 0.0, 0.0], np.asarray(p0, float) + [0.0, 0.0, rise], [0.0] * 3, [0.0] * 3, T)
        return Path(P, np.repeat(np.asarray(R0, float)[None], T + 1, 0), dict(T=T, v0_mm=round(1000 * v0, 1)))
    T = max(mj_duration(rise, v, a), 2)
    u = mj(np.arange(T + 1) / T)
    return Path(np.asarray(p0, float) + np.outer(u, [0.0, 0.0, rise]), np.repeat(np.asarray(R0, float)[None], T + 1, 0), dict(T=T))


def settled(sim, eps: float) -> bool:
    """Every scene joint except the robot's and free joints (drawers, doors, knobs) moves slower than eps (m or rad / s)."""
    import mujoco
    m, d = S._raw(sim)
    for j in range(m.njnt):
        if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if name.startswith(("robot0_", "gripper0_")):
            continue
        if abs(float(d.qvel[m.jnt_dofadr[j]])) > eps:
            return False
    return True


def join(ctx, plan, L: Path, skip=(), j_min: int = 0):
    """plan (common.approach.Plan, planned from L's end) with L prepended and blended (the approach starts at lift step
    j_min at the earliest: planned then); returns (p, R, approach start step, info)."""
    c = ctx.ctrl
    hand = S.refine_fingers(S.refine_hand(ctx.scene, ctx.env.sim), ctx.env.sim)
    parts = posed.part_points(hand, closed=False)
    R0 = L.R[0]
    ob = posed.obstacles(S.tables_as_support(S.split_large(ctx.scene, max_extent=0.0)), skip=set(skip))
    A = Path(plan.p, plan.R, {})
    clr_L = [posed.path_clearance(L.p[j:j + 1], L.R[j:j + 1], R0, parts, ob)[0] for j in range(L.T + 1)]
    j_clear = next((j for j in range(L.T + 1) if all(x >= c.lead_in_margin for x in clr_L[j:])), None)
    info = dict(T_lift=L.T, j_clear=j_clear, j_plan=int(j_min), lift_clear_mm=round(1000 * min(clr_L), 1))
    if j_clear is not None:
        j_clear = max(j_clear, int(j_min))
    if j_clear is None:                                                  # the lift itself ends too close: run it as it is
        P = np.vstack([L.p, A.p[1:]]); R = np.concatenate([L.R, A.R[1:]])
        info.update(used=False); return P, R, L.T, info
    ref, _ = posed.path_clearance(np.vstack([L.p[j_clear:], A.p[1:]]), np.concatenate([L.R[j_clear:], A.R[1:]]), R0, parts, ob)
    need = min(c.lead_in_margin, ref) - c.lead_in_tol; tried = []
    room = L.T - j_clear
    for f in c.lead_in_overlaps:
        ov = int(round(f * min(room, A.T)))
        J, starts = blend([L, A], [ov])
        clr, where = posed.path_clearance(J.p[j_clear:], J.R[j_clear:], R0, parts, ob)
        tried.append(dict(overlap=ov, T=J.T, clearance_mm=round(1000 * clr, 1), binding=where))
        if clr >= need:
            info.update(ref_mm=round(1000 * ref, 1), tried=tried, used=True)
            if "lead_in" in tuple(getattr(c, "approach_bridge", ()) or ()):     # LIBERO-90: the dip at the join bridged (bridge.py)
                return _bridged(c, J, j_clear, starts[1], R0, parts, ob, need, info)
            return J.p, J.R, starts[1], info
    P = np.vstack([L.p, A.p[1:]]); R = np.concatenate([L.R, A.R[1:]])
    info.update(ref_mm=round(1000 * ref, 1), tried=tried, used=False)
    return P, R, L.T, info


def _bridged(c, J, j_clear: int, k_a: int, R0, parts, ob, need: float, info: dict):
    """The joined path with the speed dip after the hand clears (from j_clear on) replaced by a quintic (skills/bridge.py),
    the new piece keeping the join's guard (posed hand >= need from every other body); unchanged when nothing passes."""
    from .bridge import best, window
    w = window(J.p, j_clear, len(J.p) - 1)
    if w is None:
        info.update(bridge=dict(none="no dip")); return J.p, J.R, k_a, info
    q1s, q2s, m = w

    def ok(P2, R2, q1, n):
        return posed.path_clearance(P2[q1:q1 + n + 1], R2[q1:q1 + n + 1], R0, parts, ob)[0] >= need

    P2, R2, rec = best(J.p, J.R, q1s, q2s, ok, c, dict(dip=int(m)))
    info.update(bridge=rec)
    if P2 is None:
        return J.p, J.R, k_a, info
    return P2, R2, k_a, info
