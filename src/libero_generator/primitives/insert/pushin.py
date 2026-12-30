"""Push-in of insert: after the release the object's handle still sticks out
of the opening (the vertical hand cannot hold it deeper under the enclosure's ceiling), so the door would
hit it. The hand rises off the handle, closes its fingers, moves behind the handle pitched about the finger
axis (fingertips leading into the opening, the hand trailing outward, as open_close pushes a drawer) and
pushes the handle until it is `door_margin` inside the opening plane, then backs out of the opening and
turns the hand back to vertical (the planning models of the next step, common.scene.refine_hand and
common.posed.part_points, assume a vertical hand at their snapshot). The open fingers straddle the handle loop at the release, so the hand goes straight back
from there (no lift); the fingers close once they clear the object.
The reference L-10 demonstrations also release and then push the mug further in."""
from __future__ import annotations

import numpy as np

from ...common import posed
from ...common import scene as S
from ...common.paths import concat, linear
from ...common.rotation import rodrigues


def plan_push_in(hand: S.Scene, E, hg, p0, R0, Rsnap, obs_, obs_all, prm, c):
    """(path or None, info). hand: refined gripper scene (part frame at orientation Rsnap); E: Enclosure;
    hg: handle_geometry of the released object; p0, R0: current site pose; obs_: posed obstacles without
    the object (contact and push), obs_all: with it (the moves behind the handle)."""
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    ax = E.axis
    out = E.out
    handle_outer = np.r_[centre + r_out * u + t_mid * np.array([-u[1], u[0]]), 0.0]
    inside = float(E.sign * ((E.hi[ax] if E.sign > 0 else E.lo[ax]) - E.to_local(np.r_[handle_outer[:2], E.pos[2]])[ax]))   # > 0: inside
    need = c.door_margin - inside
    info = dict(handle_inside_mm=1000 * inside)
    if need <= 0.0:
        return None, info
    push_dir = -out
    t = np.array([-u[1], u[0], 0.0])                                   # tangential = the finger axis at the grasp
    fingers = [(n, q) for n, q in posed.part_points(hand, closed=True, spacing=0.002) if "finger" in n or "pad" in n]
    parts = posed.part_points(hand, closed=True, spacing=0.006)
    z_c = h_top - c.push_below_top                                      # contact height on the handle's outer bar
    open_parts = posed.part_points(hand, closed=False, spacing=0.006)
    closed_fingers = [(n, q) for n, q in posed.part_points(hand, closed=True, spacing=0.004) if "finger" in n or "pad" in n]
    tried = []
    for pitch in c.push_pitches:
        Rh = rodrigues(t * np.radians(pitch)) @ R0
        if Rh[:, 2] @ push_dir < 0:
            Rh = rodrigues(t * -np.radians(pitch)) @ R0
        pts = np.vstack([q for _, q in fingers]) @ (Rh @ Rsnap.T).T
        band = pts[pts[:, 2] < pts[:, 2].min() + 0.006]
        lead = band[int(np.argmax(band @ push_dir))].copy()
        lead -= t * float((lead - band.mean(0)) @ t)                      # centred across the fingers: the hand centred on the handle
        contact = handle_outer + np.r_[0.0, 0.0, z_c]
        w2 = contact - push_dir * 0.001 - lead
        w1 = contact - push_dir * c.front_clear - lead
        w3 = w2 + push_dir * (need + c.push_over)
        w4 = w3 - push_dir * (need + c.push_over + c.front_clear + max(0.0, inside) + c.back_out)     # out of the opening, pitched
        # the open fingers pass on both sides of the handle loop: straight from the release pose to behind the handle
        move = linear(p0, R0, w1, Rh, prm.v_max, prm.a_max, w=c.move_w)
        if c.merge_touch:                                              # touch and push as one S-curve (no stop at the handle)
            touch = linear(w1, Rh, w1, Rh, c.v_contact, prm.a_max); touch.p = touch.p[:1]; touch.R = touch.R[:1]
            push = linear(w1, Rh, w3, Rh, c.v_push, c.a_push)
        else:
            touch = linear(w1, Rh, w2, Rh, c.v_contact, prm.a_max)
            push = linear(w2, Rh, w3, Rh, c.v_push, c.a_push)
        w5 = w4 - push_dir * c.back_level + np.r_[0.0, 0.0, c.back_rise]   # out of the opening, hand vertical again, risen
        back = linear(w3, Rh, w5, R0, prm.v_max, prm.a_max)            # one move when its clearance allows, else out first
        if posed.path_clearance(back.p, back.R, Rsnap, parts, obs_, every=1)[0] < c.push_margin:
            back = concat(linear(w3, Rh, w4, Rh, prm.v_max, prm.a_max), linear(w4, Rh, w5, R0, prm.v_max, prm.a_max))
        # close command: from the first step after which the closed fingers clear the object by close_clear
        k_close = move.T
        for kk in range(move.T, -1, -1):
            W = move.p[kk] + np.vstack([q for _, q in closed_fingers]) @ (move.R[kk] @ Rsnap.T).T
            if posed.clearance(W, obs_all)[0] < c.close_clear:
                break
            k_close = kk
        # the move: the hand against everything; the open fingers (modelled as one block spanning the gap, which holds
        # the handle) against everything but the object until the close command, the closed fingers against everything after
        hand_parts = [(n, q) for n, q in open_parts if not ("finger" in n or "pad" in n)]
        open_f = [(n, q) for n, q in open_parts if "finger" in n or "pad" in n]
        cm = [posed.path_clearance(move.p, move.R, Rsnap, hand_parts, obs_all, every=1),
              posed.path_clearance(move.p[:k_close + 1], move.R[:k_close + 1], Rsnap, open_f, obs_, every=1),
              posed.path_clearance(move.p[k_close:], move.R[k_close:], Rsnap, closed_fingers, obs_all, every=1)]
        c_move, w_move = min(cm, key=lambda x: x[0])
        P = np.vstack([touch.p, push.p, back.p]); Rs = np.concatenate([touch.R, push.R, back.R])
        clr, where = posed.path_clearance(P, Rs, Rsnap, parts, obs_, every=1)
        tried.append(dict(pitch=pitch, clearance_mm=round(1000 * clr, 1), binding=where, move_clear_mm=round(1000 * c_move, 1), move_binding=w_move,
                          k_close=k_close))
        if clr >= c.push_margin and c_move >= c.move_margin:
            info.update(pitch=pitch, need_mm=1000 * need, tried=tried, T_move=move.T, T_touch=touch.T, T_push=push.T, T_back=back.T)
            path = concat(move, touch, push, back)
            path.info = dict(k_close=k_close, k_push=move.T + touch.T, k_back=move.T + touch.T + push.T)
            return path, info
    info.update(tried=tried, failed=True)
    return None, info
