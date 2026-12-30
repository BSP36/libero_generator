"""Microwave take-out: take a handled object (mug) out of an enclosure with a ceiling by its handle (flag
`mw_take_handle`, default off).

Adds candidates to shelf.prepare's side-grasp search (kind 'rim_side'), so the rest of the side-grasp chain is reused.
Each candidate pinches the handle's outer segment across its thickness, the pads `mw_take_insets` inside its outer edge
at the fractions `mw_take_zfracs` of its height, the approach axis rolled from the vertical toward the object's centre by
`mw_take_rolls`.
"""
from __future__ import annotations

import numpy as np

from ...common.rotation import rodrigues


def handle_candidates(B, c, W_, V_) -> list:
    """Side-grasp candidates (shelf.prepare's tuple format) on the handle of body B (local frame of prepare); [] without one."""
    from ..insert.handle import _handle_geometry, rim_top
    top = float(B.hi[2])
    hg = _handle_geometry(B, top)
    if hg is None:
        rt = rim_top(B)
        hg = _handle_geometry(B, rt) if rt is not None else None
    if hg is None:
        return []
    centre, u, idx, r_out, h_top, thick, r_wall, t_mid = hg
    H = np.vstack([B.corners[8 * i: 8 * i + 8] for i in idx])
    z_lo, z_hi = float(H[:, 2].min()), float(H[:, 2].max())
    u3 = np.r_[u, 0.0]; t3 = np.array([-u[1], u[0], 0.0])
    out = []
    for inset in c.mw_take_insets:
        for fr in c.mw_take_zfracs:
            pad = np.r_[centre + (r_out - inset) * u + t_mid * t3[:2], z_lo + fr * (z_hi - z_lo)]
            for rho in c.mw_take_rolls:
                a = np.cos(np.radians(rho)) * np.array([0.0, 0.0, -1.0]) - np.sin(np.radians(rho)) * u3   # down, toward the centre
                for phi in c.mw_take_skews:                              # finger axis turned about the approach axis: the 20 cm
                    f = rodrigues(a * np.radians(phi)) @ t3              # hand's width then fits an opening narrower than it
                    cost = (c.mw_take_w_roll * abs(rho - c.mw_take_roll_pref) + 100.0 * abs(fr - 0.5) * c.mw_take_w_frac
                            + c.mw_take_w_skew * abs(phi))
                    out.append((cost, "rim_side", W_(pad), V_(f), V_(a),
                                dict(handle=True, roll=float(rho), skew=float(phi), inset_mm=round(1000 * inset, 1), zfrac=fr,
                                     thick_mm=round(1000 * thick, 1))))
    return out


def level_exit(c, Bh, qg, a, M, H_c, obs, sup, clr):
    """([waypoints], record) or None: shelf._exit_path for a handle grasp whose entry came down at an angle (roll < 90 deg): going back
    along that entry lifts the object into the enclosure's ceiling (the mug's top 0 mm from the microwave's
    ceiling). Instead: straight up by the first of mw_take_exit_lifts, then level out along the entry's horizontal direction by
    the first of shelf_exit_outs (hand and held object, rigid with the hand, keep shelf_exit_margin from every other body and the
    support), and from there the object can rise shelf_exit_rise."""
    held = np.vstack([Bh.corners, 0.5 * (Bh.corners[:-1] + Bh.corners[1:])]) - qg
    out = np.r_[-np.asarray(a, float)[:2], 0.0]
    if float(np.linalg.norm(out)) < 1e-6:
        return None
    out /= float(np.linalg.norm(out))

    def ok(q, held_too=True):
        Hp = q + H_c @ M.T
        if clr(Hp, obs) < c.shelf_exit_margin or float(Hp[:, 2].min()) - sup < c.shelf_exit_margin:
            return False
        if held_too:
            Op = q + held
            if clr(Op, obs) < c.shelf_exit_margin or float(Op[:, 2].min()) - sup < 0.0:
                return False
        return True
    for lz in c.mw_take_exit_lifts:
        up = qg + np.r_[0.0, 0.0, lz]
        if not all(ok(qg + np.r_[0.0, 0.0, z_], held_too=False) for z_ in np.linspace(0.0, lz, 3)):
            continue
        for L in c.shelf_exit_outs:
            end = up + L * out; n = max(2, int(np.ceil(L / 0.01)) + 1)
            if not all(ok(up + s_ * (end - up), held_too=s_ > 0.0 or lz >= c.shelf_exit_margin) for s_ in np.linspace(0.0, 1.0, n)):
                continue
            if all(ok(end + np.r_[0.0, 0.0, dz]) for dz in np.arange(0.0, c.shelf_exit_rise + 1e-9, 0.01)):
                return [up, end], dict(out_mm=round(1000 * L), dir=0.0, lift_mm=round(1000 * lz), level_first=True)
    return None
