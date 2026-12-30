"""Close-push press: press a dropped flat object's raised rim down (SequenceParams cp_press, default off).

After the sequence's last step has put a flat object somewhere and the goal does not hold yet:
  1. the fingers close and the hand starts down toward a hover height over the object;
  2. when the object has landed tilted more than cp_press_tilt, the move is joined into a path to just above its raised
     rim and on down until the fingertips are cp_press_over below the height the rim would have lying flat;
  3. the path must keep cp_press_margin from every body except the object; otherwise the hand stops and waits."""
from __future__ import annotations

import numpy as np

from ..common import posed
from ..common import scene as S
from ..common.paths import Path, blend, linear


def _tilt_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), -1.0, 1.0))))


class PressFlat:
    """Post-sequence press of a flat object (see the module docstring). step(...) -> (pr, pr1, R) or None (not applicable)."""

    def __init__(self, seq):
        self.seq = seq; self.c = seq.ctrl; self.k0 = None; self.path = None; self.j0 = None; self.info = dict(state="off")
        self.key = None; self.prev_x = None; self.slow = 0; self.zs = []

    def applies(self) -> bool:
        st = self.seq.steps[-1] if self.seq.steps else None
        ch = self.seq.children[-1] if self.seq.children else None
        if st is None or ch is None or st["primitive"] != "pick_and_place" or not st["args"].get("dest"):
            return False
        try:
            g = ch.plan.grasp
            h = float(g["height"] if isinstance(g, dict) else g.height)
        except Exception:                                              # noqa: BLE001
            return False
        self.h = h
        return h < self.c.cp_press_h

    def _body(self):
        import mujoco
        m, d = S._raw(self.seq.env.sim)
        sc = S.snapshot(self.seq.env.sim)
        key = S.find_body(sc, self.seq.steps[-1]["args"]["target"])
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, key)
        return sc, key, d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()

    def _brake_from(self, k, R):
        """The current reference braked to rest (Path) and its end."""
        P = self.path; j = min(k - self.j0, P.T); v0 = P.p[min(j + 1, P.T)] - P.p[j]; p_ref = P.p[j]
        s0 = float(np.linalg.norm(v0))
        if s0 <= 5e-4:
            return None, p_ref
        N = max(3, int(np.ceil(1.875 * s0 / self.seq.prm.a_max)))
        uu = np.arange(N + 1) / N; g = uu - (2.5 * uu ** 4 - 3.0 * uu ** 5 + uu ** 6)
        B = Path(p_ref + np.outer(N * g, v0), np.repeat(np.asarray(R, float)[None], N + 1, 0), {})
        return B, B.p[-1]

    def step(self, k, p, R, obs):
        """Reference (pr, pr1, R, R1, Rm) for step k, or None to fall back to the composer's own done action."""
        c = self.c
        if self.k0 is None:
            if not self.applies():
                self.info = dict(state="not_applicable"); self.k0 = -1
                return None
            sc, key, x, Rb = self._body()
            self.key = key; self.prev_x = x; self.k0 = k
            z_top = float(sc.bodies[key].hi[2])
            dz = min(c.cp_press_hover_drop, max(0.0, float(p[2]) - (z_top + c.cp_press_hover)))
            hov = linear(p, R, p - np.array([0.0, 0.0, dz]), R, c.cp_press_v_hover, self.seq.prm.a_max) if dz > 1e-3 else None
            self.path = hov if hov is not None else Path(p[None], R[None], {})
            self.j0 = k; self.info = dict(state="hover", k0=k, hover_drop_mm=round(1000 * dz, 1))
        if self.k0 < 0:
            return None
        st = self.info["state"]
        if st in ("hover", "press"):
            sc, key, x, Rb = self._body()
            v = float(np.linalg.norm(x - self.prev_x)); self.prev_x = x
            tilt = _tilt_deg(Rb)
        if st == "hover":
            self.slow = self.slow + 1 if v < c.cp_press_v else 0
            if self.slow >= 2 and k > self.k0:
                self.info.update(landed=k, tilt_deg=round(tilt, 1))
                if tilt <= c.cp_press_tilt:
                    self.info["state"] = "flat"
                else:
                    self._plan_press(k, sc, key, x, R)
        elif st == "press":                                            # never pin the object: once it lies flat, or the hand has
            self.zs.append(float(p[2]))                                # stopped going down (pressing on a wedged object), up again
            stalled = len(self.zs) > c.cp_press_stall and self.zs[-1 - c.cp_press_stall] - self.zs[-1] < 0.0005 and k - self.j0 > 8
            if tilt <= c.cp_press_tilt or stalled:
                self.info.update(state="lift", lift_at=k, lift_tilt_deg=round(tilt, 1), stalled=bool(stalled))
                B, e = self._brake_from(k, R)
                up = linear(e, self.path.R[min(k - self.j0, self.path.T)], e + np.array([0.0, 0.0, c.cp_press_lift]),
                            self.path.R[-1], c.v_retreat, self.seq.prm.a_max)
                if B is not None:
                    up, _ = blend([B, up], [B.T])
                self.path = up; self.j0 = k
        j = min(k - self.j0, self.path.T); j1 = min(j + 1, self.path.T); jm = max(j - 1, 0)
        return self.path.p[j], self.path.p[j1], self.path.R[j], self.path.R[j1], self.path.R[jm]

    def _plan_press(self, k, sc, key, x, R):
        from ..common.rotation import quat_xyzw_to_mat, rodrigues
        c = self.c; B = sc.bodies[key]
        corners = np.asarray(B.corners, float)
        hi = corners[int(np.argmax(corners[:, 2]))]
        z_lo = float(corners[:, 2].min())
        d = x[:2] - hi[:2]; n = float(np.linalg.norm(d)); u = d / n if n > 1e-6 else np.zeros(2); u3 = np.r_[u, 0.0]
        snap = S.refine_fingers(S.refine_hand(S.snapshot(self.seq.env.sim, finger_q=0.0), self.seq.env.sim), self.seq.env.sim)
        parts = posed.part_points(snap, closed=True, spacing=0.004)
        fingers = np.vstack([q for nm, q in parts if "finger" in nm or "pad" in nm])
        ob = posed.obstacles(S.split_large(sc, max_extent=0.0), skip=(key,))
        Rs = quat_xyzw_to_mat(snap.site_quat)
        brake, start = self._brake_from(k, R)
        R = np.asarray(R, float); a0 = R[:, 2]
        tilt = self.info["tilt_deg"]; z_flat = z_lo + self.h
        tried = []; best = None
        for pitch in c.cp_press_pitches:                               # fingertips leaning toward the raised rim, the hand body back
            kx = np.cross(a0, -u3); nk = float(np.linalg.norm(kx))    # over the object (a vertical hand meets the closed drawer's bar
            Rp = rodrigues(kx / nk * np.radians(pitch)) @ R if (pitch and nk > 1e-6) else R   # above the rim)
            pts = fingers @ (Rp @ Rs.T).T
            lead = pts[int(np.argmin(pts[:, 2]))]                       # lowest fingertip point (site frame, world axes)
            for din in np.arange(c.cp_press_in, min(c.cp_press_in_max, n) + 1e-9, 0.006):   # from the raised rim inward
                tip = np.r_[hi[:2] + din * u, hi[2] - din * np.tan(np.radians(tilt))]
                site_above = tip - lead + np.array([0.0, 0.0, c.cp_press_above])
                site_down = np.r_[site_above[:2], z_flat - c.cp_press_over - lead[2]]
                m1 = linear(start, R, site_above, Rp, self.seq.prm.v_max, self.seq.prm.a_max)
                m2 = linear(site_above, Rp, site_down, Rp, c.cp_press_v_down, self.seq.prm.a_max)
                pieces = ([brake] if brake is not None else []) + [m1, m2]
                ov = ([brake.T] if brake is not None else []) + [int(round(c.cp_press_blend * min(m1.T, m2.T)))]
                J, _ = blend(pieces, ov)
                clr, where = posed.path_clearance(J.p, J.R, Rs, parts, ob, every=1)
                tried.append(dict(pitch=pitch, in_mm=round(1000 * din, 1), clearance_mm=round(1000 * clr, 1), binding=where))
                if clr >= c.cp_press_margin:
                    best = J; break
            if best is not None:
                break
        self.info.update(rim=np.round(hi, 4).tolist(), z_flat=round(z_flat, 4), tried=tried[-6:], n_tried=len(tried))
        if best is None:
            self.info["state"] = "blocked"
            self.path = brake if brake is not None else Path(start[None], R[None], {}); self.j0 = k
            return
        self.info.update(state="press", press_T=best.T, press_pitch=tried[-1]["pitch"], press_in_mm=tried[-1]["in_mm"])
        self.path = best; self.j0 = k
