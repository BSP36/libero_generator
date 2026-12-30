"""Height profiles: the lowest admissible grip-site height at a planar pose, given every obstacle
box that a gripper part (or a held object treated as one) would overlap."""
from __future__ import annotations

import numpy as np

from .geometry import _rect_inside, body_boxes, rect_hits_box, rect_hits_box_mask, rect_hits_corners
from .rotation import rot2
from .scene import Scene, owner

def required_z(scene: Scene, grasp: Grasp, pt_xy, u, prm: PlanParams):
    """Lowest admissible grip-site height with the site at pt_xy and the finger axis u, and the body that sets it. The
    rectangle-vs-box pre-test of every (body, part) is evaluated at once (geometry.rect_hits_box_mask); the exact test of
    `exact` bodies and the z / max update run over the hits in (body, part) order."""
    req, who = -np.inf, ""
    near_goal = np.linalg.norm(np.asarray(pt_xy) - grasp.xy) <= prm.entry_tol
    m = prm.margin_xy
    keys = list(scene.bodies); Bs = list(scene.bodies.values())
    if Bs:
        bc, bh = body_boxes(Bs)
        mb = np.array([max(0.0, m + B.margin_dxy) for B in Bs], float)
        parts = list(scene.gripper); cs = [_centre(pt_xy, u, part) for part in parts]
        M = np.stack([rect_hits_box_mask(cs[j], u, part.eu + mb, part.ew + mb, bc, bh) for j, part in enumerate(parts)], 1)
        for kb, j in zip(*np.nonzero(M)):
            k, B, part = keys[kb], Bs[kb], parts[j]
            is_target = k == grasp.target
            if is_target and part.finger and near_goal:
                continue
            mbk = max(0.0, m + B.margin_dxy)
            if getattr(B, "exact", False) and not rect_hits_corners(cs[j], u, part.eu + mbk, part.ew + mbk, B.corners):
                continue
            z = B.top + (prm.palm_clear if is_target and near_goal else prm.margin_z) - part.z_lo
            if z > req:
                req, who = z, k
    return req, who


def _centre(pt_xy, u, part):
    """Centre of a part's rectangle: the site, shifted by the part's offset (du along the finger axis u, dw across)."""
    c = np.asarray(pt_xy, float)
    du, dw = getattr(part, "du", 0.0), getattr(part, "dw", 0.0)
    return c if (du == 0.0 and dw == 0.0) else c + du * np.asarray(u) + dw * np.array([-u[1], u[0]])


def _axis(u, part):
    """The part's rectangle axis: the finger axis u, turned by the part's `rot` (a held object's own frame)."""
    rot = getattr(part, "rot", 0.0)
    return u if not rot else rot2(u, rot)


def required_z_parts(scene: Scene, parts, exclude: set, pt_xy, u, margin_xy: float, margin_z: float):
    """required_z for an arbitrary part list (gripper + held object) and no target exemptions."""
    req, who = -np.inf, ""
    for k, B in scene.bodies.items():
        if k in exclude:
            continue
        for part in parts:
            if rect_hits_box(_centre(pt_xy, u, part), _axis(u, part), part.eu + margin_xy, part.ew + margin_xy, B.lo, B.hi):
                z = B.top + margin_z - part.z_lo
                if z > req:
                    req, who = z, k
    return req, who


def required_z_hollow(scene: Scene, parts, exclude: set, pt_xy, u, prm: PlanParams, dest: str, inner: tuple | None):
    """required_z_parts, but a part whose footprint lies entirely inside the destination's inner box
    (the contain region's xy box, 'inner') may go down to the inner floor + margin instead of the rim. With an inner box
    the destination may be split into its geoms ('<dest>#<i>', the lowered release into a compartment): every piece
    counts as the destination."""
    req, who = -np.inf, ""
    for k, B in scene.bodies.items():
        if k in exclude:
            continue
        for part in parts:
            if not rect_hits_box(_centre(pt_xy, u, part), _axis(u, part), part.eu + prm.margin_xy, part.ew + prm.margin_xy, B.lo, B.hi):
                continue
            if inner is not None and owner(k) == owner(dest) and _rect_inside(_centre(pt_xy, u, part), _axis(u, part), part.eu + prm.plunge_wall, part.ew + prm.plunge_wall, inner[0], inner[1]):
                z = inner[0][2] + prm.margin_z - part.z_lo
            else:
                z = B.top + prm.tr_margin_z - part.z_lo
            if z > req:
                req, who = z, k
    return req, who


def ground_z(scene: Scene, pt_xy, u, prm: PlanParams) -> float:
    big = max(scene.gripper, key=lambda q: q.eu * q.ew)
    tops = [B.top for B in scene.bodies.values() if rect_hits_box(np.asarray(pt_xy), u, big.eu + prm.margin_xy, big.ew + prm.margin_xy, B.lo, B.hi)]
    return max(tops) if tops else scene.support_z
