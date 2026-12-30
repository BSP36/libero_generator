"""Enclosure of insert: LIBERO's region box, the free interior around it and
the side opening, from the fixture's own geoms in the region's frame.

The region is LIBERO's in_box (site position +- |R size|, floor 1 cm lower). The interior is the region box
grown in each of the six directions up to the nearest geom of the fixture that overlaps the central `core`
part of the region's span on the other two axes (walls, floor plate, ceiling; the region can reach past a
wall, and the microwave's control-panel strip at the front edge must not close the opening); a horizontal direction without such a geom is the
opening (the microwave's front, its door swung aside)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...common import scene as S


@dataclass
class Enclosure:
    pos: np.ndarray               # region centre (world)
    mat: np.ndarray               # region frame (columns = local axes in world)
    region_lo: np.ndarray         # LIBERO's in_box in the region frame (relative to pos)
    region_hi: np.ndarray
    lo: np.ndarray                # free interior in the region frame
    hi: np.ndarray
    out: np.ndarray               # world unit horizontal vector out of the opening
    axis: int                     # local axis of the opening
    sign: int                     # +1: the opening is at hi[axis], -1: at lo[axis]
    fixture: str                  # root body of the fixture

    def to_world(self, q):
        return self.pos + self.mat @ np.asarray(q, float)

    def to_local(self, x):
        return self.mat.T @ (np.asarray(x, float) - self.pos)


def _env(env):
    e = getattr(env, "env", env)
    while not hasattr(e, "object_sites_dict") and hasattr(e, "env"):
        e = e.env
    return e


def find_enclosure(env, scene: S.Scene, region: str, reach: float = 0.3, core: float = 0.5) -> Enclosure:
    e = _env(env); so = e.object_sites_dict[region]
    pos = np.array(e.sim.data.get_site_xpos(region)); mat = np.array(e.sim.data.get_site_xmat(region)).reshape(3, 3)
    fixture = S.find_body(scene, so.parent_name)
    B = scene.bodies[fixture]
    boxes = [B.corners[8 * i: 8 * i + 8] for i in range(len(B.geoms))]
    size = np.asarray(so.size, float); floor = None
    if abs(mat[2, 2]) < 0.9:                     # a site frame whose z is not vertical (the LIBERO-90 shelf's regions are turned
        size = np.abs(mat @ size); mat = np.eye(3)   # 90 deg about y): the world-aligned box, which is LIBERO's in_box (pos +- |R size|)
        tables = [Bt for k, Bt in scene.bodies.items() if "table" in S.owner(k) and min(Bt.hi[:2] - Bt.lo[:2]) > 0.5]
        floor = max((float(Bt.hi[2]) for Bt in tables), default=None)   # a region without a floor plate of its own (the shelf's
    return enclosure_from_boxes(pos, mat, size, boxes, fixture, region, reach, core, floor=floor)   # bottom) stands on the table


def enclosure_from_boxes(pos, mat, size, boxes, fixture: str = "", region: str = "", reach: float = 0.3, core: float = 0.5,
                         floor: float | None = None) -> Enclosure:
    """find_enclosure on explicit data: region centre / frame / half sizes and the fixture's geom boxes (8 corners each).
    floor: world height of the support under the region, used when no fixture geom closes the region from below."""
    rlo, rhi = -size.copy(), size.copy(); rlo[2] -= 0.01                       # in_box floor 1 cm lower (region frame z = world z here)
    lo, hi = rlo - reach, rhi + reach
    open_dirs = []; bounding = []
    for ax in range(3):
        oth = [a for a in range(3) if a != ax]
        for sgn in (-1, 1):
            best = None
            for cor in boxes:
                L = (cor - pos) @ mat; glo, ghi = L.min(0), L.max(0)
                if all(glo[a] < core * size[a] and ghi[a] > -core * size[a] for a in oth):   # overlaps the region's core on the other axes
                    face = glo[ax] if sgn > 0 else ghi[ax]
                    if sgn > 0 and face >= 0.0 and (best is None or face < best[0]):
                        best = (face, glo, ghi)
                    if sgn < 0 and face <= 0.0 and (best is None or face > best[0]):
                        best = (face, glo, ghi)
            if best is None:
                if ax < 2:
                    open_dirs.append((ax, sgn))
            else:
                bounding.append((ax,) + best[1:])
                if sgn > 0:
                    hi[ax] = best[0]
                else:
                    lo[ax] = best[0]
    if floor is not None and not any(a == 2 and glo[2] < 0.0 for a, glo, ghi in bounding):
        lo[2] = max(lo[2], floor - pos[2])
    if len(open_dirs) != 1:
        raise NotImplementedError(f"insert: expected one side opening of {region}, found {open_dirs}")
    ax, sgn = open_dirs[0]
    # the opening plane: where the shortest of the bounding walls / floor / ceiling ends on the open side
    ends = [(ghi[ax] if sgn > 0 else glo[ax]) for a, glo, ghi in bounding if a != ax]
    if sgn > 0:
        hi[ax] = min(ends)
    else:
        lo[ax] = max(ends)
    out = mat[:, ax] * sgn; out[2] = 0.0; out /= np.linalg.norm(out)
    return Enclosure(pos, mat, rlo, rhi, lo, hi, out, ax, sgn, fixture)



def height_window(E: Enclosure, h_obj: float, floor_gap: float) -> dict:
    """Height-window pre-check. Both handle chains carry the body upright, centred in the
    opening's height window, and set it down to `floor_gap` over the enclosure's floor (policy._plan_carry,
    tilted.plan_tilted_carry: z_rel = floor + floor_gap + site height over the body's bottom); at that release the body's top
    is at floor + floor_gap + h_obj, so a free height (interior - object) below floor_gap leaves no release with the body
    under the ceiling: proven infeasible for these chains. Nothing else in them is a hard requirement: a carry that cannot keep
    `carry_margin` to the floor plate / ceiling falls back to the unchecked sharp_L path and is executed,
    so carry_margin must not enter this rule. Heights as the
    planners take them: world z of the interior (E.pos[2] + E.lo[2] / E.hi[2]) and the held body's axis-aligned height at rest."""
    floor = float(E.pos[2] + E.lo[2]); ceil = float(E.pos[2] + E.hi[2])
    free = ceil - floor - float(h_obj); need = float(floor_gap)
    return dict(ok=bool(free >= need), interior_mm=round(1000 * (ceil - floor), 1), h_obj_mm=round(1000 * float(h_obj), 1),
                window_mm=round(1000 * free, 1), needed_mm=round(1000 * need, 1), floor_gap_mm=round(1000 * need, 1),
                floor=round(floor, 4), ceil=round(ceil, 4), fixture=E.fixture)
