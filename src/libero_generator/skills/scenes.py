"""Planning scenes of the skills used by pick_and_place (shared with the other primitives)."""
from __future__ import annotations

from dataclasses import replace

from ..common import scene as S


def fine_planning_scene(ctx, scene, keep, split=True):
    """Scene used for clearance checks: every multi-geom body except `keep` split into its geom boxes
    (round objects lose their empty bounding-box corners, fixtures their hidden interiors) and the
    hand modelled from its mesh (common.scene.refine_hand)."""
    c = ctx.ctrl
    sc = S.split_large(scene, keep=keep, max_extent=c.split_extent) if split else scene
    if split and c.slice_tilted > 0:                              # tilted boxes: local tops (common.scene.slice_tilted)
        sc = S.slice_tilted(sc, tol=c.slice_tilted)
    if c.fixture_margin_xy is not None:                           # fixtures cannot be displaced and the oracle's collision rule
        sc = fixture_margins(ctx, sc)                             # tracks only movable objects: a smaller horizontal margin
    return S.refine_hand(sc, ctx.env.sim) if c.refine_hand else sc


def fixture_margins(ctx, sc):
    """Planning copy with Body.margin_dxy = fixture_margin_xy - margin_xy on the fixtures' bodies (the env's fixtures_dict;
    the oracle's collision rule tracks only the movable objects' positions)."""
    e = getattr(ctx.env, "env", ctx.env)
    while not hasattr(e, "fixtures_dict") and hasattr(e, "env"):
        e = e.env
    root = lambda k: S.owner(k).split("~")[0]
    fixtures = {root(S.find_body(sc, n)) for n in getattr(e, "fixtures_dict", {}) if has_body(sc, n)}
    d = min(0.0, ctx.ctrl.fixture_margin_xy - ctx.prm.margin_xy)
    return replace(sc, bodies={k: (replace(B, margin_dxy=d) if root(k) in fixtures else B) for k, B in sc.bodies.items()})


def has_body(sc, name):
    try:
        S.find_body(sc, name); return True
    except Exception:
        return False


def inner_env(env, attr):
    """The wrapped env that has `attr` (objects_dict, fixtures_dict, object_sites_dict)."""
    e = getattr(env, "env", env)
    while not hasattr(e, attr) and hasattr(e, "env"):
        e = e.env
    return e


def drawer_frame(env, dest: str):
    """In(obj, drawer region): (interior box lo, hi (LIBERO's in_box, site +- |R size|), the drawer's collision geoms,
    outward slide direction (xy unit, the way the drawer opens), width direction (xy unit, perpendicular))."""
    import mujoco
    import numpy as np
    e = inner_env(env, "object_sites_dict")
    so = e.object_sites_dict[dest]; m, d = S._raw(env.sim)
    pos = np.array(e.sim.data.get_site_xpos(dest)); mat = np.array(e.sim.data.get_site_xmat(dest)).reshape(3, 3)
    half = np.abs(mat @ np.asarray(so.size, float)); lb, ub = pos - half, pos + half
    geoms = set(); o = None
    for jn in getattr(so, "joints", []) or []:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn); b = int(m.jnt_bodyid[j])
        geoms |= {g for g in range(m.ngeom) if m.geom_bodyid[g] == b and S.is_collision(m, g)}
        a = d.xmat[b].reshape(3, 3) @ m.jnt_axis[j]
        if o is None and np.linalg.norm(a[:2]) > 1e-6:
            o = a[:2] / np.linalg.norm(a[:2])
            parent = int(m.body_parentid[b])                    # outward: from the cabinet body toward the drawer
            if np.dot(pos[:2] - d.xpos[parent][:2], o) < 0:
                o = -o
    if o is None:
        return None
    return lb, ub, geoms, o, np.array([-o[1], o[0]])
