"""Knob model and grasp of turn_on_off.

A knob is the child body of an articulated fixture that carries a hinge joint with turn-on / turn-off
ranges (flat_stove_1_button: a 68 mm disc with a 92 x 25 mm grip ridge on top, hinge about world z).
The grasp pinches the ridge across its width: finger axis = the ridge's minor axis (the half-turn
symmetric choice with the smaller gripper rotation), site on the hinge axis projected onto the ridge's
centre line, optionally shifted along the ridge (`offset`, so that the turn pushes the ridge with the
pads; centred on the hinge the knob follows only about half of the hand's turn), pads within the ridge height, the
fingertips floor_clear above the disc and the palm palm_clear above the ridge."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...common.approach import Grasp
from ...common.geometry import footprint
from ...common.params import PlanParams
from ...common.profile import required_z
from ...common.rotation import wrap
from ...common.scene import Body, Scene, split_large


@dataclass
class Knob:
    joint: str
    body: str                     # knob body name
    axis: np.ndarray              # hinge axis (world unit vector)
    anchor: np.ndarray            # a point on the hinge axis (world)
    q: float                      # joint position at the snapshot
    on_min: float                 # turn-on threshold (q >= on_min)
    off_max: float                # turn-off threshold (q < off_max)
    geoms: list                   # collision geoms of the knob body
    ridge: list                   # the grip geoms (rising above the disc)


def find_knob(env, fixture: str) -> Knob:
    """The hinge joint of `fixture` that has turn-on ranges, its body, axis and grip geoms."""
    import mujoco
    from ...common import scene as S
    e = getattr(env, "env", env)
    while not hasattr(e, "get_object") and hasattr(e, "env"):
        e = e.env
    obj = e.get_object(fixture)
    art = obj.object_properties["articulation"]
    m, d = S._raw(env.sim)
    for jn in obj.joints:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        b = int(m.jnt_bodyid[j]); R = d.xmat[b].reshape(3, 3)
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and S.is_collision(m, g)]
        tops = {g: float(S.geom_world_box(m, d, g)[:, 2].max()) for g in geoms}
        disc = min(tops.values())
        ridge = [g for g in geoms if tops[g] > disc + 0.01] or geoms
        return Knob(jn, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), R @ m.jnt_axis[j], d.xpos[b] + R @ m.jnt_pos[j],
                    float(d.qpos[m.jnt_qposadr[j]]), float(min(art["default_turnon_ranges"])), float(max(art["default_turnoff_ranges"])), geoms, ridge)
    raise KeyError(f"{fixture}: no hinge joint with turn-on ranges")


def knob_scene(scene: Scene, knob: Knob, key: str = "knob") -> Scene:
    """Planning scene: the knob body as one target body `key`, every other multi-geom body split into its geom boxes."""
    owner_body = next(k for k, B in scene.bodies.items() if set(knob.geoms) & set(B.geoms))
    B = scene.bodies[owner_body]
    idx = {g: i for i, g in enumerate(B.geoms)}
    kc = np.vstack([B.corners[8 * idx[g]: 8 * idx[g] + 8] for g in knob.geoms])
    rest = [g for g in B.geoms if g not in knob.geoms]
    bodies = {k: v for k, v in scene.bodies.items() if k != owner_body}
    if rest:
        rc = np.vstack([B.corners[8 * idx[g]: 8 * idx[g] + 8] for g in rest])
        bodies[owner_body] = Body(owner_body, rc.min(0), rc.max(0), rc, rest)
    sc = split_large(replace(scene, bodies=bodies), max_extent=0.0)
    sc.bodies[key] = Body(key, kc.min(0), kc.max(0), kc, list(knob.geoms))
    return sc


def knob_grasp(scene: Scene, knob: Knob, prm: PlanParams, key: str = "knob", offset: float = 0.0, base_xy=None, flip: bool = False,
               alt_yaw: bool = False) -> Grasp:
    """Ridge pinch grasp (module docstring). `scene` = knob_scene(...). `offset` moves the grasp along the
    ridge away from the hinge (to the side farther from the robot base): turning the hand about the hinge
    then pushes the ridge sideways with the pads instead of twisting it by pad friction alone. `flip` takes the other
    side (toward the base): used when the preferred side is not clear of the fixture (a knob already turned on, LIBERO-90
    "turn off the stove": the turned ridge puts the far finger over the burner plate). `alt_yaw` takes the other half-turn
    of the pinch (the larger gripper rotation): used when the turn that follows would drive the wrist past its limit
    (wrist_plan)."""
    B = scene.bodies[key]
    idx = {g: i for i, g in enumerate(B.geoms)}
    rc = np.vstack([B.corners[8 * idx[g]: 8 * idx[g] + 8] for g in knob.ridge])
    centre, axes, widths = footprint(rc)
    major, minor = axes[0], axes[1]
    a = knob.anchor[:2]
    xy = centre + major * float((a - centre) @ major)                  # hinge axis projected on the ridge centre line
    if offset:
        reach = 0.5 * float(widths[0]) - 0.012                         # keep the pads on the ridge
        sgn = 1.0 if base_xy is None or float((xy - np.asarray(base_xy)[:2]) @ major) >= 0 else -1.0
        if flip:
            sgn = -sgn
        xy = xy + sgn * major * min(offset, max(0.0, reach))
    fa0 = scene.finger_axis[:2]; yaw0 = float(np.arctan2(fa0[1], fa0[0]))
    d = (float(np.degrees(wrap(np.arctan2(minor[1], minor[0]) - yaw0))) + 90.0) % 180.0 - 90.0
    if alt_yaw:
        d = d - 180.0 if d >= 0 else d + 180.0
    u = np.array([np.cos(yaw0 + np.radians(d)), np.sin(yaw0 + np.radians(d))])
    ridge_lo, ridge_hi = float(rc[:, 2].min()), float(rc[:, 2].max())
    disc_top = float(np.max([B.corners[8 * idx[g]: 8 * idx[g] + 8, 2].max() for g in knob.geoms if g not in knob.ridge] or [ridge_lo]))
    palm = min((p.z_lo for p in scene.gripper if not p.finger), default=0.06)
    z_palm = ridge_hi + prm.palm_clear - palm
    z_disc = disc_top + prm.floor_clear - scene.tip_dz
    z_mid = 0.5 * (max(ridge_lo, disc_top) + ridge_hi) - scene.pad_center_dz
    z = float(max(z_palm, z_disc, z_mid))
    width = float(np.ptp((rc[:, :2] - xy) @ u))
    g = Grasp(target=key, xy=xy, z=z, z_pre=float(max(z, ridge_hi + prm.margin_z - scene.tip_dz)), finger_axis=np.r_[u, 0.0], width=width,
              contact_width=width, height=ridge_hi - ridge_lo, top=ridge_hi, yaw_delta=float(np.radians(d)))
    clear, who = required_z(scene, g, xy, u, prm)
    pads = [p for p in scene.gripper if p.finger and "pad" in p.name] or [p for p in scene.gripper if p.finger]
    pad_lo, pad_hi = z + min(p.z_lo for p in pads), z + max(p.z_hi for p in pads)
    g.bounds = dict(kind="knob_ridge", z_palm=z_palm, z_disc=z_disc, z_mid=z_mid, ridge=[ridge_lo, ridge_hi], disc_top=disc_top, widths=widths.tolist(),
                    grasp_clear=bool(clear <= z + 1e-6), grasp_binding=(who if clear > z + 1e-6 else ""), feasible=bool(clear <= z + 1e-6),
                    axis_offset_mm=float(1000 * np.linalg.norm(xy - a)), flipped=bool(flip), alt_yaw=bool(alt_yaw), pad_overlap_mm=float(1000 * (min(ridge_hi, pad_hi) - max(ridge_lo, disc_top, pad_lo))))
    return g


J7_LIMIT = 2.8973                                                      # Panda joint 7 range (rad)


def wrist_plan(j7: float, yaw_delta: float, az_delta: float, turn: float) -> tuple[float, float]:
    """Predicted wrist (joint 7) angle after the approach and after the turn. With the hand pointing down, the hand's
    world yaw is about (joint 1 - joint 7 + const) and joint 1 follows the hand's azimuth about the robot base, so the
    approach changes joint 7 by az_delta - yaw_delta and the turn (hand yaw += turn) by -turn (rad).
    LIBERO-90 turn off (N-40, knob at 1.8 rad): the preferred half-turn and the turn after it would need joint 7 past its
    limit."""
    a = j7 + az_delta - yaw_delta
    return a, a - turn
