"""The derived-episode npz (one writer for every derivation).

Keys: front / wrist (T,S,S,3) uint8, S = the camera size, rotated 180 deg ([::-1, ::-1], the reference dataset's video convention), state (T,8) =
eef pos + axis-angle + gripper qpos, action (T,7), joint_pos (T,7), eef_quat (T,4, x,y,z,w) float32; init_state (flattened sim
state, float64) + fixture_names / fixture_pos / fixture_quat (w,x,y,z) = the scene's reproduction handle;
object_names / object_pos (T,n,3) / object_quat (T,n,4, w,x,y,z) and joint_names / joint_qpos (T,m) (fixture hinge / slide joints)
float32; meta = json. np.savez_compressed, no simulator states. Frame t = the observation before action t.
"""
from __future__ import annotations

import json

import numpy as np


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def write_npz(res: dict, path: str, meta: dict) -> int:
    """res = replay.Replayer.replay(..., record=True) with res['init_state'] the episode's init_state. Returns T."""
    O = res["obs"]; T = int(res["n_steps"]); fx = res.get("fixtures") or {}
    np.savez_compressed(
        path, front=O["front"][:T, ::-1, ::-1].astype(np.uint8), wrist=O["wrist"][:T, ::-1, ::-1].astype(np.uint8),
        state=O["state"][:T].astype(np.float32), action=np.asarray(res["actions"][:T], np.float32), joint_pos=O["joint_pos"][:T].astype(np.float32),
        eef_quat=O["eef_quat"][:T].astype(np.float32), init_state=np.asarray(res["init_state"], np.float64),
        fixture_names=np.array(list(fx), dtype=str), fixture_pos=np.array([v[0] for v in fx.values()], np.float64).reshape(-1, 3),
        fixture_quat=np.array([v[1] for v in fx.values()], np.float64).reshape(-1, 4), object_names=np.array(res["object_names"], dtype=str),
        object_pos=O["object_pos"][:T].astype(np.float32), object_quat=O["object_quat"][:T].astype(np.float32),
        joint_names=np.array(res["joint_names"], dtype=str), joint_qpos=O["joint_qpos"][:T].astype(np.float32),
        meta=np.array(json.dumps(meta, default=json_default)))
    return T
