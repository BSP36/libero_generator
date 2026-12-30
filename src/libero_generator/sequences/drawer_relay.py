"""Drawer relay: an object taken out of an open drawer and put into a lower drawer of the same cabinet (SequenceParams
flag `drawer_relay`, default off).

The open source drawer covers the destination, so the step becomes

    pick_and_place(target -> a free spot)  ->  Close(source)  ->  Open(destination, skipped if open)  ->
    pick_and_place(target -> destination)

The spot is the cabinet's own top (`<fixture>_top_side`) when nothing stands on it, else a table region of the BDDL whose
centre is at least `free` from every other body's box."""
from __future__ import annotations

import numpy as np

LEVELS = ("top", "middle", "bottom")          # LIBERO cabinets' drawer regions, top first


def _level(region: str):
    for i, lv in enumerate(LEVELS):
        if region.endswith(f"_{lv}_region"):
            return i, region[: -len(f"_{lv}_region")]
    return None, None


def _source_region(env, target: str):
    """(source region name, fixture) of the drawer the target rests in, or (None, None)."""
    from ..common import scene as S
    from ..primitives.pick_and_place.drawer import drawer_support
    sc = S.snapshot(env.sim)
    key = S.find_body(sc, target)
    sup = drawer_support(env.sim, key) if key else None
    if not sup:
        return None, None
    j = sup["joint"]                                                   # e.g. wooden_cabinet_1_top_level
    for lv in LEVELS:
        if j.endswith(f"_{lv}_level"):
            fx = j[: -len(f"_{lv}_level")]
            return f"{fx}_{lv}_region", fx
    return None, None


def _free_table_region(env, target: str, free: float, fixture: str = ""):
    """(site region, free distance): the fixture's own top (`<fixture>_top_side`: the shortest carries, for the
    step budget) when nothing else stands on it, else a table site region `free` clear of every other body."""
    from ..common import scene as S
    e = getattr(env, "env", env)
    sites = getattr(e, "object_sites_dict", {}) or {}
    sc = S.snapshot(env.sim)
    tkey = S.find_body(sc, target)
    for top in ((f"{fixture}_top_side", fixture) if fixture else ()):   # the region site, else the fixture body itself (an On
        if top in sites:                                                 # an object destination: its origin, landing on its top
            p = np.array(e.sim.data.get_site_xpos(top))                  # board; custom BDDLs may define no top_side region)
        elif top == fixture:
            import mujoco
            m, d = S._raw(env.sim)
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, fixture + "_main")
            if b < 0:
                continue
            p = d.xpos[b].copy()
        else:
            continue
        fx = [B for k, B in sc.bodies.items() if k.startswith(fixture)]
        z_top = max((float(B.hi[2]) for B in fx), default=-np.inf)
        covered = any(float(B.hi[2]) >= z_top - 0.005 and B.lo[0] <= p[0] <= B.hi[0] and B.lo[1] <= p[1] <= B.hi[1] for B in fx)
        on = [k for k, B in sc.bodies.items() if k != tkey and not k.startswith(fixture) and float(B.lo[2]) > z_top - 0.02
              and np.linalg.norm(np.maximum(np.maximum(B.lo[:2] - p[:2], p[:2] - B.hi[:2]), 0.0)) < free]
        if covered and not on:
            return top, None
    others = [B for k, B in sc.bodies.items() if k != tkey and float(B.hi[0] - B.lo[0]) < 0.5]   # not the table
    names = [n for n in sites if "table" in str(getattr(sites[n], "parent_name", "")) or n.startswith("main_table")]
    pref = [n for n in names if target in n] + [n for n in names if target not in n]
    for n in pref:
        p = np.array(e.sim.data.get_site_xpos(n))
        d = min((float(np.linalg.norm(np.maximum(np.maximum(B.lo[:2] - p[:2], p[:2] - B.hi[:2]), 0.0))) for B in others), default=np.inf)
        if d >= free:
            return n, round(d, 3)
    return None, None


def relay_steps(env, steps: list, free: float = 0.08):
    """(steps, info): the sequence with the relay inserted where it applies (see the module docstring), else unchanged."""
    from ..primitives.open_close.articulation import find_joints
    out, info = [], []
    for st in steps:
        a = st.get("args", {})
        if st["primitive"] == "pick_and_place" and a.get("contain") and a.get("dest"):
            dl, dfx = _level(a["dest"])
            src, sfx = _source_region(env, a["target"]) if dl is not None else (None, None)
            sl, _ = _level(src) if src else (None, None)
            if src and sfx == dfx and sl is not None and sl < dl:
                js = [j for j in find_joints(env, src) if j.kind == "slide"]
                is_open = bool(js) and not all(j.is_closed(j.q) for j in js)
                spot, dist = _free_table_region(env, a["target"], free, sfx) if is_open else (None, None)
                info.append(dict(target=a["target"], source=src, dest=a["dest"], open=is_open, spot=spot, spot_free_m=dist))
                if is_open and spot:
                    if out and out[-1].get("implicit") and out[-1]["primitive"] == "open_close" and out[-1]["args"].get("target") == a["dest"]:
                        opener = out.pop()                               # the implicit Open of the destination: after the Close
                    else:
                        opener = None
                    out.append(dict(primitive="pick_and_place", args=dict(target=a["target"], dest=spot), literal=["On", a["target"], spot],
                                    relay=True))
                    out.append(dict(primitive="open_close", args=dict(target=src, open=False), literal=["Close", src], relay=True,
                                    retreat_after=0.05))           # up before the re-pick: the push ends beside the object on top
                                                                   # (the approach otherwise knocks the object off the top)
                    if opener is not None:
                        out.append(opener)
                    out.append(st)
                    continue
        out.append(st)
    return out, info


def relay_up_steps(env, steps: list, free: float = 0.08):
    """Upward drawer relay (SequenceParams drawer_relay_up): a pick_and_place into a CLOSED drawer region ABOVE the open drawer the
    target rests in (same cabinet, e.g. bottom -> middle): the destination's implicit Open, run first, pulls the higher drawer out over
    the source and the target cannot be reached. Becomes

        pick_and_place(target -> cabinet top / free table region)  ->  Open(destination)  ->  pick_and_place(target -> destination)

    (the source drawer stays open: it is below the destination). (steps, info); unchanged where it does not apply."""
    from ..primitives.open_close.articulation import find_joints
    out, info = [], []
    for st in steps:
        a = st.get("args", {})
        if st["primitive"] == "pick_and_place" and a.get("contain") and a.get("dest"):
            dl, dfx = _level(a["dest"])
            src, sfx = _source_region(env, a["target"]) if dl is not None else (None, None)
            sl, _ = _level(src) if src else (None, None)
            if src and sfx == dfx and sl is not None and sl > dl:
                jd = [j for j in find_joints(env, a["dest"]) if j.kind == "slide"]
                dest_closed = bool(jd) and not any(j.is_open(j.q) for j in jd)
                spot, dist = _free_table_region(env, a["target"], free, sfx) if dest_closed else (None, None)
                info.append(dict(target=a["target"], source=src, dest=a["dest"], up=True, dest_closed=dest_closed, spot=spot, spot_free_m=dist))
                if dest_closed and spot:
                    opener = out.pop() if (out and out[-1].get("implicit") and out[-1]["primitive"] == "open_close"
                                           and out[-1]["args"].get("target") == a["dest"]) else None
                    out.append(dict(primitive="pick_and_place", args=dict(target=a["target"], dest=spot), literal=["On", a["target"], spot],
                                    relay=True))
                    out.append(opener if opener is not None else dict(primitive="open_close", args=dict(target=a["dest"], open=True),
                                                                      literal=["Open", a["dest"]], skip_if_holds=True, implicit=True))
                    out.append(st)
                    continue
        out.append(st)
    return out, info


def mark_take_open(env, steps: list) -> list:
    """Open-and-take (SequenceParams drawer_take_open): mark (step["take_open"] = True) every Open of a drawer region that a
    LATER pick step takes its target out of (the target rests in that drawer at the start). Returns info rows."""
    info = []
    for i, st in enumerate(steps):
        if st["primitive"] != "open_close" or not st["args"].get("open") or _level(st["args"].get("target", ""))[0] is None:
            continue
        for later in steps[i + 1:]:
            if later["primitive"] in ("pick_and_place", "pick_and_drop") and later.get("args", {}).get("target"):
                src, _ = _source_region(env, later["args"]["target"])
                if src == st["args"]["target"]:
                    st["take_open"] = True; info.append(dict(step=i, region=src, target=later["args"]["target"])); break
    return info
