"""Failure packets: the structured record of one failed generation attempt, the input of the failure judge
(runtime/failure_judge.py).

    failure_packet/<episode>/
      packet.json   task / BDDL / instruction / init source, the chain (skills with start / finish steps), the failing step
                    and literal, planner info (reject strings, window / pre-check, clearances and their binding boxes,
                    grasp kind, margin level, tilt), the oracle's verdict (done, collision, non-target displacement, lift),
                    wall time, retry / candidate history, and how every frame was chosen
      frames/       first / grasp / release / fail / last: agentview + wrist camera when the run was rendered (the target
                    and the goal region drawn from the recorded camera matrix), otherwise a schematic (top view + front
                    elevation of the recorded boxes, hand and target at that step); the frames_source field says which
      topdown.png   top view at the failing step: object AABBs, goal region, executed hand path, hand at the failing step

Read-only: everything comes from the run directory (result.json, log.npz, frames_*.npy when rendered), the attempt record
of scripts/make_demos.py when one lies next to it (<run dir>/../../records/*.jsonl) and the BDDL file; no environment is
built, nothing is simulated. A planning rejection (result.json `infeasible`, no log.npz) gives a packet without frames; an
attempt record without a run directory (reason `timeout`) gives a packet.json only (`build_from_record`).

Which run is a failure. With an attempt record: the record decides (`accepted` false), because make_demos rejects some runs
after the generation accepted them (reasons replay_mismatch, collision of the export replay, toppled_held, action_range,
duplicate_of:<episode>) and result.json still says `accepted: true` for those; such a packet has the failing-step rule
`acceptance_rejected` and the block `acceptance` (the reason and what the export replay measured). Without a record
(scripts/generate.py): result.json decides.

log.npz here is the generator's own run log (runtime/episode.py: hand site path `p`, gripper command `action[:, 6]`, the
active step's target body position `target_pos`, gripper clearances, the planning-time body AABBs `bodies` / `body_lo` /
`body_hi`, sequence `step_bounds`, `cam` = agentview camera matrix of a rendered run), not the export npz (export/npz.py).
Other objects' trajectories are not in it: boxes other than the active target are drawn at their planning-time poses
(an earlier step's target at its last logged position)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from ..tasks import bddl as B

DRIFT_MM = 5.0              # in-hand drift (|(target - hand) - its value at the grasp|) that counts as the target not following
GRASP_SETTLE = 8            # steps from the close command to the grasp when the run did not record `grasped` (about 1 dead step + 2 ramp steps + the closing)
PACKET_LIMIT = 2_000_000    # bytes per packet
KEYS = ("first", "grasp", "release", "fail", "last")
PLANNER_KEY = re.compile(r"(reason|reject|fallback|binding|clear|margin|window|precheck|interior|h_obj|needed|floor_gap|tilt|"
                         r"kind|candidates|admissible|slip|infeasible|feasible|ik_err|flare|pitch_deg|lean_deg|rim_deg)", re.I)


# ---------------------------------------------------------------------------------------------- loading
def load_run(run_dir: Path) -> tuple[dict, dict | None]:
    run_dir = Path(run_dir)
    r = json.loads((run_dir / "result.json").read_text())
    lp = run_dir / "log.npz"
    z = dict(np.load(lp, allow_pickle=True)) if lp.exists() else None
    return r, z


def bddl_path(r: dict) -> Path | None:
    """BDDL file of a generate.py run: a LIBERO suite name is looked up in the benchmark, an absolute suite is a BDDL directory."""
    if r.get("suite") and r.get("task"):
        from .sources import LIBERO_ROOT
        suite = Path(r["suite"])
        return (suite if suite.is_absolute() else LIBERO_ROOT / "bddl_files" / suite) / f"{r['task']}.bddl"
    return None


def task_id(episode_id: str) -> str:
    """R1-S-06-0000 -> S-06; L-S-06-0003 -> S-06."""
    core = episode_id.rsplit("-", 1)[0]
    head, _, rest = core.partition("-")
    return rest if rest else core


# ---------------------------------------------------------------------------------------------- the chain
def chain(r: dict) -> list[dict]:
    """[{step, primitive, literal, args, start, finish, trans_end, skipped}] for a sequence (steps.bounds + steps_plan), one entry
    for a single primitive (start 0, finish = done or the last active step)."""
    st = r.get("steps") or {}
    if r.get("primitive") == "sequence" and st.get("bounds"):
        plan = r.get("steps_plan") or []
        out = []
        for b in st["bounds"]:
            i = b["step"]
            out.append(dict(step=i, primitive=b.get("primitive"), literal=b.get("literal"), args=(plan[i].get("args") if i < len(plan) else None),
                            start=b.get("start"), finish=b.get("finish"), trans_end=b.get("trans_end"), skipped=bool(b.get("skipped"))))
        return out
    if r.get("primitive") == "sequence" and r.get("infeasible"):
        return [dict(step=None, primitive=r["infeasible"].get("primitive"), literal=None, args=None, start=None, finish=None, trans_end=None, skipped=False)]
    lit = (r.get("literals") or [[None]])[0][0]
    return [dict(step=0, primitive=r.get("primitive"), literal=lit, args={k: r.get(k) for k in ("target", "dest") if r.get(k) is not None},
                 start=(0 if st else None), finish=(st.get("done") if st else None), trans_end=None, skipped=False)]


def literal_truth(r: dict) -> list:
    return [[lit, val] for lit, val in (r.get("literals") or [])]


def _same(a, b) -> bool:
    return a is not None and b is not None and [str(x).lower() for x in a] == [str(x).lower() for x in b]


def failing_step(r: dict) -> dict:
    """Which step of the chain failed. A planning rejection: the rejected primitive. Otherwise the first step that never finished
    (no finish step), else the last step whose literal is false at the end (a later step can undo an earlier one), else
    (every literal true: a collision) the step in which the first non-target displacement crossed the rule."""
    ch = chain(r); truth = literal_truth(r)
    if r.get("infeasible"):
        inf = r["infeasible"]
        idx = next((c["step"] for c in ch if c.get("primitive") == inf.get("primitive") and not c.get("skipped")), ch[0]["step"])
        lit = next((c["literal"] for c in ch if c["step"] == idx), None)
        if lit is None:
            lit = next((l for l, _ in truth if l and str(l[0]).lower() == "in" and inf.get("target") in l), None)
        return dict(index=idx, literal=lit, rule="planning_rejected", reason=inf.get("reason"))
    false_lits = [l for l, v in truth if v is False]
    for c in ch:
        if not c["skipped"] and c["finish"] is None and c["start"] is not None:
            return dict(index=c["step"], literal=c["literal"], rule="step_not_finished")
    bad = [c for c in ch if any(_same(c["literal"], l) for l in false_lits)]
    for c in bad:                                                      # the first false step that no later step touches
        later = set().union(*[_objects(x) for x in ch if x["step"] > c["step"]] or [set()])
        if not (_objects(c, literal_only=True) & later):
            return dict(index=c["step"], literal=c["literal"], rule="literal_false_at_end")
    if bad:                                                            # every false step is touched later: the last one
        return dict(index=bad[-1]["step"], literal=bad[-1]["literal"], rule="literal_false_at_end")
    if false_lits:                                                     # a single primitive whose literal is false
        return dict(index=ch[-1]["step"], literal=false_lits[0], rule="literal_false_at_end")
    k = _collision_step(r)
    if k is not None:
        c = next((c for c in ch if c["start"] is not None and c["start"] <= k and (c["finish"] is None or k <= (c["trans_end"] or c["finish"]))), ch[-1])
        return dict(index=c["step"], literal=c["literal"], rule="collision")
    return dict(index=ch[-1]["step"], literal=ch[-1]["literal"], rule="unknown")


def _objects(c: dict, literal_only: bool = False) -> set:
    """Object / region names a chain step names (its literal's arguments, and unless literal_only its args target / dest / nested)."""
    out = {str(x) for x in (c.get("literal") or [])[1:]}
    if not literal_only:
        a = c.get("args") or {}
        out |= {str(a[k]) for k in ("target", "dest") if a.get(k)} | {str(x) for x in (a.get("nested") or [])}
    return out


def _collision_step(r: dict):
    objs = (r.get("collision") or {}).get("objects") or {}
    ks = [v.get("first_over_mm_step") for v in objs.values() if isinstance(v, dict) and v.get("first_over_mm_step") is not None]
    return int(min(ks)) if ks else None


# ---------------------------------------------------------------------------------------------- key frames
def _window(r: dict, z: dict, idx) -> tuple[int, int]:
    n = len(z["p"])
    c = next((c for c in chain(r) if c["step"] == idx), None)
    if c is None or c["start"] is None:
        return 0, n - 1
    end = c["trans_end"] if c.get("trans_end") is not None else c["finish"]
    return int(c["start"]), int(min(n - 1, end if end is not None else n - 1))


def gripper_events(a6: np.ndarray, lo: int, hi: int) -> tuple[int | None, int | None]:
    """First close command (open/zero -> positive) in [lo, hi] and the first open command after it."""
    close = next((k for k in range(max(lo, 0), hi + 1) if a6[k] > 0 and (k == 0 or a6[k - 1] <= 0)), None)
    if close is None and lo > 0 and a6[lo] > 0:
        close = lo
    if close is None:
        return None, None
    rel = next((k for k in range(close + 1, len(a6)) if a6[k] <= 0 and a6[k - 1] > 0), None)
    return close, rel


def key_steps(r: dict, z: dict, fail: dict) -> tuple[dict, dict]:
    """{first, grasp, release, fail, last} -> step (None when absent) and the rule that chose each one. grasp = first gripper-close
    command of the failing step, release = the first open command after it, fail = the step at which the failure is judged."""
    n = len(z["p"]); a6 = np.asarray(z["action"])[:, 6]
    lo, hi = _window(r, z, fail["index"])
    close, rel = gripper_events(a6, lo, hi)
    st = r.get("steps") or {}
    if r.get("primitive") != "sequence" and st.get("close") is not None:   # a single primitive records its own events
        close = int(st["close"]); rel = st.get("released") if st.get("released") is not None else rel
    ks = dict(first=0, grasp=close, release=(int(rel) if rel is not None else None), last=n - 1)
    why = dict(first="first logged step", grasp="first gripper-close command of the failing step",
               release="first gripper-open command after the grasp", last="last logged step")
    drift = in_hand_drift(r, z, close, rel, hi)
    kc = _collision_step(r)
    if r.get("oracle_collided") and kc is not None:
        ks["fail"] = min(kc, n - 1); why["fail"] = "first step a non-target object's displacement crossed the collision rule (result.json collision.objects)"
    elif drift.get("first_over_step") is not None:
        ks["fail"] = drift["first_over_step"]; why["fail"] = f"first step the target drifted > {DRIFT_MM:g} mm from its in-hand pose (target not following the hand)"
    else:
        ks["fail"] = hi; why["fail"] = "end of the failing step (its finish / hand-over step, else the last step)"
    if ks["grasp"] is None:
        why["grasp"] = "no gripper-close command in the failing step"
    if ks["release"] is None:
        why["release"] = "no gripper-open command after the grasp"
    return ks, why


def in_hand_drift(r: dict, z: dict, close, rel, hi) -> dict:
    """|(target - hand) - value at the grasp| from the grasp (`grasped`, else close + GRASP_SETTLE) to the release (or the end of the
    step): max, at the release, and the first step over DRIFT_MM."""
    if close is None:
        return {}
    st = r.get("steps") or {}
    g = st.get("grasped") if (r.get("primitive") != "sequence" and st.get("grasped") is not None) else close + GRASP_SETTLE
    end = rel if rel is not None else hi
    g = int(min(g, max(close, end - 1)))
    if end <= g:
        return {}
    d = (np.asarray(z["target_pos"]) - np.asarray(z["p"]))[g:end + 1]
    dev = 1000 * np.linalg.norm(d - d[0], axis=1)
    over = np.where(dev > DRIFT_MM)[0]
    return dict(from_step=g, to_step=int(end), max_mm=round(float(dev.max()), 1), at_release_mm=round(float(dev[-1]), 1),
                first_over_step=(int(over[0] + g) if len(over) else None))


# ---------------------------------------------------------------------------------------------- planner info
def _summary(r: dict, idx) -> dict:
    """The failing step's planner summary (sequence step_runs[i].summary; the result itself for a single primitive)."""
    if r.get("primitive") == "sequence":
        sr = next((s for s in (r.get("step_runs") or []) if s.get("step") == idx), None)
        return (sr or {}).get("summary") or {}
    return r


def _flatten(d, prefix="", out=None, depth=0):
    out = {} if out is None else out
    if depth > 6 or len(out) > 400:
        return out
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("params", "ctrl", "official", "five", "five_reference", "reference", "steps_plan", "step_runs", "literals", "evaluator_model"):
                continue
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(d, list) and d and isinstance(d[0], dict):
        for i, v in enumerate(d[:6]):
            _flatten(v, f"{prefix}[{i}]", out, depth + 1)
    else:
        out[prefix] = d
    return out


def _round(v):
    if isinstance(v, float):
        return None if math.isnan(v) else (round(v, 4) if abs(v) < 10 else round(v, 1))
    if isinstance(v, list):
        return [_round(x) for x in v[:12]]
    return v


def planner_info(r: dict, idx) -> dict:
    s = _summary(r, idx)
    plan = s.get("plan") or {}; grasp = plan.get("grasp") or {}
    ins = s.get("insert") or {}
    flat = {k: _round(v) for k, v in _flatten(s).items() if PLANNER_KEY.search(k.split(".")[-1] if "." in k else k) or PLANNER_KEY.search(k)}
    flat = {k: v for k, v in flat.items() if not (isinstance(v, list) and len(v) > 12)}
    rejects = sorted({str(v) for k, v in _flatten(s).items() if isinstance(v, str) and re.search(r"(reason|fallback|reject)", k, re.I)})
    for k, v in (s.items() if isinstance(s, dict) else []):
        if isinstance(v, dict) and isinstance(v.get("rejected"), dict) and v["rejected"]:
            rejects.append(f"{k}.rejected: " + ", ".join(f"{a} x{b}" for a, b in list(v["rejected"].items())[:8]))
    tilt = None
    for k, v in _flatten(s).items():
        if re.search(r"tilt(_deg)?$", k) and isinstance(v, (int, float)):
            tilt = v; break
    clr = sorted(((v, k) for k, v in _flatten(s).items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                  and re.search(r"clear(ance)?_mm$", k) and v > -999), key=lambda x: x[0])
    binding = next((v for k, v in _flatten(s).items() if "binding" in k and v), None)
    return dict(
        grasp_kind=s.get("grasp_kind") or grasp.get("kind"), grasp_target=grasp.get("target"), margin_level=s.get("margin_level"), place_margin_level=s.get("place_margin_level"),
        tilt_deg=tilt, stack=s.get("stack"), under_reason=(s.get("under") or {}).get("reason") if isinstance(s.get("under"), dict) else None,
        plan_fallback=(plan.get("checks") or {}).get("fallback"), plan_min_margin_mm=_mm((plan.get("checks") or {}).get("min_margin")),
        insert_precheck=ins.get("precheck"), infeasible=r.get("infeasible"),
        min_planned_clearance=(dict(mm=_round(clr[0][0]), field=clr[0][1]) if clr else None), first_binding=binding,
        reject_strings=rejects[:20], numbers=dict(list(flat.items())[:160]))


def _mm(v):
    return None if v is None else round(1000 * float(v), 2)


# ---------------------------------------------------------------------------------------------- geometry for drawing
def _body_key(names, obj):
    names = [str(n) for n in names]
    for cand in (f"{obj}_main", obj):
        if cand in names:
            return cand
    return next((n for n in names if n.startswith(obj)), None)


def goal_box(r: dict, z: dict | None, literal, bddl_text: str) -> dict | None:
    """The goal of `literal` as a world box {lo, hi, label, approx}: an object (On x plate_1) -> its planning-time AABB; a region
    of an object / fixture (In x wooden_tray_1_contain_region) -> that body's AABB (insert's pre-check interior floor / ceil when
    recorded); a table region -> the BDDL ranges around the table AABB centre (approximate)."""
    if not literal or len(literal) < 3 or z is None or "bodies" not in z:
        if literal and len(literal) == 2 and z is not None and "bodies" in z:   # Open / Close / Turn: the fixture itself
            k = _body_key(z["bodies"], literal[1].replace("_heating_region", "").replace("_region", ""))
            if k:
                i = [str(n) for n in z["bodies"]].index(k)
                return dict(lo=z["body_lo"][i].tolist(), hi=z["body_hi"][i].tolist(), label=f"{literal[1]} (fixture AABB)", approx=True)
        return None
    names = [str(n) for n in z["bodies"]]; dest = str(literal[2])
    k = _body_key(names, dest)
    if k:
        i = names.index(k)
        return dict(lo=z["body_lo"][i].tolist(), hi=z["body_hi"][i].tolist(), label=f"{dest} (object AABB)", approx=False)
    tree = B.parse_sexp(bddl_text); regs = B._find(tree, ":regions") or []
    for reg in regs[1:]:
        if not isinstance(reg, list) or not reg:
            continue
        name = str(reg[0]); tgt = next((str(x[1]) for x in reg[1:] if isinstance(x, list) and x and x[0] == ":target"), None)
        if tgt is None or dest != f"{tgt}_{name}":
            continue
        rng = next((x for x in reg[1:] if isinstance(x, list) and x and x[0] == ":ranges"), None)
        kt = _body_key(names, tgt) or next((n for n in names if "table" in n), None)
        if rng and len(rng) > 1 and isinstance(rng[1], list) and rng[1] and kt is not None:
            x0, y0, x1, y1 = (float(v) for v in rng[1][0])
            i = names.index(kt); c = 0.5 * (z["body_lo"][i] + z["body_hi"][i]); top = float(z["body_hi"][i][2])
            return dict(lo=[c[0] + x0, c[1] + y0, top], hi=[c[0] + x1, c[1] + y1, top + 0.05], label=f"{dest} (BDDL ranges, table frame; approx)", approx=True)
        fk = _body_key(names, tgt)
        if fk:
            i = names.index(fk); lo = z["body_lo"][i].tolist(); hi = z["body_hi"][i].tolist()
            pc = ((r.get("infeasible") or {}) if r.get("infeasible") else {})
            for s in (r.get("step_runs") or []):
                pc = pc or ((s.get("summary") or {}).get("insert") or {}).get("precheck") or {}
            if pc.get("floor") is not None and pc.get("ceil") is not None:
                lo[2], hi[2] = float(pc["floor"]), float(pc["ceil"])
            return dict(lo=lo, hi=hi, label=f"{dest} ({tgt} AABB{', interior floor/ceil' if pc.get('floor') is not None else ''}; approx)", approx=True)
    return None


def _boxes_at(r, z, k, fail_idx):
    """[(name, lo, hi, is_target)] at step k: the active target's box moved by its logged displacement, earlier targets at their last
    logged positions, everything else at the planning-time pose."""
    names = [str(n) for n in z["bodies"]]; lo = np.asarray(z["body_lo"], float).copy(); hi = np.asarray(z["body_hi"], float).copy()
    tp = np.asarray(z["target_pos"]); ch = [c for c in chain(r) if c["start"] is not None and not c["skipped"]]
    tgt_of = lambda c: (c.get("args") or {}).get("target") or (c["literal"][1] if c.get("literal") and len(c["literal"]) > 1 else None)
    cur = None
    for c in ch:
        t = tgt_of(c); kk = _body_key(names, t) if t else None
        if kk is None:
            continue
        s0 = int(c["start"]); s1 = int(c["trans_end"] if c.get("trans_end") is not None else (c["finish"] if c["finish"] is not None else len(tp) - 1))
        s1 = min(s1, len(tp) - 1)
        if s0 > k:
            break
        i = names.index(kk); kq = min(k, s1)
        d = tp[kq] - tp[s0]
        lo[i] += d; hi[i] += d
        if s0 <= k <= s1 or c["step"] == fail_idx:
            cur = kk
    return [(n, lo[j], hi[j], n == cur) for j, n in enumerate(names)], cur


# ---------------------------------------------------------------------------------------------- drawing
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


TABLE_FILL = "#ece3d2"


def _plan_axes(ax, r, z, k, goal, fail_idx, title, path_upto=True, zoom=None):
    from matplotlib.patches import Rectangle
    boxes, cur = _boxes_at(r, z, k, fail_idx)
    for n, lo, hi, isT in boxes:
        if "table" in n:
            ax.add_patch(Rectangle((lo[1], lo[0]), hi[1] - lo[1], hi[0] - lo[0], fc=TABLE_FILL, ec="#9a8f7a", lw=0.8, zorder=0)); continue
        ax.add_patch(Rectangle((lo[1], lo[0]), hi[1] - lo[1], hi[0] - lo[0], fc=("#e0453a" if isT else "#7fa6c4"), alpha=(0.6 if isT else 0.45),
                               ec="k", lw=0.6, zorder=2))
        ax.text(0.5 * (lo[1] + hi[1]), hi[0] + 0.004, n.replace("_main", "") + (" (target)" if isT else ""), fontsize=6, ha="center", va="bottom", zorder=5)
    if goal:
        g0, g1 = goal["lo"], goal["hi"]
        ax.add_patch(Rectangle((g0[1], g0[0]), g1[1] - g0[1], g1[0] - g0[0], fill=False, ec="#1d8a3a", lw=1.6, ls="--", zorder=4))
        ax.text(g0[1], g0[0] - 0.006, "goal: " + goal["label"], fontsize=6, color="#1d8a3a", va="top", zorder=5)
    P = np.asarray(z["p"])
    ax.plot(P[:, 1], P[:, 0], ":", color="#2e9b4f", lw=0.8, alpha=0.6, zorder=3, label="hand path, whole run")
    ax.plot(P[: k + 1, 1] if path_upto else P[:, 1], P[: k + 1, 0] if path_upto else P[:, 0], "-", color="#2e9b4f", lw=1.0, zorder=3, label="hand path up to this step")
    closed = float(np.asarray(z["action"])[k, 6]) > 0
    ax.plot([P[k, 1]], [P[k, 0]], marker=("X" if closed else "o"), ms=9, mfc=("#222" if closed else "none"), mec="#222", zorder=6,
            label=f"hand at step {k} ({'closed' if closed else 'open'} cmd)")
    ax.plot([P[0, 1]], [P[0, 0]], marker="s", ms=5, color="#666", zorder=6, label="hand at step 0")
    if zoom is not None:
        (y0, y1), (x0, x1) = zoom; ax.set_xlim(y0, y1); ax.set_ylim(x0, x1)
    ax.set_aspect("equal"); ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlabel("y (m)  (+y = right as seen from the robot)", fontsize=7); ax.set_ylabel("x (m)  (+x = front, away from the robot)", fontsize=7)
    ax.tick_params(labelsize=6); ax.set_title(title, fontsize=8); ax.legend(fontsize=5.5, loc="lower right")


def _elev_axes(ax, r, z, k, goal, fail_idx, zoom=None):
    from matplotlib.patches import Rectangle
    boxes, _ = _boxes_at(r, z, k, fail_idx)
    for n, lo, hi, isT in boxes:
        if "table" in n:
            ax.axhline(hi[2], color="#9a8f7a", lw=1.0); continue
        ax.add_patch(Rectangle((lo[1], lo[2]), hi[1] - lo[1], hi[2] - lo[2], fc=("#e0453a" if isT else "#7fa6c4"), alpha=(0.6 if isT else 0.4), ec="k", lw=0.6))
    if goal:
        g0, g1 = goal["lo"], goal["hi"]
        ax.add_patch(Rectangle((g0[1], g0[2]), g1[1] - g0[1], g1[2] - g0[2], fill=False, ec="#1d8a3a", lw=1.4, ls="--"))
    P = np.asarray(z["p"]); closed = float(np.asarray(z["action"])[k, 6]) > 0
    ax.plot(P[:, 1], P[:, 2], ":", color="#2e9b4f", lw=0.8, alpha=0.6)
    ax.plot(P[: k + 1, 1], P[: k + 1, 2], "-", color="#2e9b4f", lw=1.0)
    ax.plot([P[k, 1]], [P[k, 2]], marker=("X" if closed else "o"), ms=8, mfc=("#222" if closed else "none"), mec="#222")
    if zoom is not None:
        ax.set_xlim(*zoom[0]); ax.set_ylim(*zoom[1])
    ax.set_aspect("equal"); ax.grid(alpha=0.25, lw=0.5); ax.tick_params(labelsize=6)
    ax.set_xlabel("y (m)", fontsize=7); ax.set_ylabel("z (m)", fontsize=7); ax.set_title("front elevation (y, z), seen from the robot", fontsize=8)


def _zoom(r, z, goal, fail_idx):
    """A view box around the hand path, the target and the goal (top: (y range, x range); elevation: (y range, z range))."""
    P = np.asarray(z["p"]); pts = [P]
    boxes, cur = _boxes_at(r, z, len(P) - 1, fail_idx)
    for n, lo, hi, isT in boxes:
        if "table" not in n:
            pts.append(np.array([lo, hi]))
    if goal:
        pts.append(np.array([goal["lo"], goal["hi"]]))
    A = np.vstack(pts); lo = A.min(0) - 0.05; hi = A.max(0) + 0.05
    tb = next((b for b in boxes if "table" in b[0]), None)
    zl = (tb[2][2] - 0.02) if tb is not None else lo[2]
    return ((lo[1], hi[1]), (lo[0], hi[0])), ((lo[1], hi[1]), (zl, hi[2]))


def draw_topdown(r, z, k, goal, fail_idx, path, title):
    plt = _plt()
    ztop, zel = _zoom(r, z, goal, fail_idx)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.6), dpi=90, gridspec_kw=dict(width_ratios=[1.25, 1]))
    _plan_axes(a1, r, z, k, goal, fail_idx, title, zoom=ztop)
    _elev_axes(a2, r, z, k, goal, fail_idx, zoom=zel)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def draw_schematic(r, z, k, goal, fail_idx, path, label, extra=""):
    plt = _plt()
    ztop, zel = _zoom(r, z, goal, fail_idx)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.4), dpi=80, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ph = str(np.asarray(z["phase"])[k]); cl = np.asarray(z["clearance"])[k]
    t = f"{label}: step {k}, phase {ph}, gripper cmd {np.asarray(z['action'])[k, 6]:+.0f}, hand clearance {('%.1f mm' % (1000 * cl)) if np.isfinite(cl) else 'n/a'}"
    _plan_axes(a1, r, z, k, goal, fail_idx, t + ("\n" + extra if extra else ""), zoom=ztop)
    _elev_axes(a2, r, z, k, goal, fail_idx, zoom=zel)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _project(cam, pts):
    P = np.c_[pts, np.ones(len(pts))] @ np.asarray(cam).T
    return P[:, :2] / P[:, 2:3]


def _corners(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for zz in (lo[2], hi[2])])


def camera_frame(img_av, img_eye, cam, boxes, goal, path, label):
    """agentview (natural orientation, the frames_*.npy convention) with the target box (red) and goal box (green) projected from the
    recorded camera matrix, beside the wrist camera, both nearest-upscaled to 512 px."""
    from PIL import Image, ImageDraw
    av = Image.fromarray(np.asarray(img_av, np.uint8)); s = 512 / av.size[0]
    av = av.resize((512, 512), Image.NEAREST); d = ImageDraw.Draw(av)
    if cam is not None and np.abs(cam).sum() > 0:
        for (lo, hi, col) in boxes + ([(goal["lo"], goal["hi"], (29, 160, 58))] if goal else []):
            uv = _project(cam, _corners(lo, hi)) * s
            d.rectangle([float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())], outline=col, width=3)
    ey = Image.fromarray(np.asarray(img_eye, np.uint8)).resize((512, 512), Image.NEAREST)
    out = Image.new("RGB", (1024, 540), (255, 255, 255)); out.paste(av, (0, 28)); out.paste(ey, (512, 28))
    ImageDraw.Draw(out).text((6, 6), label + "   [left: agentview, red = target, green = goal region; right: wrist]", fill=(0, 0, 0))
    out.save(path, quality=85)


# ---------------------------------------------------------------------------------------------- the packet
def oracle_verdict(r: dict, z: dict | None, fail: dict) -> dict:
    out = dict(done=r.get("done"), success=r.get("success"), accepted=r.get("accepted"), oracle_collided=r.get("oracle_collided"),
               collision_cause=(r.get("collision") or {}).get("cause"), non_target_max_disp_mm=r.get("max_disp_mm"),
               object_max_disp_mm=r.get("object_max_disp_mm"), collision_objects=(r.get("collision") or {}).get("objects"),
               literals_at_end=literal_truth(r), min_clearance_mm=_round(r.get("min_clearance_mm")),
               min_floor_clearance_mm=_round(r.get("min_floor_clearance_mm")), other_contact_steps=r.get("other_contact_steps"),
               slip_mm=_round(r.get("slip_mm")), n_steps=(r.get("five") or {}).get("n_steps"), replay_dev_mm=r.get("replay_dev_mm"),
               qc_flags=(r.get("qc") or {}).get("flags"))
    if z is not None and len(z.get("target_pos", [])):
        lo, hi = _window(r, z, fail["index"]); tp = np.asarray(z["target_pos"])[lo:hi + 1]
        out["failing_step_target"] = dict(start_xyz=np.round(tp[0], 3).tolist(), end_xyz=np.round(tp[-1], 3).tolist(),
                                         moved_mm=round(float(1000 * np.linalg.norm(tp[-1] - tp[0])), 1),
                                         lift_max_m=round(float(tp[:, 2].max() - tp[0, 2]), 3))
    return out


def history(r: dict) -> dict:
    sel = r.get("selected") or {}
    return dict(retry=r.get("retry"), skipped_retries=r.get("skipped_retries"),
                candidates=dict(key=sel.get("key"), chosen=sel.get("value"), ok=sel.get("ok"), scores=sel.get("scores"),
                                skipped=sel.get("skipped_candidates")) if sel else None,
                rot_kr_fallback=r.get("rot_kr_fallback"), pace=r.get("pace"), refine=r.get("refine"))


def _init_source(episode_id: str, inits: str | None) -> dict:
    """R1-S-06-0000 -> <inits>/1/S-06/0000.npz (scripts/sample_inits.py layout), when it exists; dataset scenes otherwise."""
    if not episode_id.startswith("R"):
        return dict(kind="dataset", episode=episode_id)
    head, rest = episode_id[1:].split("-", 1)
    tid, n = rest.rsplit("-", 1)
    p = Path(inits) / head / tid / f"{n}.npz" if inits else None
    return dict(kind="sampled", set=head, file=(str(p) if p is not None and p.exists() else None))


def _size(d: Path) -> int:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


# <packet>__r<round>[-<remedy kind>]: the id of the packet of a remedy run
_ROUND = re.compile(r"^(?P<base>.+)__r(?P<k>[1-9][0-9]*)(?:-(?P<kind>[A-Za-z0-9_.]+))?$")
# what make_demos measured at its own acceptance (after the generation): copied into the packet of a run it rejected there
ACCEPTANCE_KEYS = ("reason", "done_step", "n_actions", "oracle_collided", "max_disp_mm", "worst_obj", "action_absmax", "held_tilted",
                   "topple", "actions_sha16", "replay_dev_mm")


def attempt_record(run_dir) -> dict | None:
    """The make_demos attempt record of a run directory <out>/runs/<episode>: the LAST record of that episode id in
    <out>/records/*.jsonl (an attempt that was made again has several; the last one counts, as in make_demos). None when
    there is none (a run of scripts/generate.py, or no records directory)."""
    run_dir = Path(run_dir).resolve(); found = None
    if len(run_dir.parents) < 2:
        return None
    for f in sorted((run_dir.parents[1] / "records").glob("*.jsonl")):
        try:
            lines = f.read_text(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                rec = json.loads(line) if line.strip() else {}
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("kind") == "attempt" and rec.get("episode_id") == run_dir.name:
                found = rec
    return found


def remedy_origin(run_dir) -> dict | None:
    """{from_packet, round, kind} when `run_dir` is the run of a remedy attempt (scripts/apply_remedies.py: <out>/<kind>/<packet>/
    runs/<episode>, whose attempt record in <out>/<kind>/<packet>/records/*.jsonl carries `remedy.from_packet`), else None.
    `round` is 1 for the remedy of an original packet, k + 1 for the remedy of a packet of round k."""
    run_dir = Path(run_dir).resolve(); rec = attempt_record(run_dir)
    rem = (rec or {}).get("remedy")
    src = rem.get("from_packet") if isinstance(rem, dict) else None
    if not src:
        return None
    m = _ROUND.match(str(src))
    return dict(from_packet=str(src), round=(int(m["k"]) + 1 if m else 1), kind=str(rem.get("kind") or run_dir.parents[2].name))


def packet_id(run_dir) -> tuple[str, dict | None]:
    """(packet id, remedy origin or None) of a run directory. An ordinary run: `<parent directory>__<run directory name>`
    (`runs__<episode>` for scripts/make_demos.py, `<tag>__<episode>` for scripts/generate.py: one episode can fail in several
    runs). The run of a remedy attempt: `<id of the packet the remedy was made for>__r<round>-<remedy kind>`, so the packet
    of a failed remedy neither overwrites the packet it came from nor counts as already judged, and two remedies of one
    packet (its verdict was changed, both runs were rejected) get two ids. A run in a directory kept aside after an
    exception (`<packet>.failed<k>`) carries that directory's name in place of the packet's."""
    run_dir = Path(run_dir); origin = remedy_origin(run_dir)
    if origin is None:
        return f"{run_dir.parent.name}__{run_dir.name}", None
    own = run_dir.resolve().parents[1].name                            # <packet>, or <packet>.failed<k>
    base = own if own.startswith(origin["from_packet"] + ".failed") else origin["from_packet"]
    return f"{base}__r{origin['round']}-{origin['kind']}", origin


def build_packet(run_dir, out_root, label: str | None = None, inits: str | None = None, wall_s=None,
                 record: dict | None = None) -> Path:
    """Write failure_packet/<packet id>/ for the run directory `run_dir` (result.json [+ log.npz, frames_*.npy]); returns its
    path. `record` = the attempt record of the run (default: `attempt_record(run_dir)`). Refuses a run that is no failure
    (module docstring: the attempt record decides when there is one, else result.json) with ValueError."""
    run_dir = Path(run_dir); r, z = load_run(run_dir)
    if record is None:
        record = attempt_record(run_dir)
    generated = bool(r.get("accepted")) and not r.get("infeasible")    # the generation's own verdict
    if (record.get("accepted") if record is not None else generated):
        raise ValueError("accepted run, no failure packet")
    pid, origin = packet_id(run_dir)
    d = Path(out_root) / pid
    if (d / "packet.json").exists():                                   # the id is taken: the same run is rebuilt, another run is refused
        try:
            other = json.loads((d / "packet.json").read_text()).get("run_dir")
        except ValueError:
            other = None
        if other is not None and other != str(run_dir.resolve()):
            raise FileExistsError(f"{d}: the packet id {pid} is already used by the run directory {other}; this run is {run_dir.resolve()}. "
                                  f"Give another --out for it (packet ids are <parent directory>__<run directory name>)")
    (d / "frames").mkdir(parents=True, exist_ok=True)
    bp = bddl_path(r); text = bp.read_text() if (bp is not None and bp.exists()) else ""
    fail = failing_step(r)
    if fail["literal"] is None and r.get("infeasible") and text:         # a rejection before the chain was recorded: the goal literal
        t = r["infeasible"].get("target")                              # of the rejected object
        fail["literal"] = next((list(l) for l in B.goal_literals(text) if t in l), None)
    acceptance = None
    if record is not None and generated:                               # the generation passed; make_demos' acceptance rejected it
        acceptance = {k: record.get(k) for k in ACCEPTANCE_KEYS if record.get(k) is not None}
        fail = dict(fail, rule="acceptance_rejected", reason=record.get("reason"))
    packet = dict(
        packet_version=1, episode_id=r.get("episode_id"), label=label, run_dir=str(run_dir.resolve()),
        remedy_of=(origin or {}).get("from_packet"), remedy_round=(origin or {}).get("round"),
        task_id=(record or {}).get("task_id") or task_id(r.get("episode_id") or pid), task=r.get("task"), suite=r.get("suite"),
        bddl=(str(bp) if bp is not None else None), instruction=(record or {}).get("instruction") or (B.language(text) if text else None),
        goal=[list(l) for l in B.goal_literals(text)] if text else None,
        init_source=((dict(kind="record", file=record.get("init_file")) if record and record.get("init_file") else None)
                     or _init_source(r.get("episode_id") or pid, inits)),
        primitive=r.get("primitive"), chain=chain(r), failing_step=fail,
        planner=planner_info(r, fail["index"]), oracle_verdict=oracle_verdict(r, z, fail), acceptance=acceptance, history=history(r),
        wall_s=(wall_s if wall_s is not None else (record or {}).get("elapsed_s") or None),
        has_log=z is not None)
    files = {}
    if z is None:
        packet["frames_source"] = "none (no log.npz: the attempt was rejected while planning, before any motion)"
        packet["key_steps"] = None
    else:
        ks, why = key_steps(r, z, fail)
        packet["key_steps"] = ks; packet["key_step_rules"] = why
        lo, hi = _window(r, z, fail["index"]); close, rel = ks["grasp"], ks["release"]
        packet["in_hand_drift"] = in_hand_drift(r, z, close, rel, hi)
        packet["failing_window"] = [lo, hi]
        goal = goal_box(r, z, fail["literal"], text) if text else None
        packet["goal_box"] = goal
        fa, fe = run_dir / "frames_agentview.npy", run_dir / "frames_eye.npy"
        cam = np.asarray(z.get("cam")) if "cam" in z else None
        rendered = fa.exists() and fe.exists()
        if rendered:
            A = np.load(fa, mmap_mode="r"); E = np.load(fe, mmap_mode="r")
            ok_cam = cam is not None and np.abs(cam).sum() > 0
            packet["frames_source"] = ("camera: rendered agentview 512 px + wrist 256 px (frames_*.npy), boxes projected with the recorded "
                                       "agentview camera matrix (log.npz cam)" if ok_cam else
                                       "camera: rendered frames, no camera matrix in the log (boxes on topdown.png only)")
        else:
            packet["frames_source"] = ("schematic: the run was not rendered (--no-render), the log holds no camera images; each frame is a "
                                       "top view + front elevation of the recorded boxes, the hand and the target at that step")
        for key in KEYS:
            k = ks.get(key)
            if k is None:
                continue
            if rendered:
                kk = min(k, len(A) - 1)
                bx, cur = _boxes_at(r, z, k, fail["index"])
                tb = [(lo_, hi_, (224, 40, 40)) for n, lo_, hi_, isT in bx if isT]
                fn = f"{key}.jpg"; camera_frame(A[kk], E[kk], cam if ok_cam else None, tb, goal, d / "frames" / fn, f"{key} step {k} (frame {kk})")
            else:
                fn = f"{key}.png"; draw_schematic(r, z, k, goal, fail["index"], d / "frames" / fn, key)
            files[key] = dict(step=int(k), file=f"frames/{fn}", rule=why[key])
        draw_topdown(r, z, ks["fail"], goal, fail["index"], d / "topdown.png",
                     f"{pid}: top view at the failing step {ks['fail']} (step {fail['index']}, {fail['rule']})")
        files["topdown"] = dict(step=int(ks["fail"]), file="topdown.png")
    packet["files"] = files
    (d / "packet.json").write_text(json.dumps(packet, indent=1, default=_json_default, ensure_ascii=False))
    sz = _size(d); packet["bytes"] = sz
    if sz > PACKET_LIMIT:
        raise RuntimeError(f"{d}: packet {sz} bytes > {PACKET_LIMIT}")
    (d / "packet.json").write_text(json.dumps(packet, indent=1, default=_json_default, ensure_ascii=False))
    return d


def build_from_record(record: dict, out_root) -> Path:
    """A packet.json for an attempt that left no run directory (a records/*.jsonl attempt with the reason `timeout`: the attempt
    was stopped by its time limit before the run was written)."""
    eid = str(record["episode_id"]); sfx = f"_s{record['seed']}" if record.get("seed") is not None else ""
    pid = f"record__{eid}" + ("" if eid.endswith(sfx) else sfx)   # make_demos ids already end in _s<seed>
    d = Path(out_root) / pid; d.mkdir(parents=True, exist_ok=True)
    bp = record.get("bddl"); text = Path(bp).read_text() if bp and Path(bp).exists() else ""
    packet = dict(packet_version=1, episode_id=record["episode_id"], label=None, run_dir=None, task_id=record.get("task_id"),
                  bddl=bp, instruction=record.get("instruction") or (B.language(text) if text else None),
                  goal=[list(l) for l in B.goal_literals(text)] if text else None,
                  init_source=dict(kind="record", file=record.get("init_file")), primitive=None, chain=None,
                  failing_step=dict(index=None, literal=None, rule=f"no run directory: record reason '{record.get('reason')}'"),
                  planner=None, oracle_verdict=dict(done=record.get("done_step") is not None, oracle_collided=record.get("oracle_collided"),
                                                 non_target_max_disp_mm=record.get("max_disp_mm"), lift_max_m=record.get("lift_max_m"),
                                                 accepted=record.get("accepted"), reason=record.get("reason")),
                  history=None, wall_s=record.get("elapsed_s"), has_log=False,
                  frames_source="none (the attempt left no result.json / log.npz)", key_steps=None, files={},
                  record={k: v for k, v in record.items() if k not in ("bddl_sha256",)})
    (d / "packet.json").write_text(json.dumps(packet, indent=1, default=_json_default, ensure_ascii=False))
    return d


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and math.isnan(o):
        return None
    return str(o)
