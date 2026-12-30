"""Episode visualisation: the analysis view of the viewer (needs matplotlib and imageio-ffmpeg).

    python scripts/viz.py <workspace>/runs/<tag>/<episode> [--compare]
    python scripts/viz.py --diversity <nominal run> <seed run> ...      (overlay of the executed paths)
    python scripts/viz.py <run> --against <other run> --labels A B       (run-vs-run side by side)

Reads a run directory written by runtime.episode (result.json, log.npz, frames_*.npy) and writes next to it: plan.png
(top view and height profiles), video.mp4 (cameras with the planned and executed paths, live plots), with --compare
compare.mp4 (reference recording beside the episode) and with --diversity diversity.png.
Colours: reference blue, synthesised green, plan orange dashed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BLUE, GREEN, ORANGE, GREY, RED, VIOLET = "#2f6fb0", "#2e9b4f", "#e08a1e", "#8a8f98", "#c8423b", "#7c5cc4"


def project(cam: np.ndarray, pts: np.ndarray, H: int) -> np.ndarray:
    """World points -> (col, row) pixels of the flipped render (robosuite camera matrix convention)."""
    P = np.c_[pts, np.ones(len(pts))] @ cam.T
    uv = P[:, :2] / P[:, 2:3]
    return np.c_[uv[:, 0], uv[:, 1]]


def load(run: Path):
    z = dict(np.load(run / "log.npz", allow_pickle=True)); r = json.loads((run / "result.json").read_text())
    return z, r


def events(r):
    s = r["steps"]
    return [(s["close"], "close cmd", ORANGE), (s.get("touched"), "pads touch", GREY), (s["grasped"], "lift starts" if _carry_step(s) is not None else "grasped", GREEN),
            (s.get("released"), "open cmd", VIOLET), (s.get("done"), "goal", BLUE)]


def has_tr(z):
    return "tr_p" in z and len(z["tr_p"]) > 0


def _carry(r) -> dict:
    """The primitive's carry-phase summary (pick_and_drop 'transport', pick_and_place 'place'), or {}."""
    return r.get("transport") or r.get("place") or {}


def _carry_step(s):
    return s.get("transport", s.get("place"))


def transport_axes(ax, z, r):
    """Transport profile: distance along grasp -> destination vs site height."""
    P = z["tr_p"]; a = P[0, :2]; b = P[-1, :2]; u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    s = (z["tr_xy"] - a) @ u
    ax.plot(s, z["tr_req"], ":", color=RED, lw=1.2, label="required site height")
    ax.plot((P[:, :2] - a) @ u, P[:, 2], "--", color=ORANGE, lw=1.4, label="plan (site)")
    ax.plot((P[:, :2] - a) @ u, P[:, 2] + float(z["tr_held_dz"]), "--", color="#8a5a2b", lw=1.0, label="held object bottom")
    ax.axhline(float(z["tr_zc"]), color=GREY, lw=0.6, ls="-.")
    ax.set_title("carry profile (to the destination)", fontsize=8); ax.tick_params(labelsize=6)
    ax.set_xlabel("distance (m)", fontsize=7); ax.legend(fontsize=5.5, loc="lower center")
    return a, u


def plan_axes(fig, gs, z, r):
    """Top view (xy) and side height profile (s, z)."""
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
    names, lo, hi = z["bodies"], z["body_lo"], z["body_hi"]; tgt = r["plan"]["grasp"]["target"]
    for n, a, b in zip(names, lo, hi):
        isT = n == tgt
        ax1.add_patch(Rectangle((a[0], a[1]), b[0] - a[0], b[1] - a[1], fc=(GREEN if isT else GREY), alpha=(0.35 if isT else 0.25), ec="k", lw=0.6))
        ax1.text(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), n.replace("_main", "").replace("_1", ""), fontsize=6, ha="center", va="center")
    xy = z["prof_xy"]; gp = z["gripper_parts"]
    fa = np.asarray(z["finger_axis"])[:2]; fw = np.array([-fa[1], fa[0]]); c = z["plan_p"][-1, :2]
    for row in gp:                                                   # gripper part footprints at the grasp pose
        eu, ew = row[4], row[5]
        poly = np.array([c + fa * eu + fw * ew, c + fa * eu - fw * ew, c - fa * eu - fw * ew, c - fa * eu + fw * ew])
        ax1.fill(poly[:, 0], poly[:, 1], color=(VIOLET if row[3] else ORANGE), alpha=0.10, lw=0.5, ec=(VIOLET if row[3] else ORANGE))
    ax1.plot(z["plan_p"][:, 0], z["plan_p"][:, 1], "--", color=ORANGE, lw=1.4, label="plan")
    if has_tr(z):
        ax1.plot(z["tr_p"][:, 0], z["tr_p"][:, 1], "--", color=ORANGE, lw=1.4)
    ax1.set_aspect("equal"); ax1.set_title("top view (x, y) — gripper footprint at the grasp", fontsize=8)
    ax1.tick_params(labelsize=6); ax1.invert_xaxis()
    # side profile along the start -> grasp line
    s, req, gr = z["prof_s"], z["prof_req"], z["prof_ground"]
    ax2.fill_between(s, z["support_z"], gr, color=GREY, alpha=0.35, label="obstacle tops under the gripper")
    ax2.plot(s, req, ":", color=RED, lw=1.2, label="required site height")
    p = z["plan_p"]; a, b = xy[0], xy[-1]; u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    sp = (p[:, :2] - a) @ u
    ax2.plot(sp, p[:, 2], "--", color=ORANGE, lw=1.4, label="plan (site)")
    ax2.axhline(r["plan"]["grasp"]["z"], color=GREEN, lw=0.6, ls="-.")
    ax2.set_title("approach profile (s, z)", fontsize=8); ax2.tick_params(labelsize=6)
    ax2.set_xlabel("s (m)", fontsize=7); ax2.set_ylabel("z (m)", fontsize=7)
    return ax1, ax2, sp, u, a


def still(run: Path):
    z, r = load(run); tr = has_tr(z)
    fig = plt.figure(figsize=(14 if tr else 11, 4.2), dpi=130); gs = fig.add_gridspec(1, 3 if tr else 2, width_ratios=[1, 1.35, 1.35][: 3 if tr else 2])
    ax1, ax2, sp, u, a = plan_axes(fig, gs, z, r)
    n = int(r["steps"]["interest"]); P = z["p"][:n]
    k_tr = int(z["tr_from"]) if tr else n
    ax1.plot(P[:, 0], P[:, 1], color=GREEN, lw=1.2, label="executed")
    ax2.plot((P[:k_tr, :2] - a) @ u, P[:k_tr, 2], color=GREEN, lw=1.2, label="executed")
    ax2.legend(fontsize=6, loc="upper right"); ax1.legend(fontsize=6)
    if tr:
        ax3 = fig.add_subplot(gs[2]); a3, u3 = transport_axes(ax3, z, r)
        ax3.plot((P[k_tr:, :2] - a3) @ u3, P[k_tr:, 2], color=GREEN, lw=1.2)
    g = r["plan"]["grasp"]; t = _carry(r)
    fig.suptitle(f"{r['episode_id']}  {r['target']}  grasp z={g['z']*1000:.0f} mm, width {g['width']*1000:.0f} mm, yaw {g['yaw_delta_deg']:+.0f}°, offset {g.get('offset_mm', 0):.0f} mm  |  "
                 f"approach {r['plan']['T']} steps" + (f"  |  transport {t['T']} steps, cruise z {t['z_cruise']*1000:.0f} mm, move starts at lift step {t['t_h']}/{t['T_v']}" if t else "")
                 + (f"  |  variation seed {r['seed']}" if r.get("seed") is not None else ""), fontsize=8.5)
    fig.tight_layout(); fig.savefig(run / "plan.png"); plt.close(fig)


def _speed(p):
    return np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) * 1000]


def video(run: Path, fps: int = 20):
    import imageio.v2 as iio
    z, r = load(run)
    fr = np.load(run / "frames_agentview.npy"); eye = np.load(run / "frames_eye.npy")
    n = min(len(fr), int(r["steps"]["interest"])); H = fr.shape[1]
    cam = z["cam"]; P = z["p"][:n]; plan = z["plan_p"]
    uv_plan = project(cam, np.vstack([plan, z["tr_p"]]) if has_tr(z) else plan, H); uv_exec = project(cam, P, H)
    tr = has_tr(z); k_tr = int(z["tr_from"]) if tr else n
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(3, 4, width_ratios=[1.6, 1, 1, 1], height_ratios=[1, 1, 0.8])
    axc = fig.add_subplot(gs[:2, 0]); axe = fig.add_subplot(gs[2, 0])
    ax1, ax2, sp, u, a0 = plan_axes(fig, (gs[0, 1], gs[0, 2]), z, r)
    ax3 = fig.add_subplot(gs[0, 3])
    if tr:
        a3, u3 = transport_axes(ax3, z, r); ln3, = ax3.plot([], [], color=GREEN, lw=1.4); dot3, = ax3.plot([], [], "o", color=GREEN, ms=4)
    else:
        ax3.axis("off")
    axs = fig.add_subplot(gs[1, 1:]); axg = fig.add_subplot(gs[2, 1:])
    im = axc.imshow(fr[0]); axc.axis("off")
    axc.plot(uv_plan[:, 0], uv_plan[:, 1], "--", color=ORANGE, lw=1.6)
    ln_exec, = axc.plot([], [], color=GREEN, lw=2.0)
    imE = axe.imshow(eye[0]); axe.axis("off"); axe.set_title("wrist camera", fontsize=8)
    ln1, = ax1.plot([], [], color=GREEN, lw=1.4); ln2, = ax2.plot([], [], color=GREEN, lw=1.4)
    dot1, = ax1.plot([], [], "o", color=GREEN, ms=4); dot2, = ax2.plot([], [], "o", color=GREEN, ms=4)
    ref = z["ref_p"] if "ref_p" in z else np.zeros((0, 3)); spd = _speed(P); spd_plan = _speed(plan)
    if len(ref):                                         # no reference recording: the curve is left out
        axs.plot(_speed(ref), color=BLUE, lw=1.0, alpha=0.7, label=f"reference recording ({len(ref)-1} steps)")
    axs.plot(spd_plan, "--", color=ORANGE, lw=1.0, label="plan (approach)")
    if tr:
        axs.plot(np.arange(len(z["tr_p"])) + k_tr, _speed(z["tr_p"]), "--", color=ORANGE, lw=1.0)
    lnS, = axs.plot([], [], color=GREEN, lw=1.6, label="synthesised")
    axs.set_ylabel("speed (mm/step)", fontsize=7); axs.legend(fontsize=6, loc="upper right"); axs.tick_params(labelsize=6)
    axs.set_xlim(0, max(len(ref), n) + 2)
    gap = z["gap"][:n] * 1000; w = (r["plan"]["grasp"].get("contact_width") or r["plan"]["grasp"]["width"]) * 1000
    axg.axhline(w, color=GREY, ls=":", lw=1, label=f"object width at pad height {w:.0f} mm")
    lnG, = axg.plot([], [], color=VIOLET, lw=1.6, label="finger pad gap")
    axg.set_xlim(0, max(len(ref), n) + 2); axg.set_ylim(0, max(gap.max(), w) * 1.15); axg.set_ylabel("gap (mm)", fontsize=7)
    axg.set_xlabel("step (20 Hz)", fontsize=7); axg.legend(fontsize=6, loc="upper right"); axg.tick_params(labelsize=6)
    for k, lab, col in events(r):
        if k is not None:
            for ax in (axs, axg):
                ax.axvline(k, color=col, lw=0.8, ls="--")
            axg.text(k, axg.get_ylim()[1] * 0.92, lab, fontsize=6, color=col, rotation=90, va="top", ha="right")
    cur = [axs.axvline(0, color="k", lw=0.6), axg.axvline(0, color="k", lw=0.6)]
    title = fig.suptitle("", fontsize=10)
    o = r.get("ours") or {}; b = r.get("reference"); f5 = r.get("five_ratio")
    tail = (f"grasp {'OK' if r.get('grasp_ok') else 'FAILED'}, lift check {'OK' if r.get('lift_ok') else 'FAILED'}, "
            f"collision {'YES' if r['oracle_collided'] else 'none'} (max {r['max_disp_mm']:.2f} mm), replay dev {r['replay_dev_mm']:.3f} mm")
    if f5:
        foot = (f"{'GOAL at step ' + str(r['steps']['done']) if r['success'] else 'FAILED'} (reference {r['reference_steps']})  |  vs reference: steps {f5['n_steps']:.2f}×, path {f5['cartesian_path_length']:.2f}×, "
                f"jerk {f5['avg_cartesian_jerk']:.2f}×, orientation {f5['orientation_path_length']:.2f}×, SPARC {f5['sparc']:.2f}×, geo mean {f5['geo_mean']:.2f}×"
                + (f" (proxy score {r['official']['proxy_score']:.2f})" if (r.get('official') or {}).get('proxy_score') is not None else "") + "  |  "
                f"collision {'YES' if r['oracle_collided'] else 'none'} (max {r['max_disp_mm']:.2f} mm), replay dev {r['replay_dev_mm']:.3f} mm")
    elif b and o:
        foot = (f"to close command: {o['close_step']} steps (reference {b['close_step']}),  path {o['path_m']*1000:.0f} mm (reference {b['path_m']*1000:.0f}),  "
                f"mean jerk {o['mean_jerk']:.2f} (reference {b['mean_jerk']:.2f}) m/s³  |  " + tail)
    else:                                                # no reference recording: absolute numbers only
        m5 = r.get("five") or {}
        foot = (f"{'GOAL at step ' + str((r.get('steps') or {}).get('done')) if r.get('success') else 'FAILED'}  |  "
                + (f"to close command: {o['close_step']} steps, path {o['path_m']*1000:.0f} mm, mean jerk {o['mean_jerk']:.2f} m/s³  |  "
                   if all(o.get(k) is not None for k in ("close_step", "path_m", "mean_jerk")) else "")
                + (f"steps {m5['n_steps']:.0f}, jerk {m5['avg_cartesian_jerk']:.2f}, SPARC {m5['sparc']:.2f}  |  "
                   if all(m5.get(k) is not None for k in ("n_steps", "avg_cartesian_jerk", "sparc")) else "") + tail)
    fig.text(0.01, 0.005, foot, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    ph = z["phase"]
    with iio.get_writer(run / "video.mp4", fps=fps, codec="libx264", quality=7, macro_block_size=8) as wr:
        for k in range(n):
            im.set_data(fr[k]); imE.set_data(eye[min(k, len(eye) - 1)])
            ln_exec.set_data(uv_exec[:k + 1, 0], uv_exec[:k + 1, 1])
            ln1.set_data(P[:k + 1, 0], P[:k + 1, 1]); dot1.set_data([P[k, 0]], [P[k, 1]])
            ka = min(k, k_tr - 1); s_ = (P[:ka + 1, :2] - a0) @ u; ln2.set_data(s_, P[:ka + 1, 2]); dot2.set_data([s_[-1]], [P[ka, 2]])
            if tr and k >= k_tr:
                s3 = (P[k_tr:k + 1, :2] - a3) @ u3; ln3.set_data(s3, P[k_tr:k + 1, 2]); dot3.set_data([s3[-1]], [P[k, 2]])
            lnS.set_data(np.arange(k + 1), spd[:k + 1]); lnG.set_data(np.arange(k + 1), gap[:k + 1])
            for c in cur:
                c.set_xdata([k, k])
            title.set_text(f"{r['episode_id']}{'' if r.get('seed') is None else ' (seed ' + str(r['seed']) + ')'} — {r['target']} → {r.get('dest') or '—'} — step {k}  phase: {ph[k]}{'  (verification lift)' if ph[k] == 'lift' else ''}")
            fig.canvas.draw(); wr.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)


def video_generic(run: Path, fps: int = 20):
    """Analysis video for any primitive or sequence (no grasp-profile panels): agentview with the executed path
    (and the plan when the log has one), wrist camera, speed against the reference recording, finger pad gap, and the
    phase of every step (sequences: '<step>:<phase>')."""
    import imageio.v2 as iio
    z, r = load(run)
    fr = np.load(run / "frames_agentview.npy"); eye = np.load(run / "frames_eye.npy")
    n = min(len(fr), int(r["steps"]["interest"])); H = fr.shape[1]
    cam = z["cam"]; P = z["p"][:n]
    uv_exec = project(cam, P, H)
    plan = z["plan_p"] if "plan_p" in z and len(z["plan_p"]) else None
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.5, 1.4], height_ratios=[1, 1, 0.8])
    axc = fig.add_subplot(gs[:2, 0]); axe = fig.add_subplot(gs[2, 0])
    axs = fig.add_subplot(gs[0, 1]); axg = fig.add_subplot(gs[1, 1]); axp = fig.add_subplot(gs[2, 1])
    im = axc.imshow(fr[0]); axc.axis("off")
    if plan is not None:
        uv_plan = project(cam, plan, H); axc.plot(uv_plan[:, 0], uv_plan[:, 1], "--", color=ORANGE, lw=1.4)
    ln_exec, = axc.plot([], [], color=GREEN, lw=2.0)
    imE = axe.imshow(eye[0]); axe.axis("off"); axe.set_title("wrist camera", fontsize=8)
    ref = z["ref_p"] if "ref_p" in z else np.zeros((0, 3)); spd_ref = _speed(ref) if len(ref) else np.zeros(1); spd = _speed(P)
    xmax = max(len(ref), n) + 2
    if len(ref):                                         # no reference recording: the curve is left out
        axs.plot(spd_ref, color=BLUE, lw=1.0, alpha=0.7, label=f"reference recording ({max(len(ref) - 1, 0)} steps)")
    lnS, = axs.plot([], [], color=GREEN, lw=1.6, label="synthesised")
    axs.set_xlim(0, xmax); axs.set_ylim(0, max(spd_ref.max(), spd.max()) * 1.1 + 1)
    axs.set_ylabel("speed (mm/step)", fontsize=7); axs.legend(fontsize=6, loc="upper right"); axs.tick_params(labelsize=6)
    gap = z["gap"][:n] * 1000
    lnG, = axg.plot([], [], color=VIOLET, lw=1.6, label="finger pad gap")
    axg.set_xlim(0, xmax); axg.set_ylim(min(0, gap.min()) - 2, gap.max() * 1.15 + 1); axg.set_ylabel("gap (mm)", fontsize=7)
    axg.legend(fontsize=6, loc="upper right"); axg.tick_params(labelsize=6)
    ph = [str(x) for x in z["phase"][:n]]
    names = list(dict.fromkeys(ph)); cmap = plt.cm.tab20(np.linspace(0, 1, max(len(names), 2)))
    k0 = 0
    for k in range(1, n + 1):
        if k == n or ph[k] != ph[k0]:
            axp.barh(0, k - k0, left=k0, color=cmap[names.index(ph[k0])], height=0.6)
            if k - k0 >= 6:
                axp.text(k0 + 0.5 * (k - k0), 0, ph[k0].replace("transition", "trans"), fontsize=5.5, ha="center", va="center", rotation=90 if k - k0 < 14 else 0)
            k0 = k
    axp.set_xlim(0, xmax); axp.set_yticks([]); axp.set_xlabel("step (20 Hz)", fontsize=7); axp.tick_params(labelsize=6); axp.set_title("phases", fontsize=7)
    cur = [ax.axvline(0, color="k", lw=0.6) for ax in (axs, axg, axp)]
    title = fig.suptitle("", fontsize=10)
    f5 = r.get("five_ratio")
    lits = r.get("literals") or []
    foot = (f"{'GOAL at step ' + str(r['steps']['done']) if r['success'] else 'not reached'}"
            + (f" (reference {r['reference_steps']})" if r.get("reference_steps") is not None else "") + "  |  "
            + (f"vs reference: steps {f5['n_steps']:.2f}×, path {f5['cartesian_path_length']:.2f}×, jerk {f5['avg_cartesian_jerk']:.2f}×, "
               f"orientation {f5['orientation_path_length']:.2f}×, SPARC {f5['sparc']:.2f}×, geo mean {f5['geo_mean']:.2f}×  |  " if f5 else "")
            + f"collision {'YES' if r['oracle_collided'] else 'none'} (max {r['max_disp_mm']:.2f} mm), replay dev {r['replay_dev_mm']:.3f} mm"
            + (f"  |  literals: " + ", ".join(f"{l[0][0]}({','.join(x.replace('_1', '') for x in l[0][1:])})={'T' if l[1] else 'F'}" for l in lits) if lits else ""))
    fig.text(0.01, 0.005, foot, fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    what = r.get("primitive", "")
    with iio.get_writer(run / "video.mp4", fps=fps, codec="libx264", quality=7, macro_block_size=8) as wr:
        for k in range(n):
            im.set_data(fr[k]); imE.set_data(eye[min(k, len(eye) - 1)])
            ln_exec.set_data(uv_exec[:k + 1, 0], uv_exec[:k + 1, 1])
            lnS.set_data(np.arange(k + 1), spd[:k + 1]); lnG.set_data(np.arange(k + 1), gap[:k + 1])
            for c in cur:
                c.set_xdata([k, k])
            title.set_text(f"{r['episode_id']}{'' if r.get('seed') is None else ' (seed ' + str(r['seed']) + ')'} — {what} — step {k}  phase: {ph[k]}")
            fig.canvas.draw(); wr.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)


def has_reference(run: Path) -> bool:
    """True when the run stores what compare() needs without --against: the reference frames and the reference's approach statistics."""
    run = Path(run)
    return (run / "ref_agentview.npy").exists() and bool(json.loads((run / "result.json").read_text()).get("reference"))


def compare(run: Path, fps: int = 20, against: Path | None = None, labels=("reference recording", "synthesised"), out: str = "compare.mp4"):
    """Side-by-side video. Without `against` the left side is the reference recording of the run, which must exist (has_reference)."""
    import imageio.v2 as iio
    if against is None and not has_reference(run):
        raise ValueError(f"{run}: no reference recording (the run was made without a reference dataset); "
                         f"use --against <other run> for a run-vs-run comparison")
    z, r = load(run)
    A = np.load(run / "ref_agentview.npy") if against is None else np.load(Path(against) / "frames_agentview.npy")
    B = np.load(run / "frames_agentview.npy")
    rA = None if against is None else load(Path(against))[1]
    nB = min(len(B), int(r["steps"]["interest"])); nA = len(A) if rA is None else min(len(A), int(rA["steps"]["interest"])); n = max(nA, nB)
    fig, axs = plt.subplots(1, 2, figsize=(10.24, 5.6), dpi=100)
    ims = [axs[0].imshow(A[0]), axs[1].imshow(B[0])]
    for ax in axs:
        ax.axis("off")
    tA = axs[0].set_title("", fontsize=10, color=BLUE); tB = axs[1].set_title("", fontsize=10, color=GREEN)
    big = 10 ** 9                                        # runs of other primitives have no close step: no "gripper closing" label
    cg = (r["reference"]["close_step"] if rA is None else (rA.get("ours") or {}).get("close_step", big)); co = (r.get("ours") or {}).get("close_step", big)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); sup = fig.suptitle("", fontsize=10)
    with iio.get_writer(run / out, fps=fps, codec="libx264", quality=7, macro_block_size=8) as wr:
        for k in range(n):
            ims[0].set_data(A[min(k, nA - 1)]); ims[1].set_data(B[min(k, nB - 1)])
            tA.set_text(f"{labels[0]}  step {min(k, nA - 1)}" + (("  · goal reached" if k >= nA else "") if rA is not None else ("  · gripper closing" if k >= cg else "")))
            tB.set_text(f"{labels[1]}  step {min(k, nB - 1)}" + ("  · goal reached" if (k >= nB and r.get("success")) else ("  · end" if k >= nB else ("  · gripper closing" if (k >= co and rA is None) else ""))))
            sup.set_text(f"{r['episode_id']} — same scene, same step clock (20 Hz)")
            fig.canvas.draw(); wr.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)


def diversity(runs: list):
    """Executed site paths of the nominal plan and its variation seeds, top view and height vs time."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130, gridspec_kw=dict(width_ratios=[1, 1.4]))
    runs = [Path(x) for x in runs]; z0, r0 = load(runs[0])
    for n_, lo, hi in zip(z0["bodies"], z0["body_lo"], z0["body_hi"]):
        a1.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc=GREY, alpha=0.25, ec="k", lw=0.5))
        a1.text(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), n_.replace("_main", "").replace("_1", ""), fontsize=6, ha="center", va="center")
    rows = []
    for i, d in enumerate(runs):
        z, r = load(Path(d)); n = int(r["steps"]["interest"]); P = z["p"][:n]
        nominal = r.get("seed") is None
        col = BLUE if nominal else plt.cm.Greens(0.45 + 0.1 * (i % 5))
        lab = "nominal" if nominal else f"seed {r['seed']}"
        a1.plot(P[:, 0], P[:, 1], color=col, lw=1.6 if nominal else 1.0, label=lab)
        a2.plot(np.arange(n), P[:, 2], color=col, lw=1.6 if nominal else 1.0, label=f"{lab}: {n} steps")
        rows.append(n)
    a1.set_aspect("equal"); a1.invert_xaxis(); a1.legend(fontsize=6); a1.set_title("executed paths, top view", fontsize=8); a1.tick_params(labelsize=6)
    a2.set_xlabel("step", fontsize=7); a2.set_ylabel("site z (m)", fontsize=7); a2.legend(fontsize=6); a2.tick_params(labelsize=6)
    a2.set_title("height over time", fontsize=8)
    fig.suptitle(f"{r0['episode_id']} — nominal plan and {len(runs) - 1} variations (all reach the goal, no collision): episode length {min(rows)}–{max(rows)} steps", fontsize=9)
    fig.tight_layout(); fig.savefig(Path(runs[0]) / "diversity.png"); plt.close(fig)


def _unrendered(*runs):
    """SystemExit with one line when a run directory holds no camera frames (the videos need them); else nothing."""
    for d in runs:
        if not (Path(d) / "frames_agentview.npy").exists():
            raise SystemExit(f"viz.py: {d} holds no rendered frames (frames_agentview.npy): the videos need a run rendered by "
                             f"scripts/generate.py without --no-render; the runs of make_demos.py and recipe.sh are not rendered")


def main():
    ap = argparse.ArgumentParser(description="Analysis video (video.mp4) and plan figure (plan.png) of a rendered run directory of "
                                             "scripts/generate.py; --compare, --against and --diversity write comparison views.")
    ap.add_argument("runs", nargs="+", help="run directories (<workspace>/runs/<tag>/<episode>)")
    ap.add_argument("--compare", action="store_true", help="also write compare.mp4: the reference recording beside the run (needs a "
                    "run made with a reference dataset)")
    ap.add_argument("--still-only", action="store_true", help="pick primitives: write plan.png only, no video")
    ap.add_argument("--diversity", action="store_true", help="write diversity.png into the first run: the executed paths of all the "
                    "given runs")
    ap.add_argument("--against", default=None, help="side-by-side against another synthesised run instead of the reference")
    ap.add_argument("--labels", nargs=2, default=None, help="with --against: the titles of the two sides (default A B)")
    ap.add_argument("--out", default=None, help="with --against: the file name of the video (default versus.mp4)")
    a = ap.parse_args()
    if a.against:
        try:
            compare(Path(a.runs[0]), against=Path(a.against), labels=tuple(a.labels or ("A", "B")), out=a.out or "versus.mp4")
        except FileNotFoundError:
            _unrendered(a.runs[0], a.against); raise
        print("versus", a.runs[0]); return
    if a.diversity:
        diversity(a.runs); print("diversity", a.runs[0]); return
    for d in a.runs:
        d = Path(d)
        z, r = load(d)
        cmp_ok = a.compare and has_reference(d)
        if a.compare and not cmp_ok:
            print(f"{d}: --compare skipped, the run has no reference recording (made without a reference dataset)")
        try:
            if r.get("primitive") not in ("pick_and_drop", "pick_and_place"):
                video_generic(d)                                     # primitives / sequences without grasp-profile panels
                if cmp_ok:
                    compare(d)
                print("done", d); continue
            still(d)
            if not a.still_only:
                video(d)
                if cmp_ok:
                    compare(d)
        except FileNotFoundError:                                    # no frames: one line instead of a traceback
            _unrendered(d); raise
        print("done", d)


if __name__ == "__main__":
    main()
