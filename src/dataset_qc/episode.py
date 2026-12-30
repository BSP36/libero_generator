"""Episode checks: pure functions on the arrays of one episode (the keys of a make_demos npz, or the same columns of any
other export). No simulator and no file access here.

Conventions: state (T, 8) = eef pos (3) + axis-angle (3) + finger qpos (2); eef_quat (T, 4) x,y,z,w; action (T, 7) with the
gripper command in column 6 (+1 close, -1 open, 0 hold); object_pos (T, N, 3).
Frame t = the observation before action t; step t = the effect of action t (frame t -> frame t + 1). done = the first
step count d at which the oracle reports the goal; step t is before done when t < d (`before_done`)."""
from __future__ import annotations

import numpy as np

STILL_MM, STILL_DEG = 1.0, 0.5      # still step: grip site moves < 1 mm AND the EEF turns < 0.5 deg
STILL_RUN = 10                      # a still run >= 10 steps fills a whole 10-step action chunk of a policy
STICK_MM, STICK_WIN, STICK_FINGER = 8.0, 30, 0.03
FALL_MM = 20.0                      # no target may fall more than 2 cm after done
AIR_MAXLEN, AIR_MOVE_MM = 8, 5.0    # air close: a close <= 8 steps that moves nothing >= 5 mm and is reopened
QUAT_NORM_TOL = 1e-3                # a quaternion whose norm differs from 1 by more than this is not a rotation


def bad_values(state, eef_quat, action, object_pos, object_quat=None, tol=QUAT_NORM_TOL):
    """Values no rule can judge: non-finite entries (NaN, inf) of the motion arrays, and quaternions that are not
    unit. Returns (number of bad frames, ['array: what', ...]); (0, []) = clean."""
    n = 0; out = []
    X = dict(state=state, eef_quat=eef_quat, action=action, object_pos=object_pos)
    if object_quat is not None: X["object_quat"] = object_quat
    for k, x in X.items():
        x = np.asarray(x, np.float64); bad = ~np.isfinite(x).reshape(len(x), -1).all(1)
        if bad.any():
            n += int(bad.sum()); out.append(f"{k}: non-finite values in {int(bad.sum())} of {len(x)} frames (first frame {int(np.argmax(bad))})")
        elif k.endswith("quat") and x.size:
            nr = np.linalg.norm(x, axis=-1).reshape(len(x), -1); bad = (np.abs(nr - 1) > tol).any(1)
            if bad.any():
                n += int(bad.sum()); f = int(np.argmax(bad)); w = nr[f][int(np.argmax(np.abs(nr[f] - 1)))]
                out.append(f"{k}: quaternion norm not 1 in {int(bad.sum())} of {len(x)} frames (first frame {f}, norm {w:.4g})")
    return n, out


def turn_deg(q):
    """per-step EEF rotation (deg) from quaternions (sign-invariant)"""
    q = np.asarray(q, np.float64)
    return 2 * np.degrees(np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1)))


def still_mask(pos, quat=None, mm=STILL_MM, deg=STILL_DEG):
    """(T-1,) bool: step t -> t+1 is still. quat None = position only (a turn in place then counts as still)."""
    v = np.linalg.norm(np.diff(np.asarray(pos, np.float64)[:, :3], axis=0), axis=1) * 1000 < mm
    return v & (turn_deg(quat) < deg) if quat is not None else v


def runs(mask):
    """lengths of the consecutive True runs"""
    out, c = [], 0
    for x in mask:
        if x: c += 1
        elif c: out.append(c); c = 0
    if c: out.append(c)
    return out


def max_run(mask):
    return max(runs(mask), default=0)


def lead_wait(action, eps=1e-3):
    """leading steps whose arm command is ~0 (lead_wait_k; an episode with >= 2 is flagged)"""
    A = np.asarray(action); k = 0
    while k < len(A) and np.abs(A[k, :6]).max() < eps: k += 1
    return k


def before_done(mask, done):
    """the part of a per-step mask that lies before done: steps t < done (module docstring). For an episode cut at done this is
    the whole mask (its last step, done - 1, is not observed and has no entry)."""
    return mask[:max(int(done), 0)]


def still_report(state, quat, done, action=None):
    """the still columns of one episode: max observed still run before done (a run that goes on after done counts with its
    steps before done) / in the whole episode, number of runs >= 10 before done, lead wait"""
    m = still_mask(state, quat); pre = before_done(m, done)
    return dict(still2_max_done=max_run(pre), still2_max_all=max_run(m),
                n_still2_10_done=sum(r >= STILL_RUN for r in runs(pre)),
                lead_wait_k=lead_wait(action) if action is not None else None)


def run_spans(mask):
    """[(start, end)] of the consecutive True runs (end exclusive)"""
    out, a = [], None
    for t, x in enumerate(mask):
        if x and a is None: a = t
        elif not x and a is not None: out.append((a, t)); a = None
    if a is not None: out.append((a, len(mask)))
    return out


def still_tail(state, quat, done, open_end=False):
    """The still runs that `still_report` does not judge: a run with fewer than STILL_RUN observed steps before done
    that has a step from done on or, with open_end, the unobserved last step.

    Returns the longest still run of the whole episode (max_all, observed steps) and the longest run reported here:
    its span (start, end; None when there is none), its length, the numbers of its steps before done and from done
    on (before + after = length), and unseen = 1 when the run includes the unobserved last step.

    open_end: T frames show T - 1 steps; the step of the last action is not observed. With open_end = True that
    step is counted as still when the last observed step is still."""
    m = still_mask(state, quat); b = max(int(done), 0); n = len(m); best = None
    for a, e in run_spans(m):
        seen_before = max(min(e, b) - a, 0)
        if seen_before >= STILL_RUN: continue                      # the run of ep.still_v2
        unseen = int(bool(open_end) and e == n)
        end = e + unseen; after = max(end - max(a, b), 0)
        if not (after or unseen): continue                         # entirely before done, observed, under the limit
        if best is None or end - a > best["length"]:
            best = dict(span=(a, end), length=end - a, before=end - a - after, after=after, unseen=unseen)
    return dict(max_all=max_run(m), **(best or dict(span=None, length=0, before=0, after=0, unseen=0)))


def gripper_stick(action, state, object_pos, names, mm=STICK_MM, win=STICK_WIN, finger=STICK_FINGER):
    """after an open command an object rises > 8 mm with the hand within 30 steps while the fingers are open (> 30 mm):
    it sticks to the fingers. An open command is a command < 0 whose last non-zero predecessor is a close (> 0): a hold (0)
    between the close and the open does not hide the release. Returns ['name+NNmm@t', ...]."""
    A = np.asarray(action); st = np.asarray(state); O = np.asarray(object_pos); g = A[:, 6]; out = []; opens = []; last = 0.0
    for t in range(len(g)):
        if g[t] < 0 and last > 0: opens.append(t)
        if g[t] != 0: last = g[t]
    for r0 in opens:
        e = min(r0 + win, len(A)); dzh = st[r0:e, 2] - st[r0, 2]
        for i, n in enumerate(names):
            dzo = O[r0:e, i, 2] - O[r0, i, 2]; j = int(np.argmax(dzo))
            if dzo[j] > mm / 1000 and dzh[j] > mm / 1000 and st[r0 + j, 6] > finger: out.append(f"{n}+{dzo[j] * 1000:.0f}mm@{r0}")
    return out


def fall_after(object_pos, names, targets, d, end=None):
    """largest drop (mm) of a target below its height at done over frames [d, end): a visible fall after done"""
    O = np.asarray(object_pos); end = len(O) if end is None else end
    if end <= d: return 0.0
    return max([float(O[d, i, 2] - O[d:end, i, 2].min()) * 1000 for i, n in enumerate(names) if n in set(targets)], default=0.0)


def displacement(object_pos, names, targets, start, end=None):
    """(target max, other max) L1 displacement in mm of the objects over frames [start, end) vs frame start"""
    O = np.asarray(object_pos); end = len(O) if end is None else end; tg = set(targets)
    D = {n: float(np.abs(O[start:end, i] - O[start, i]).sum(-1).max() * 1000) for i, n in enumerate(names)} if end > start else {}
    return max([v for k, v in D.items() if k in tg], default=0.0), max([v for k, v in D.items() if k not in tg], default=0.0)


def close_phases(cmd, object_pos):
    """[(start, end, moved_mm)] of every close phase (cmd > 0)"""
    c = np.asarray(cmd); O = np.asarray(object_pos); out = []; t = 0; n = len(c)
    while t < n:
        if c[t] > 0:
            u = t
            while u < n and c[u] > 0: u += 1
            mv = np.abs(O[t:min(u + 1, n)] - O[t]).sum(-1)                       # an episode without movable objects moves none
            out.append((t, u, float(mv.max() * 1000) if mv.size else 0.0)); t = u
        else: t += 1
    return out


def air_closes(cmd, object_pos, maxlen=AIR_MAXLEN, move=AIR_MOVE_MM):
    """close phases <= maxlen steps that move no object >= move mm and are followed by an open command (a clack). A close held
    (0) into the next close is a finger pre-shape, not a clack. A clack can have a purpose: closing briefly before a book goes
    into a caddy compartment narrows the fingers, so such a flag is reviewed, not failed."""
    c = np.asarray(cmd); out = []
    for a, b, mv in close_phases(c, object_pos):
        nz = c[b:][c[b:] != 0]
        if mv < move and b - a <= maxlen and b < len(c) and len(nz) and nz[0] < 0: out.append((a, b))
    return out


def front_blank(front0):
    """beige-wall fraction of the upper image of front frame 0 (stored rotated 180 deg); > 0.95 = the camera sees only the wall"""
    f0 = np.asarray(front0)[::-1, ::-1].astype(np.float32); f0 = f0[:f0.shape[0] * 3 // 4]; R, G, B = f0[..., 0], f0[..., 1], f0[..., 2]
    return float(((R > 150) & (R < 215) & (R - B > 10) & (R - B < 45) & (np.abs(R - G) < 20)).mean())


def sky_fraction(front0):
    """(top, bottom) blue fraction (B > R + 10 and B > 150) of the two halves of front frame 0 AS STORED;
    top > 0.3 = broken view (sky / floor only). Misses flipped images and some broken scenes: a cheap flag, not a proof."""
    a = np.asarray(front0).astype(int); h = a.shape[0] // 2
    frac = lambda x: float(((x[..., 2] > x[..., 0] + 10) & (x[..., 2] > 150)).mean())
    return frac(a[:h]), frac(a[h:])


def psnr(a, b):
    """per-frame PSNR (dB) of two uint8 stacks of the same length (identical frames = 99)"""
    e = ((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2).reshape(len(a), -1).mean(1)
    return np.where(e > 0, 10 * np.log10(255.0 ** 2 / np.maximum(e, 1e-12)), 99.0)


def max_jump(frames):
    """max over t of mean |frame[t+1] - frame[t]| (a broken render segment is a jump that a clean render does not have)"""
    X = np.asarray(frames)
    return float(np.abs(np.diff(X.astype(np.float32), axis=0)).mean(tuple(range(1, X.ndim))).max()) if len(X) > 1 else 0.0
