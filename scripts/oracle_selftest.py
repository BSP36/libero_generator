"""Golden self-test of the vendored acceptance oracle and per-platform freeze.

  python scripts/oracle_selftest.py            # check only
  python scripts/oracle_selftest.py --freeze   # only if the check passes: write ops/oracle/frozen.<platform_key>.json

Runs the seven golden episodes (LIBERO demonstration actions) through the oracle, checks that a pinned and a saved fixture
draw reproduce the episode, and compares the result with ops/oracle/golden.json. The self-test always runs with the golden
record's step budget and the default seed and control rate; --freeze is refused when LG_MAX_STEPS differs (ops/oracle/README.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from libero_cleaner.oracle import ORACLE_VERSION, EpisodeOracle, fingerprint, frozen_record, load_fixture_poses, save_fixture_poses  # noqa: E402
from libero_cleaner.oracle import episode_oracle  # noqa: E402

GOLDEN_EPISODES = [("libero_spatial", "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate", ["demo_0", "demo_1"]),
                   ("libero_goal", "put_the_bowl_on_the_stove", ["demo_0", "demo_3"]),
                   ("libero_10", "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate", ["demo_0"]),
                   ("libero_90", "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet", ["demo_0", "demo_5"])]


def golden_budget(golden: dict, freeze: bool) -> int:
    """The episode step budget the golden record was made with (the self-test's oracles are built with it). When the budget
    of this process (LG_MAX_STEPS) differs: a note for a check, a refusal (SystemExit, status 2) for --freeze."""
    want = int(golden.get("max_steps", episode_oracle.DEFAULT_MAX_STEPS)); live = int(episode_oracle.MAX_STEPS)
    if live != want:
        msg = (f"the episode step budget of this call is {live} (LG_MAX_STEPS), the golden record was made with {want}")
        if freeze:
            print(f"refused: {msg}; --freeze writes a platform record only with the golden record's budget: unset LG_MAX_STEPS "
                  f"(or set it to {want}) and run again. Nothing was run or written.", file=sys.stderr, flush=True)
            raise SystemExit(2)
        print(f"note: {msg}; the self-test runs with {want}, so a difference below is not caused by LG_MAX_STEPS", flush=True)
    return want


def main(argv=None):
    ap = argparse.ArgumentParser(description="Golden self-test of the vendored acceptance oracle, and with --freeze the oracle "
                                             "record of this platform.")
    ap.add_argument("--libero", default=os.environ.get("LG_LIBERO_HDF5") or "/work/datasets/libero", help="directory of the LIBERO "
                    "demonstration files (HDF5) of the golden episodes, <suite>/<task>_demo.hdf5 (default: LG_LIBERO_HDF5, else "
                    "/work/datasets/libero)")
    ap.add_argument("--freeze", action="store_true", help="only if the check passes: write ops/oracle/frozen.<platform_key>.json")
    ap.add_argument("--golden", default=str(ROOT / "ops/oracle/golden.json"), help="the reference record (default ops/oracle/golden.json)")
    args = ap.parse_args(argv)
    g = json.loads(Path(args.golden).read_text())
    budget = golden_budget(g, args.freeze)               # before anything is built
    fp = fingerprint(); key = episode_oracle.platform_key()
    print(f"oracle {ORACLE_VERSION} fingerprint {fp[:16]} platform {key} step budget {budget}", flush=True)
    rows = []
    for suite, task, demos in GOLDEN_EPISODES:
        try:
            with h5py.File(f"{args.libero}/{suite}/{task}_demo.hdf5", "r") as f:
                eps = [(d, np.asarray(f["data"][d].attrs["init_state"], np.float64), f["data"][d]["actions"][()].astype(np.float32)) for d in demos]
        except OSError as e:
            print(f"refused: the LIBERO demonstration file {suite}/{task}_demo.hdf5 cannot be read under {args.libero} "
                  f"({type(e).__name__}: {str(e)[:120]}). Where the files come from: docs/troubleshooting.md, 'Another platform'.",
                  file=sys.stderr, flush=True)
            raise SystemExit(2) from None
        o = EpisodeOracle(suite, task, max_steps=budget, seed=episode_oracle.DEFAULT_ENV_SEED, control_freq=episode_oracle.DEFAULT_CONTROL_FREQ)
        try:
            for i, (d, init, acts) in enumerate(eps):
                a = o.run(acts, init, episode_id=i)                              # the next fixture draw of this environment
                o.n_episodes -= 1
                b = o.run(acts, init, episode_id=i, fixture_poses=a["fixture_poses"])   # the same draw, pinned
                same = (a["success"] == b["success"] and a["collided"] == b["collided"] and a["total_steps"] == b["total_steps"]
                        and np.array_equal(a["ee_positions"], b["ee_positions"]))
                if i == len(eps) - 1:                                            # the saved draw file reproduces the episode
                    fxp = Path(tempfile.mkdtemp()) / "fx.npz"; save_fixture_poses(fxp, b["fixture_poses"])
                    c = o.run(acts, init, episode_id=i, fixture_poses=load_fixture_poses(fxp))
                    same = same and c["success"] == b["success"] and c["total_steps"] == b["total_steps"] and np.array_equal(c["ee_positions"], b["ee_positions"])
                rows.append(dict(suite=suite, task=task, demo=d, success=b["success"], collided=b["collided"], total_steps=b["total_steps"],
                                 max_disp_mm=round(b["max_disp_m"] * 1000, 4), ee_end=[round(float(x), 6) for x in b["ee_positions"][-1]],
                                 reproduced=bool(same)))
                print(rows[-1], flush=True)
        finally:
            o.close()
    agree = all(r["reproduced"] for r in rows)
    diffs = [(a["task"][:40], a["demo"], (a["success"], a["collided"], a["total_steps"], a["ee_end"]), (b["success"], b["collided"], b["total_steps"], b["ee_end"]))
             for a, b in zip(g["episodes"], rows) if (a["success"], a["collided"], a["total_steps"], a["ee_end"]) != (b["success"], b["collided"], b["total_steps"], b["ee_end"])]
    golden_ok = agree and not diffs and len(rows) == len(g["episodes"])
    rec = frozen_record()
    print(f"saved draws reproduce: {agree} | golden match ({Path(args.golden).name}): {not diffs} "
          f"| frozen record {episode_oracle.FROZEN_FILE.name}: {(rec or {}).get('fingerprint', '')[:12]} vs live {fp[:12]}", flush=True)
    for d in diffs:
        print("  differs:", d)
    if not golden_ok:
        raise SystemExit("ORACLE SELF-TEST FAILED (nothing frozen)")
    if args.freeze:
        out = episode_oracle.FROZEN_FILE_PLATFORM
        out.write_text(json.dumps(dict(version=ORACLE_VERSION, fingerprint=fp, platform=key), indent=1) + "\n")
        print("frozen:", ORACLE_VERSION, fp[:16], "->", out.relative_to(ROOT))
    elif not rec or rec.get("fingerprint") != fp:
        raise SystemExit(f"golden OK but the live fingerprint is not frozen for this platform ({episode_oracle.FROZEN_FILE.name}); run with --freeze")
    print("oracle self-test OK")


if __name__ == "__main__":
    from libero_generator.runtime.quiet import quiet
    quiet()                                    # third-party console output -> <workspace>/logs/third_party.log (LG_VERBOSE=1: terminal)
    main()
