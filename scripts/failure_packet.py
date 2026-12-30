"""Build failure packets (runtime/failure_packet.py) from failed run directories. Read-only: no environment is built.

    docker/run_sim.sh python scripts/failure_packet.py --runs /work/<demos out>/runs/<episode> ... --out /work/<dir>/failure_packet
    docker/run_sim.sh python scripts/failure_packet.py --record /work/<demos out>/records/<name>.jsonl --episode <episode> --out /work/<dir>/failure_packet

--runs takes run directories (result.json, log.npz, frames when rendered); for scripts/make_demos.py the attempt record
decides whether a run failed. --record builds a packet without frames for a failed attempt that left no run directory
(`timeout`). Packet ids and contents: docs/failure_feedback.md, "The packet".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402  (src/ and vendor/ on sys.path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=_repo.path_note())
    ap.add_argument("--runs", nargs="*", default=[], help="run directories of failed attempts (<demos out>/runs/<episode>, or "
                    "<workspace>/runs/<tag>/<episode> of generate.py): one packet each")
    ap.add_argument("--out", required=True, help="directory the packets are written to (one sub-directory per packet id)")
    ap.add_argument("--inits", default=os.environ.get("LG_INITS"), help="directory of sampled initial states (scripts/sample_inits.py "
                    "layout), used to name the initial-state file of a sampled scene (default: $LG_INITS)")
    ap.add_argument("--label", nargs="*", default=[], help="<run dir name>=<entry label> (e.g. RU-T-0001-0000=first)")
    ap.add_argument("--record", default=None, help="a records/*.jsonl file: a packet.json for every failed attempt that left no run directory")
    ap.add_argument("--episode", nargs="*", default=None, help="with --record: the episode ids to take (default: every failed attempt without a run directory)")
    a = ap.parse_args(argv)
    if not a.runs and not a.record:
        ap.error("give --runs RUN_DIR ... and / or --record RECORDS.jsonl")
    from libero_generator.runtime import failure_packet as FP
    _repo.warn_outside_container("failure_packet.py")
    labels = dict(kv.split("=", 1) for kv in a.label)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); skipped = 0; errors = 0
    for rd in a.runs:
        rd = Path(rd)
        try:
            d = FP.build_packet(rd, out, label=labels.get(rd.name), inits=a.inits)
        except FileExistsError as e:                     # the packet id belongs to another run directory: nothing is overwritten
            print(f"error {rd}: {e}", file=sys.stderr, flush=True); errors += 1; continue
        except json.JSONDecodeError as e:                # a damaged result.json is not "not a failed run"
            print(f"error {rd}: no packet (result.json is not JSON: {e})", file=sys.stderr, flush=True); errors += 1; continue
        except FileNotFoundError:                        # no result.json: not a run directory
            print(f"skip {rd}: no result.json, not a run directory", file=sys.stderr, flush=True); skipped += 1; continue
        except (ValueError, NotADirectoryError) as e:    # an accepted run, or not a directory: no packet, go on
            print(f"skip {rd}: {e}", file=sys.stderr, flush=True); skipped += 1; continue
        except Exception as e:  # noqa: BLE001  (a damaged run directory must not end the batch)
            print(f"error {rd}: no packet ({type(e).__name__}: {e})", file=sys.stderr, flush=True); errors += 1; continue
        p = json.loads((d / "packet.json").read_text())
        print(f"{d}  {p['bytes']} B  fail={p['failing_step']['rule']} step={p['failing_step']['index']} frames={p['frames_source'].split(':')[0]}")
    made = 0; missing = []
    if a.record:
        last = {}                                        # an attempt made again has several records: the last one counts
        for line in Path(a.record).read_text().splitlines():
            try:
                rec = json.loads(line) if line.strip() else {}
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("kind", "attempt") == "attempt" and rec.get("episode_id"):
                last[rec["episode_id"]] = rec
        failed = {e: rec for e, rec in last.items() if not rec.get("accepted")}
        missing = [e for e in (a.episode or []) if e not in failed]
        for e in missing:
            print(f"error {a.record}: no failed attempt {e}" + (" (its last record is accepted)" if e in last else ""), file=sys.stderr, flush=True)
        for eid, rec in failed.items():
            if a.episode and eid not in a.episode:
                continue
            rd = rec.get("run_dir")
            if rd and (Path(rd) / "result.json").is_file():   # the run was written: its packet comes from the run directory
                print(f"skip {eid}: it has the run directory {rd}; build its packet with --runs", file=sys.stderr, flush=True); continue
            d = FP.build_from_record(rec, out); made += 1
            print(f"{d}  record-only (reason {rec.get('reason')})")
    if errors:
        print(f"{errors} run director{'y' if errors == 1 else 'ies'} gave no packet because of an error (lines starting with `error` above)",
              file=sys.stderr, flush=True)
    return 1 if (errors or missing or (skipped and skipped == len(a.runs) and not made)) else 0


if __name__ == "__main__":
    sys.exit(main())
