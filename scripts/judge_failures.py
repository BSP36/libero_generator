"""Failure judge, batch side. The judge itself is a coding agent or a person, not a call made by this script: `prepare`
writes one JUDGE_PROMPT.md per packet and an index, the judge writes verdict.json beside each prompt, `collect` validates
the verdicts, appends them to judge_log.jsonl and prints the table.

    docker/run_sim.sh python scripts/judge_failures.py prepare --packets /work/<dir>/failure_packet --out /work/<dir>/judge
    docker/run_sim.sh python scripts/judge_failures.py collect --out /work/<dir>/judge [--truth truth.json] [--judge <name>]

--truth takes {"<packet id or label>": "<class>"} and adds the agreement and the confusion matrix. The stored paths are
container paths; the prompts start with the mapping to host paths (docs/failure_feedback.md, "The judge").
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402  (src/ and vendor/ on sys.path)


def prepare(packets: Path, out: Path) -> list[Path]:
    from libero_generator.runtime.failure_judge import render_prompt
    out.mkdir(parents=True, exist_ok=True); rows = []
    for pd in sorted(p.parent for p in packets.glob("*/packet.json")):
        od = out / pd.name; od.mkdir(parents=True, exist_ok=True)
        note = (_repo.path_note() + "\n\n") if _repo.in_container() else ""
        (od / "JUDGE_PROMPT.md").write_text(note + render_prompt(pd, od / "verdict.json"))
        pk = json.loads((pd / "packet.json").read_text())
        rows.append(dict(packet=pd.name, label=pk.get("label"), task_id=pk.get("task_id"), packet_dir=str(pd.resolve()),
                         prompt=str((od / "JUDGE_PROMPT.md").resolve()), verdict=str((od / "verdict.json").resolve())))
    (out / "judge_index.json").write_text(json.dumps(rows, indent=1))
    L = ["# Failure judge index", "", "For each row: read the prompt file and follow it; it names the packet files and the verdict path.", ""]
    if _repo.in_container():
        L += [_repo.path_note(), ""]
    host = {r["packet"]: (_repo.host_path(r["prompt"]), _repo.host_path(r["verdict"])) for r in rows}
    if rows and all(h[0] and h[1] for h in host.values()):   # the host directories are known: list the paths a host judge uses
        L += ["| packet | label | task | prompt (host) | verdict (host) |", "|---|---|---|---|---|"]
        L += [f"| {r['packet']} | {r['label'] or ''} | {r['task_id'] or ''} | `{host[r['packet']][0]}` | `{host[r['packet']][1]}` |" for r in rows]
        L += [""]
    L += ["| packet | label | task | prompt | verdict |", "|---|---|---|---|---|"]
    L += [f"| {r['packet']} | {r['label'] or ''} | {r['task_id'] or ''} | `{r['prompt']}` | `{r['verdict']}` |" for r in rows]
    (out / "JUDGE_INDEX.md").write_text("\n".join(L) + "\n")
    return [Path(r["prompt"]) for r in rows]


def collect(out: Path, truth: dict | None = None, judge: str | None = None, log=True) -> list[dict]:
    from libero_generator.runtime.failure_judge import BRIEF_VERSION, read_verdict
    idx = {r["packet"]: r for r in json.loads((out / "judge_index.json").read_text())} if (out / "judge_index.json").exists() else {}
    rows = []
    for vp in sorted(out.glob("*/verdict.json")):
        pid = vp.parent.name; meta = idx.get(pid, {})
        v, err = read_verdict(vp)                        # never raises: one bad verdict is one invalid row
        if not isinstance(v, dict):                      # valid JSON that is not an object ([], "A", null)
            v = {}
        t = None
        if truth:
            t = truth.get(pid) or truth.get(meta.get("label") or "")
        rows.append(dict(packet=pid, label=meta.get("label"), task_id=meta.get("task_id"), verdict=v, valid=not err, errors=err,
                         truth=t, agree=(None if t is None else v.get("class") == t), judge=judge, brief=BRIEF_VERSION,
                         collected_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")))
    if log and rows:
        with open(out / "judge_log.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def table(rows: list[dict]) -> str:
    L = ["| packet | label | task | class | remedy | conf | truth | agree |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r["verdict"]
        L.append(f"| {r['packet']} | {r['label'] or ''} | {r['task_id'] or ''} | {v.get('class', '?')} | {v.get('remedy', '?')} | "
                 f"{v.get('confidence', '')} | {r['truth'] or ''} | {'' if r['agree'] is None else ('yes' if r['agree'] else 'NO')}"
                 + ("" if r["valid"] else f" (invalid: {'; '.join(r['errors'])})") + " |")
    scored = [r for r in rows if r["agree"] is not None]
    if scored:
        L.append(f"\nagreement {sum(r['agree'] for r in scored)} / {len(scored)} = {sum(r['agree'] for r in scored) / len(scored):.2f}")
        L.append("\n" + confusion(scored))
    return "\n".join(L)


def confusion(rows: list[dict]) -> str:
    """Confusion matrix of the scored rows (rows = truth class, columns = judge class) as a markdown table."""
    cls = "ABCDE"
    n = {(t, j): 0 for t in cls for j in cls + "?"}
    for r in rows:
        j = str(r["verdict"].get("class") or "?"); n[(r["truth"], j if j in cls else "?")] = n.get((r["truth"], j if j in cls else "?"), 0) + 1
    cols = [c for c in cls + "?" if any(n[(t, c)] for t in cls)] or list(cls)
    L = ["| truth \\ judge | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {t} | " + " | ".join(str(n[(t, c)]) for c in cols) + " |" for t in cls if any(n[(t, c)] for c in cls + "?")]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Failure judge, batch side: `prepare` writes one prompt per packet, `collect` validates "
                                 "the verdicts written beside them.", epilog=_repo.path_note())
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare"); p1.add_argument("--packets", required=True); p1.add_argument("--out", required=True)
    p2 = sub.add_parser("collect"); p2.add_argument("--out", required=True); p2.add_argument("--truth", default=None)
    p2.add_argument("--judge", default=None, help="who judged (free text, e.g. the agent's name), stored in judge_log.jsonl")
    p2.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        _repo.warn_outside_container("judge_failures.py")
        if not any(Path(a.packets).glob("*/packet.json")):   # before anything is written: an empty index would look like a finished step
            print(f"{a.packets}: no packet found (no */packet.json; is this the --out of failure_packet.py?)", file=sys.stderr, flush=True)
            return 1
        for p in prepare(Path(a.packets), Path(a.out)):
            print(p)
        return 0
    truth = json.loads(Path(a.truth).read_text()) if a.truth else None
    rows = collect(Path(a.out), truth, a.judge, log=not a.no_log)
    if not rows:
        print(f"{a.out}: no verdict found (no */verdict.json; is this the --out of `prepare`, and has the judge written its verdicts?)",
              file=sys.stderr, flush=True)
        return 1
    print(table(rows))
    bad = [r["packet"] for r in rows if not r["valid"]]
    if bad:
        print(f"{len(bad)} of {len(rows)} verdict(s) invalid: {', '.join(bad)}", file=sys.stderr, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
