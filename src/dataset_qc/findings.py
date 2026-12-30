"""One finding = one (demo, check) flag. Every step reads and writes the same table, so a flag can be followed from the
filter that raised it to the decision taken on it:
  demo_id, check (REGISTRY id), layer, value, limit, detail, verdict (flag | pass | fail | exclude | keep | review), decided_by
(demo_id, check) is the key of a finding: the scan writes at most one row per key, and every check id has one automatic
verdict level (a rule with a fail level and a review level has two ids, e.g. ep.tail_disp_other / ep.tail_disp).
A decision file (demo_id, check, verdict, note, decided_by) overrides the automatic verdicts (`apply_decisions`)."""
from __future__ import annotations

import pandas as pd

COLS = ["demo_id", "check", "layer", "value", "limit", "detail", "verdict", "decided_by"]
VERDICTS = ("flag", "pass", "fail", "exclude", "keep", "review")


def frame(rows) -> pd.DataFrame:
    F = pd.DataFrame(list(rows), columns=COLS) if not isinstance(rows, pd.DataFrame) else rows
    for c in COLS:
        if c not in F: F[c] = ""
    F = F[COLS].astype(object)
    return F.where(F.notna(), "")


ADDS_ROW = ("fail", "exclude")   # the decision verdicts that may stand without a finding (an exclusion decided by eye)


def apply_decisions(F: pd.DataFrame, D: pd.DataFrame) -> pd.DataFrame:
    """decisions override: rows with the same (demo_id, check) take the decision's verdict / decided_by / note (detail;
    decided_by is `review` when the table has no such column). demo_id and check are compared without surrounding white
    space. Of two decisions on the same (demo_id, check) the last one counts. A decision changes the rows of its own check
    id only.

    A decision without a matching row: `fail` / `exclude` (e.g. an exclusion decided by eye, under any check name) is added
    as a row of its own, so `excluded` sees it; any other verdict (keep, review, pass, flag) raises ValueError, because it
    would change nothing while a `fail` it was meant for stays (a misspelt demo or check id). Also raising: a decision whose
    verdict is empty or not one of VERDICTS (an empty cell would otherwise blank a `fail`), and a findings table with two
    rows of one (demo_id, check): a decision could not tell them apart."""
    F = frame(F.copy()); key = ["demo_id", "check"]; D = D.where(D.notna(), "").copy()
    miss = [c for c in key + ["verdict"] if c not in D.columns]
    if miss: raise ValueError("decision table without the column(s) " + ", ".join(miss))
    for c in key:
        D[c] = D[c].astype(str).str.strip(); F[c] = F[c].astype(str).str.strip()
    bad = D[~D.verdict.astype(str).isin(VERDICTS)]
    if len(bad):
        raise ValueError("decision(s) with a verdict that is empty or not one of " + " | ".join(VERDICTS) + ": "
                         + "; ".join(f"{r.demo_id} {r.check} {r.verdict!r}" for r in bad.head(5).itertuples()))
    dup = F[F.duplicated(key, keep=False)]
    if len(dup):
        raise ValueError("findings with more than one row per (demo_id, check): " + "; ".join(sorted({f"{r.demo_id} {r.check}" for r in dup.itertuples()})[:5]))
    D = D.drop_duplicates(key, keep="last").set_index(key)
    k = F.set_index(key).index.isin(D.index)
    idx = F.loc[k].set_index(key).index
    F.loc[k, "verdict"] = D.loc[idx, "verdict"].values
    F.loc[k, "decided_by"] = D.loc[idx, "decided_by"].values if "decided_by" in D else "review"
    if "note" in D: F.loc[k, "detail"] = D.loc[idx, "note"].values
    new = D.loc[D.index.difference(F.set_index(key).index, sort=False)].reset_index()
    lost = new[~new.verdict.isin(ADDS_ROW)]
    if len(lost):
        raise ValueError("decision(s) that match no finding (only fail / exclude may stand without one; check the demo and check ids): "
                         + "; ".join(f"{r.demo_id} {r.check} {r.verdict}" for r in lost.head(5).itertuples()))
    if len(new):
        if "note" in new: new["detail"] = new["note"]
        if "decided_by" not in new: new["decided_by"] = "review"
        F = pd.concat([F, frame(new.reindex(columns=COLS, fill_value=""))], ignore_index=True)
    return F


def excluded(F: pd.DataFrame) -> set:
    return set(F[F.verdict.isin(["fail", "exclude"])].demo_id)
