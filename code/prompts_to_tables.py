"""Turn the released legal prompts into two tables: one row per matter and one row per time entry on days 0-30.

Usage:  python code/prompts_to_tables.py [--data data]
Needs pandas. Reads data/legal/test_prompts.jsonl; writes data/legal/test_matters.csv and data/legal/test_entries_day0_30.csv.

The tables are parsed from the state-C prompts, which contain everything shown in states A-B as well. They hold exactly the
information the models saw, in table form, and nothing more:
- test_matters.csv: the opening information (area of law, detail, practice group, fee arrangement, currency, masked description).
  The prompts' day 0-30 summary lines (entries, hours, active days, last entry day, distinct timekeepers) are derived values: they are
  used to check the parsed entries but not written.
- test_entries_day0_30.csv: the time entries on days 0-30 shown in the prompt, in day order (day, timekeeper title, hours as shown,
  task, narrative). Only data variables are kept. Prompts list at most 120 entries (14 matters have more; the others are only counted
  in the prompts' summary lines) and cap the narrative block at 6,000 characters (50 matters; a narrative cut by the cap is empty here).
Every parsed line is written back in the prompt's format and must equal the prompt line exactly, so nothing is lost or invented.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [("area_of_law", "Area of law"), ("area_of_law_detail", "Area of law (detail)"), ("practice_group", "Practice group"),
          ("fee_arrangement", "Fee arrangement"), ("billing_currency", "Billing currency"),
          ("description", "Matter description (some words are masked as [MASK])")]
RE_SUM = re.compile(r"^Time recorded on days 0-30: (\d+) entries, ([\d.]+) hours in total, on (\d+) distinct days; last entry on day (\d+)\.$")
RE_TK = re.compile(r"^Distinct timekeepers recording time on days 0-30: (\d+)\.$")
RE_ENTRY = re.compile(r"^- Day (\d+): (.*), ([\d.]+) h, task (.*)$")
RE_NARR = re.compile(r"^- Day (\d+):(?: (.*))?$")
RE_OMIT = re.compile(r"^- \((\d+) later narratives omitted for length\)$")
RE_NOTLISTED = re.compile(r"^- \((\d+) later entries not listed; their hours are included in the totals above\)$")


def parse(item_id: str, text: str) -> tuple[dict, list[dict]]:
    L = text.splitlines()
    m = {"item_id": item_id}
    i = L.index("Matter at opening:") + 1
    for col, lab in FIELDS:
        pre = f"- {lab}: "
        assert L[i].startswith(pre), (item_id, L[i][:40])
        m[col] = L[i][len(pre):]
        assert f"{pre}{m[col]}" == L[i]
        i += 1
    s = next(RE_SUM.match(l) for l in L if RE_SUM.match(l))
    m |= {"n_entries": int(s[1]), "hours_total": float(s[2]), "active_days": int(s[3]), "last_entry_day": int(s[4])}
    tk = next(RE_TK.match(l) for l in L if RE_TK.match(l))
    m["n_timekeepers"] = int(tk[1])
    e0 = L.index("Time entries on days 0-30 (day, timekeeper title, hours, task):") + 1
    ents, not_listed = [], 0
    for l in L[e0:]:
        r = RE_ENTRY.match(l)
        if not r:
            if RE_NOTLISTED.match(l):
                not_listed = int(RE_NOTLISTED.match(l)[1])
            break
        e = {"item_id": item_id, "entry": len(ents) + 1, "day": int(r[1]), "timekeeper_title": r[2], "hours_text": r[3], "task": r[4]}
        assert f"- Day {e['day']}: {e['timekeeper_title']}, {e['hours_text']} h, task {e['task']}" == l
        ents.append(e)
    n0 = next(k for k, l in enumerate(L) if l.startswith("Narratives of the time entries on days 0-30")) + 1
    narr, omitted = [], 0
    for l in L[n0:]:
        if not l.strip():
            break
        if RE_OMIT.match(l):
            omitted = int(RE_OMIT.match(l)[1])
            continue
        r = RE_NARR.match(l)
        assert r, (item_id, l[:30])
        narr.append((int(r[1]), r[2] or ""))
        assert f"- Day {narr[-1][0]}: {narr[-1][1]}".rstrip() == l.rstrip()
    n = m["n_entries"]
    assert len(ents) + not_listed == n and len(narr) + omitted == n, item_id
    for e in ents:
        e["hours"] = float(e.pop("hours_text"))
        e["entry_listed"] = True
    assert len(narr) <= len(ents), item_id  # true for all 1,000 matters; otherwise a narrative would have no entry row
    while len(ents) < len(narr):  # narrative shown for an entry beyond the listed ones: only its day is known
        ents.append({"item_id": item_id, "entry": len(ents) + 1, "day": narr[len(ents)][0], "timekeeper_title": None, "hours": None,
                     "task": None, "entry_listed": False})
    for k, e in enumerate(ents):
        if k < len(narr):
            assert narr[k][0] == e["day"], (item_id, k)
            e["narrative"], e["narrative_omitted"] = narr[k][1], False
        else:
            e["narrative"], e["narrative_omitted"] = "", True
    lst = [e for e in ents if e["entry_listed"]]
    if not not_listed:  # all entries listed: they must add up to the stated totals
        # entry hours are shown to 2 decimals and the total to 1, so the sum may differ by the accumulated display rounding
        assert abs(sum(e["hours"] for e in lst) - m["hours_total"]) <= 0.005 * len(lst) + 0.05 and len({e["day"] for e in lst}) == m["active_days"]
        assert max(e["day"] for e in lst) == m["last_entry_day"]
    return m, ents


def tables(data) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_json(Path(data) / "legal/test_prompts.jsonl", lines=True, dtype={"item_id": str})
    rows, ents = [], []
    for r in p[p.condition == "C"].sort_values("item_id").itertuples():
        m, e = parse(r.item_id, r.user)
        rows.append(m)
        ents += e
    M = pd.DataFrame(rows)
    n_total = int(M.n_entries.sum())
    M = M[["item_id", *(c for c, _ in FIELDS)]]
    E = pd.DataFrame(ents)[["item_id", "day", "timekeeper_title", "hours", "task", "narrative"]]
    # states A-B show the same opening block and records: check they agree with C
    for c in ("A", "H", "T", "K", "B"):
        for r in p[p.condition == c].itertuples():
            blk = r.user.split("Matter at opening:\n", 1)[1].split("\n\n", 1)[0]
            want = "\n".join(f"- {lab}: {M.loc[M.item_id == r.item_id, col].iloc[0]}" for col, lab in FIELDS)
            assert blk == want, (c, r.item_id)
    E.attrs["n_entries_in_summaries"] = n_total
    return M, E


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "data"))
    a = ap.parse_args()
    M, E = tables(a.data)
    d = Path(a.data) / "legal"
    M.to_csv(d / "test_matters.csv", index=False)
    E.to_csv(d / "test_entries_day0_30.csv", index=False)
    print(f"wrote {d / 'test_matters.csv'} ({len(M)} matters) and {d / 'test_entries_day0_30.csv'} ({len(E)} entries; "
          f"{E.attrs['n_entries_in_summaries'] - len(E)} entries beyond the 120 listed are only counted in the prompts' summary lines)")


if __name__ == "__main__":
    main()
