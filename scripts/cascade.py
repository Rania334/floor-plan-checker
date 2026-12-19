"""What if the cheap model goes first, and the strong one runs only when the checks fail?

    python -m scripts.cascade --dataset swiss

Uses the saved per-drawing results, so it makes no model calls.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

RULES = ["R1", "R2", "R3", "R4", "R5"]
CHEAP, STRONG = "claude-haiku-5-5", "claude-opus-5-5"


def cascade(rows: list[dict]) -> dict:
    """`rows`: one answer key, 'final' stage only, both models."""
    by = {(r["id"], r["model"]): r for r in rows}
    ids = sorted({r["id"] for r in rows})
    out = {"drawings": len(ids), "escalated": 0, "agree": 0, "verdicts": 0, "violations": 0, "caught": 0,
           "false_alarms": 0, "verified": 0, "cost_usd": 0.0}
    for i in ids:
        pick = by[i, CHEAP]
        out["cost_usd"] += float(pick["cost_usd"])
        if pick["status"] != "verified":
            pick = by[i, STRONG]
            out["escalated"] += 1
            out["cost_usd"] += float(pick["cost_usd"])
        out["verified"] += pick["status"] == "verified"
        for r in RULES:
            truth, answer = pick[f"{r}_gt"] == "True", pick[f"{r}_ext"] == "True"
            out["verdicts"] += 1
            out["agree"] += truth == answer
            out["violations"] += not truth
            out["caught"] += not truth and not answer
            out["false_alarms"] += truth and not answer
    out["cost_per_drawing"] = out["cost_usd"] / len(ids)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["swiss", "cubicasa"], default="swiss")
    a = ap.parse_args()
    key = {"swiss": "key", "cubicasa": "corrected"}[a.dataset]
    with open(Path("data/eval") / f"{a.dataset}_results.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["stage"] == "final" and r["gt"] == key]
    c = cascade(rows)
    print(f"{a.dataset}: {c['agree']}/{c['verdicts']} verdicts correct ({c['agree'] / c['verdicts']:.0%}), "
          f"{c['caught']}/{c['violations']} violations caught, {c['false_alarms']} false alarms, "
          f"{c['verified']}/{c['drawings']} verified, {c['escalated']} sent to the strong model, "
          f"${c['cost_per_drawing']:.3f} per drawing")
