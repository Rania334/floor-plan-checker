"""Evaluate the pipeline: cheap vs expensive model, first attempt vs after verify+retry.

    python -m scripts.evaluate --dataset swiss --n 12
    python -m scripts.evaluate --dataset cubicasa --ids 1837,1264,7037,6259,2090,20021

Every model answer is cached under data/eval/runs/<dataset>/<model>/<id>.json, so re-scoring
or re-reporting never pays twice. Results: data/eval/<dataset>_results.csv and REPORT_<dataset>.md.
"""
from __future__ import annotations

import argparse
import sys
import csv
import json
import math
import random
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from plancheck.extract import Extraction
from plancheck.pipeline import run
from plancheck.planmodel import from_cubicasa, from_swiss_key
from plancheck.rules import SPEC, check_all
from plancheck.score import score
from plancheck.verify import to_planmodel

OUT = Path("data/eval")
MODELS = ["claude-haiku-5-5", "claude-opus-5-5"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def swiss_items(n: int, seed: int) -> list[dict]:
    """Stratified: half flats with >= 1 rule violation in the answer key, half clean."""
    viol, clean = [], []
    for f in sorted(Path("data/swiss/dev/keys").glob("*.json")):
        key = json.loads(f.read_text(encoding="utf8"))
        gt = from_swiss_key(key)
        (viol if not all(r["pass"] for r in check_all(gt).values()) else clean).append(f.stem)
    rng = random.Random(seed)
    pick = rng.sample(viol, n // 2) + rng.sample(clean, n - n // 2)
    out = []
    for pid in sorted(pick):
        key = json.loads(Path(f"data/swiss/dev/keys/{pid}.json").read_text(encoding="utf8"))
        out.append({"id": pid, "image": f"data/swiss/dev/images/{pid}.png", "gt": {"key": from_swiss_key(key)}})
    return out


def cubicasa_items(ids: list[str]) -> list[dict]:
    out = []
    for pid in ids:
        d = Path(f"data/raw/cubicasa5k/high_quality_architectural_{pid}")
        out.append({"id": pid, "image": str(d / "F1_scaled.png"),
                    "gt": {"raw labels": from_cubicasa(d / "model.svg", corrected=False),
                           "corrected": from_cubicasa(d / "model.svg", corrected=True)}})
    return out


def run_cached(dataset: str, model: str, item: dict, effort: str) -> dict:
    f = OUT / "runs" / dataset / model / f"{item['id']}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf8"))
    s = run(item["image"], model, effort=effort)
    rec = {"id": item["id"], "model": model, "effort": effort, "status": s.get("status"),
           "attempts": s["attempts"], "rules": s.get("rules")}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf8")
    return rec


def evaluate(dataset: str, items: list[dict], models: list[str], effort: str, workers: int) -> list[dict]:
    jobs = [(m, it) for m in models for it in items]
    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(lambda j: run_cached(dataset, j[0], j[1], effort), jobs))
    rows = []
    same = [{"bathroom", "toilet"}] if dataset == "cubicasa" else []
    for (model, it), rec in zip(jobs, recs):
        ok = [a for a in rec["attempts"] if a["extraction"]]
        cost = sum(a["usage"]["cost_usd"] for a in rec["attempts"])
        secs = sum(a["usage"]["seconds"] for a in rec["attempts"])
        for stage, att in (("first", ok[:1]), ("final", ok[-1:])):
            for gt_name, gt in it["gt"].items():
                row = {"id": it["id"], "model": model, "stage": stage, "gt": gt_name, "status": rec["status"],
                       "attempts": len(rec["attempts"]), "cost_usd": round(cost, 5), "seconds": secs}
                if not att:
                    row["error"] = rec["attempts"][-1]["error"] if rec["attempts"] else "no attempt"
                    rows.append(row)
                    continue
                pm = to_planmodel(Extraction.model_validate(att[0]["extraction"]))
                sc = score(pm, gt, same=same)
                row.update({k: v for k, v in sc.items() if k != "rules"})
                row["verified_first"] = not rec["attempts"][0]["issues"] if rec["attempts"][0]["issues"] is not None else None
                for rid, v in sc["rules"].items():
                    row[f"{rid}_gt"] = v["gt_pass"]
                    row[f"{rid}_ext"] = v["ext_pass"]
                rows.append(row)
    return rows


def report(dataset: str, rows: list[dict], items: list[dict]) -> str:
    L = [f"# Evaluation: {dataset} ({len(items)} drawings)", ""]
    gts = sorted({r["gt"] for r in rows})
    for gt in gts:
        L += [f"## Answer key: {gt}", "",
              "| Model | Stage | Rooms found | Room precision | Type acc. | Area err. (median) | Door F1 | "
              "Rule verdicts agree | Violations caught | False alarms | Verified | $/drawing | s/drawing |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for model in sorted({r["model"] for r in rows}):
            for stage in ("first", "final"):
                R = [r for r in rows if r["model"] == model and r["stage"] == stage and r["gt"] == gt and "room_recall" in r]
                if not R:
                    continue
                agree = n = caught = viol = fa = clean = 0
                for r in R:
                    for rid in SPEC:
                        g, e = r[f"{rid}_gt"], r[f"{rid}_ext"]
                        n += 1
                        agree += g == e
                        if not g:
                            viol += 1
                            caught += not e
                        else:
                            clean += 1
                            fa += not e
                lo, hi = wilson(agree, n)
                ver = sum(r["status"] == "verified" for r in R) if stage == "final" else sum(bool(r.get("verified_first")) for r in R)
                errs = [r["area_err_median"] for r in R if r["area_err_median"] is not None]
                L.append(
                    f"| {model.replace('claude-', '')} | {stage} | {st.mean(r['room_recall'] for r in R):.0%} | "
                    f"{st.mean(r['room_precision'] for r in R):.0%} | {st.mean(r['type_acc'] for r in R):.0%} | "
                    f"{st.median(errs):.1%} | {st.mean(r['door_f1'] for r in R):.2f} | "
                    f"{agree}/{n} = {agree / n:.0%} [{lo:.0%}-{hi:.0%}] | {caught}/{viol} | {fa}/{clean} | "
                    f"{ver}/{len(R)} | ${st.mean(r['cost_usd'] for r in R):.4f} | {st.mean(r['seconds'] for r in R):.0f} |")
        L.append("")
    errors = [r for r in rows if "error" in r]
    if errors:
        L += ["Failed runs: " + ", ".join(f"{r['model']}/{r['id']}: {r['error']}" for r in errors if r['stage'] == 'final'), ""]
    L += ["Columns: rooms matched by overlap (IoU >= 0.5); type accuracy on matched rooms; door F1 on room-to-room "
          "connections; rule verdicts = 5 rules x drawings, with a 95% Wilson interval; violations caught = rule "
          "failures in the answer key that the pipeline also reports; false alarms = failures it reports that the "
          "answer key does not have. 'first' = the model's first answer; 'final' = after verification and at most "
          "one retry with the specific problems. Cost and time include every call, so they are the same for both stages."]
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # m² on Windows consoles
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["swiss", "cubicasa"], default="swiss")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--ids", default="1837,1264,7037,6259,2090,20021")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    items = swiss_items(a.n, a.seed) if a.dataset == "swiss" else cubicasa_items(a.ids.split(","))
    rows = evaluate(a.dataset, items, a.models.split(","), a.effort, a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "model", "stage", "gt"), k))
    with open(OUT / f"{a.dataset}_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = report(a.dataset, rows, items)
    (OUT / f"REPORT_{a.dataset}.md").write_text(md, encoding="utf8")
    print(md)
