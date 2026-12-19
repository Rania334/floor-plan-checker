"""Show the pipeline on one drawing: trace + a picture of what the model extracted.

    python -m scripts.demo data/swiss/dev/images/8cb0db78.png
    python -m scripts.demo data/raw/cubicasa5k/high_quality_architectural_7037/F1_scaled.png --model claude-opus-5-5

Uses the evaluation cache when the drawing was already run (free); otherwise calls the model.
Writes data/eval/demo_<id>_<model>.png : the model's rooms (outlines), doors (red), windows (blue).
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from plancheck.extract import Extraction  # noqa: E402
from plancheck.pipeline import run  # noqa: E402
from plancheck.rules import SPEC  # noqa: E402

COL = {"bedroom": "#4e79a7", "room": "#4e79a7", "living": "#f28e2b", "dining": "#f28e2b", "kitchen": "#e15759",
       "bathroom": "#76b7b2", "toilet": "#76b7b2", "sauna": "#edc948", "hall": "#9c9c9c", "storage": "#9c755f",
       "outdoor": "#59a14f"}


def _id_of(image: str) -> tuple[str, str]:
    p = Path(image)
    if "cubicasa5k" in p.parts:
        return "cubicasa", p.parent.name.rsplit("_", 1)[1]
    return "swiss", p.stem


def main(image: str, model: str) -> None:
    ds, pid = _id_of(image)
    cache = Path("data/eval/runs") / ds / model / f"{pid}.json"
    if cache.exists():
        rec = json.loads(cache.read_text(encoding="utf8"))
        print(f"(from cache: {cache})")
    else:
        s = run(image, model)
        rec = {"status": s.get("status"), "attempts": s["attempts"], "rules": s.get("rules")}
    total = 0.0
    for i, a in enumerate(rec["attempts"], 1):
        u = a["usage"]
        total += u["cost_usd"]
        n = len(a["extraction"]["rooms"]) if a["extraction"] else 0
        print(f"\nattempt {i}: {n} rooms, {u['input']} in / {u['output']} out tokens, ${u['cost_usd']:.4f}, {u['seconds']} s")
        if a["error"]:
            print("  error:", a["error"])
        for issue in a["issues"] or []:
            print("  verification problem:", issue)
        if a["issues"] == []:
            print("  verification: passed")
    print(f"\nstatus: {rec['status'].upper()}   total cost ${total:.4f}")
    for rid, r in (rec.get("rules") or {}).items():
        print(f"  {rid} {'PASS' if r['pass'] else 'FAIL'}  {SPEC[rid]['title']}" + (f"  -> {r['details']}" if r["details"] else ""))

    final = next((a["extraction"] for a in reversed(rec["attempts"]) if a["extraction"]), None)
    if not final:
        return
    ex = Extraction.model_validate(final)
    img = Image.open(image).convert("RGB")
    fig = plt.figure(figsize=(img.width / 100, img.height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, alpha=0.55)
    ax.axis("off")
    for r in ex.rooms:
        if len(r.polygon) < 3:
            continue
        xs, ys = zip(*(r.polygon + r.polygon[:1]))
        c = COL.get(r.type, "#ff9da7")
        ax.fill(xs, ys, color=c, alpha=0.25)
        ax.plot(xs, ys, color=c, lw=2)
        ax.text(sum(xs[:-1]) / (len(xs) - 1), sum(ys[:-1]) / (len(ys) - 1), f"{r.name}\n{r.type}", ha="center",
                va="center", fontsize=8, weight="bold", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    for d in ex.doors:
        ax.plot(*d.at, "s", color="red", ms=8)
    for w in ex.windows:
        ax.plot(*w.at, "o", color="blue", ms=6)
    out = Path("data/eval") / f"demo_{pid}_{model.replace('claude-', '')}.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"\npicture of the model's answer: {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # m² on Windows consoles
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="claude-haiku-5-5")
    a = ap.parse_args()
    main(a.image, a.model)
