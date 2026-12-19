"""Screen CubiCasa golden-set candidates automatically, so a human only reviews plausible ones.

Candidate pool: official TEST split, `high_quality_architectural`, single floor (198 plans).
Stage 1 (SVG only, ~100 KB per plan): parse the expert annotation and reject if
    - fewer than 4 rooms
    - two room polygons overlap > 2%          (e.g. loft drawn on top of ground floor: 8269)
    - > 40% of indoor rooms unlabelled        (office building 9452: 100%; kept plan 172: 37.5%)
    - not a dwelling: needs a kitchen + a habitable room   (1683: kitchen unlabelled)
    - a door that does not join two different places
    - an indoor room unreachable from outside (doors + open-plan boundaries)
    - space inside the walls that no room covers
Stage 2 (images, only for a random sample of stage-1 passes):
    - original drawing long side >= 500 px    (1242: 432 px unreadable; 2029 at 540, 2035 at 561 readable)
    - every annotation polygon inside the image
Near-duplicates (the same flat scanned twice, e.g. 2031/2035) are never sampled together:
fingerprint = room labels + each room's share of the total area (scale-free).
Human verdicts live in data/golden_review/decisions.csv; plans listed there keep their place.
Thresholds were calibrated on the 12 hand-reviewed plans of round 1: they reproduce 11 of 12 verdicts.
The 12th (1242, blurry) shows legibility is NOT a pixel-count property (1242 at 432x531 is unreadable,
2035 at 561x298 is readable), so legibility stays a human-review call; the 500 px floor only removes
hopeless scans.

    python -m scripts.screen_cubicasa --sample 24 --seed 42
Writes data/golden_review/screen.csv and overlays to data/golden_review/<name>.png
"""
from __future__ import annotations

import argparse
import collections
import csv
import pickle
import random
from pathlib import Path

from PIL import Image

from plancheck.cubicasa import parse_svg
from scripts.audit_cubicasa import audit_plan
from scripts.remote_zip import open_remote_zip

URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
SRC = Path("data/raw/cubicasa5k")
OUT = Path("data/golden_review")
ROUND1 = {"774", "1837", "9433", "6316", "2036", "225", "172", "20028", "1242", "1683", "8269", "9452"}
MAX_UNLABELLED = 0.40
MIN_LONG_SIDE = 500


def candidates(z) -> list[str]:
    idx = pickle.load(open(SRC / "_index.pkl", "rb"))
    test = [ln.strip().strip("/") for ln in z.read("cubicasa5k/test.txt").decode().splitlines() if ln.strip()]
    test = {"/" + t.split("/", 1)[-1] if t.startswith("cubicasa5k") else "/" + t for t in test}
    files = collections.defaultdict(set)
    for name, _ in idx:
        p = name.strip("/").split("/")
        if len(p) == 4:
            files[f"/{p[1]}/{p[2]}"].add(p[3])
    return sorted(k for k in files if k.startswith("/high_quality_architectural/") and k in test
                  and "F2_original.png" not in files[k])


def fingerprint(plan) -> tuple:
    rs = [r for r in plan.rooms if r.type != "outdoor"]
    tot = sum(r.polygon.area for r in rs) or 1
    return sorted(r.label for r in rs), sorted(r.polygon.area / tot for r in rs)


def near_duplicate(a: tuple, b: tuple, tol: float = 0.02) -> bool:
    return a[0] == b[0] and len(a[1]) >= 3 and max(abs(x - y) for x, y in zip(a[1], b[1])) < tol


def reviewed() -> set[str]:
    f = OUT / "decisions.csv"
    return {r["id"] for r in csv.DictReader(open(f, encoding="utf8"))} if f.exists() else set()


def svg_reasons(a: dict) -> list[str]:
    r = []
    if a["rooms"] < 4:
        r.append(f"only {a['rooms']} rooms")
    if a["overlaps"]:
        r.append("overlapping rooms " + ", ".join(a["overlaps"]))
    if a["unlabelled_frac"] > MAX_UNLABELLED:
        r.append(f"{a['unlabelled']}/{a['indoor']} rooms unlabelled")
    if not a["dwelling"]:
        r.append("not a dwelling (no kitchen or no habitable room)")
    if a["bad_doors"]:
        r.append("bad doors " + ", ".join(a["bad_doors"]))
    if a["unreachable"]:
        r.append("unreachable " + ", ".join(a["unreachable"]))
    if a["pockets"]:
        r.append(f"{a['pockets']} unlabelled pockets")
    return r


def image_reasons(d: Path, plan) -> tuple[list[str], str]:
    W0, H0 = Image.open(d / "F1_original.png").size
    W, H = Image.open(d / "F1_scaled.png").size
    r = []
    if max(W0, H0) < MIN_LONG_SIDE:
        r.append(f"original only {W0}x{H0} px")
    polys = [x.polygon for x in plan.rooms] + plan.doors + plan.windows
    out = [g for g in polys if g.bounds[0] < -2 or g.bounds[1] < -2 or g.bounds[2] > W + 2 or g.bounds[3] > H + 2]
    if out:
        r.append(f"{len(out)} polygons outside the image")
    return r, f"{W0}x{H0}"


def main(sample: int, seed: int) -> None:
    from scripts.review_cubicasa import draw

    z = open_remote_zip(URL, buffer=256 * 1024)     # small buffer: SVGs are ~100 KB
    pool = [k for k in candidates(z) if k.rsplit("/", 1)[1] not in ROUND1]
    print(f"pool: {len(pool)} candidates not yet reviewed")

    rows, passed = [], []
    for k in pool:
        d = SRC / k.strip("/").replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "model.svg").exists():
            (d / "model.svg").write_bytes(z.read(f"cubicasa5k{k}/model.svg"))
        plan = parse_svg(d / "model.svg", d.name)
        a = audit_plan(plan)
        reasons = svg_reasons(a)
        rows.append({"id": k.rsplit("/", 1)[1], "stage": "svg", "pass": not reasons, "rooms": a["rooms"],
                     "unlabelled": a["unlabelled"], "bath_labelled": a["bath_labelled"],
                     "repaired": a["repaired"], "open_links": a["open_links"],
                     "size": "", "reasons": "; ".join(reasons)})
        if not reasons:
            passed.append((k, d, plan, rows[-1]))
    print(f"stage 1 (SVG): {len(passed)}/{len(pool)} pass  "
          f"[{z.raw.bytes_fetched / 1e6:.1f} MB, {z.raw.requests} requests]")

    # Stable sample: one seeded shuffle of the WHOLE pool, then the first N that pass.
    # Changing a rule adds/removes plans without reshuffling everything else.
    order = {k: i for i, k in enumerate(random.Random(seed).sample(pool, len(pool)))}
    done = reviewed()
    taken = [fingerprint(parse_svg(SRC / f"high_quality_architectural_{i}" / "model.svg")) for i in ROUND1]
    picked = []
    for t in sorted(passed, key=lambda t: order[t[0]]):
        if len(picked) == sample:
            break
        fp, pid = fingerprint(t[2]), t[0].rsplit("/", 1)[1]
        if pid not in done and any(near_duplicate(fp, x) for x in taken):
            t[3].update(stage="svg", reasons="near-duplicate of a plan already sampled")
            t[3]["pass"] = False
            continue
        picked.append(t)
        taken.append(fp)
    z = open_remote_zip(URL)                         # big buffer for PNGs
    kept = 0
    for k, d, plan, row in sorted(picked, key=lambda t: int(t[0].rsplit("/", 1)[1])):
        for f in ("F1_original.png", "F1_scaled.png"):
            if not (d / f).exists():
                (d / f).write_bytes(z.read(f"cubicasa5k{k}/{f}"))
        reasons, size = image_reasons(d, plan)
        row.update(stage="image", size=size, reasons="; ".join(reasons))
        row["pass"] = not reasons
        kept += not reasons
        try:
            draw(d)
        except OSError as e:          # overlay open in an image viewer on Windows
            print(f"  could not redraw overlay for {d.name}: {e}")
    print(f"stage 2 (images): {kept}/{len(picked)} of the sampled plans pass  "
          f"[{z.raw.bytes_fetched / 1e6:.1f} MB]")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "screen.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: int(r["id"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.sample, a.seed)
