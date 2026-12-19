"""Build the Swiss Dwellings dev set: a picture + an answer key per flat, and two tables.

    python -m scripts.build_swiss_dev
Writes, under data/swiss/dev/:
    images/<id>.png      the drawing (what the model sees)
    keys/<id>.json       the answer key, metres: rooms, doors (what they join), windows (which room)
    rooms.csv            one row per room   (open in Excel)
    plans.csv            one row per flat
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from plancheck.render_plan import render
from plancheck.swiss import _rect_dims, answer_key, load_plan

SRC = Path("data/swiss/subset.csv")
OUT = Path("data/swiss/dev")


def main() -> None:
    df = pd.read_csv(SRC)
    (OUT / "keys").mkdir(parents=True, exist_ok=True)
    room_rows, plan_rows = [], []
    for aid, rows in df.groupby("apartment_id"):
        pid = aid[:8]
        plan = load_plan(rows)
        key = answer_key(plan)
        indoor = [r for r in key["rooms"] if r["type"] != "outdoor"]
        area = sum(r["area_m2"] for r in indoor)
        try:
            info = render(plan, OUT / "images" / f"{pid}.png", dims_of=_rect_dims,
                          title=f"Apartment {pid} · {len(indoor)} rooms · {area:.1f} m²")
        except OSError as e:        # Windows: the PNG is open in an image viewer
            print(f"  skipped image {pid}.png ({e.strerror}); answer key still written")
            info = {"size": None, "frame_cm": None}
        key.update(plan_id=pid, image=f"images/{pid}.png", image_px=info["size"], frame_cm=info["frame_cm"],
                   px_per_m=100)
        (OUT / "keys" / f"{pid}.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf8")

        for r in key["rooms"]:
            room_rows.append({
                "plan_id": pid, "room_id": r["id"], "name": r["name"], "type": r["type"],
                "source_type": r["source_type"], "area_m2": r["area_m2"],
                "width_m": r["dims_m"][0] if r["dims_m"] else "", "length_m": r["dims_m"][1] if r["dims_m"] else "",
                "doors_to": "; ".join(r["doors_to"]), "open_to": "; ".join(r["open_to"]),
                "suspicious_open": "; ".join(r["suspicious_open"]), "windows": r["windows"]})
        count = lambda t: sum(r["type"] == t for r in key["rooms"])   # noqa: E731
        live = [d for d in key["doors"] if not d["dangling"]]
        plan_rows.append({
            "plan_id": pid, "image": f"images/{pid}.png", "rooms": len(indoor),
            "bedrooms": count("bedroom"), "bathrooms": count("bathroom"), "toilets": count("toilet"),
            "kitchens": count("kitchen"), "living": count("living"), "halls": count("hall"),
            "doors": len(live), "entrance_doors": sum(d["kind"] == "ENTRANCE_DOOR" for d in live),
            "dangling_doors": len(key["doors"]) - len(live),
            "windows": sum(w["room"] != "OUTSIDE" for w in key["windows"]),
            "indoor_area_m2": round(area, 1),
            "outdoor_area_m2": round(sum(r["area_m2"] for r in key["rooms"] if r["type"] == "outdoor"), 1),
            "all_reachable": not key["unreachable"],
            "suspicious_open_rooms": sum(bool(r["suspicious_open"]) for r in key["rooms"])})

    for name, rows in (("rooms.csv", room_rows), ("plans.csv", plan_rows)):
        with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: Excel shows m² right
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(plan_rows)} flats, {len(room_rows)} rooms -> {OUT}")


if __name__ == "__main__":
    main()
