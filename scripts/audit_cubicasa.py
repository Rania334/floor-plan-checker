"""Audit CubiCasa expert annotations with our own geometry layer.

For each plan, measures things a human eye misses:
  - undefined / unmapped room types
  - overlapping room polygons (e.g. a loft drawn on top of the ground floor)
  - doors whose two faces do not land in two different places
  - indoor rooms that cannot be reached from outside (doors + open-plan boundaries)
  - "pockets": space enclosed by the walls that no room polygon covers
  - is it a dwelling at all (kitchen + bath + bedroom/living)?

    python -m scripts.audit_cubicasa            # the 27-plan golden set
    python -m scripts.audit_cubicasa --all      # every plan on disk
"""
from __future__ import annotations

from pathlib import Path

from shapely.geometry import Polygon
from shapely.ops import unary_union

from plancheck.cubicasa import CCPlan, parse_svg, room_graph

SRC = Path("data/raw/cubicasa5k")
UNLABELLED = {"Undefined", "UserDefined"}


def audit_plan(p: CCPlan) -> dict:
    rooms = p.rooms
    indoor = [r for r in rooms if r.type != "outdoor"]

    overlaps = []
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            a = rooms[i].polygon.intersection(rooms[j].polygon).area
            small = min(rooms[i].polygon.area, rooms[j].polygon.area)
            if a > 0.02 * small:
                overlaps.append(f"{rooms[i].label}/{rooms[j].label} {100 * a / small:.0f}%")

    g = room_graph(p)
    lab = lambda i: "OUT" if i is None else (rooms[i].label or rooms[i].cls)   # noqa: E731

    # pockets: fill the building footprint (rooms + walls), subtract what is covered
    covered = unary_union([r.polygon for r in rooms] + p.walls + p.doors + p.windows).buffer(0)
    filled = unary_union([Polygon(x.exterior) for x in getattr(covered, "geoms", [covered])])
    pockets = filled.difference(covered.buffer(2))
    room_area = sum(r.polygon.area for r in indoor) or 1
    big_pockets = [x for x in getattr(pockets, "geoms", [pockets]) if x.area > 0.01 * room_area]

    types = {r.type for r in rooms}
    unlabelled = sum(r.cls in UNLABELLED for r in indoor)
    return {
        "rooms": len(rooms),
        "indoor": len(indoor),
        "unlabelled": unlabelled,
        "unlabelled_frac": unlabelled / max(1, len(indoor)),
        "unmapped_classes": sorted({r.cls for r in rooms if r.type == "other" and r.cls not in UNLABELLED}),
        # a home = a kitchen + somewhere to live. Not "a bath": combined wet rooms are often
        # free text ("WC/PH") or UNDEFINED, so a missing bath label is flagged, not rejected.
        "dwelling": "kitchen" in types and bool(types & {"bedroom", "living", "room"}),
        "bath_labelled": bool(types & {"bathroom", "sauna"}),
        "overlaps": overlaps,
        "doors": len(p.doors),
        "windows": len(p.windows),
        "bad_doors": [f"{lab(a)}-{lab(b)}" for a, b in (d["sides"] for d in g["doors"] if not d["ok"])],
        "unreachable": [lab(i) for i in g["unreachable"]],
        "open_links": len(g["open"]),
        "suspicious_open": [f"{lab(o['rooms'][0])}~{lab(o['rooms'][1])}" for o in g["open"] if o["suspicious"]],
        "pockets": len(big_pockets),
        "repaired": p.invalid_polygons,
    }


if __name__ == "__main__":
    import csv
    import sys
    keep = {r["id"] for r in csv.DictReader(open("data/golden_review/decisions.csv", encoding="utf8"))
            if r["verdict"] == "keep"}
    dirs = sorted(SRC.glob("high_quality_architectural_*"), key=lambda x: int(x.name.rsplit("_", 1)[1]))
    if "--all" not in sys.argv:        # default: the 27-plan golden set
        dirs = [d for d in dirs if d.name.rsplit("_", 1)[1] in keep]
    for d in dirs:
        a = audit_plan(parse_svg(d / "model.svg", d.name))
        print(f"--- {d.name.rsplit('_', 1)[1]}: {a['rooms']} rooms ({a['unlabelled']} unlabelled, "
              f"unmapped {a['unmapped_classes']}), {a['doors']} doors, {a['windows']} windows, "
              f"repaired={a['repaired']}, dwelling={a['dwelling']}")
        print(f"    bad doors: {a['bad_doors']}  unreachable: {a['unreachable']}  open links: {a['open_links']}"
              f"  suspicious open links: {a['suspicious_open']}")
        print(f"    overlaps: {a['overlaps']}  pockets: {a['pockets']}")
