"""Verification layer: is the model's extraction internally consistent and geometrically possible?

Needs NO answer key, so it runs in production on every drawing. Every problem is phrased so it
can be sent back to the model as a correction request.
"""
from __future__ import annotations

from shapely.geometry import Point, Polygon

from plancheck.extract import Extraction
from plancheck.planmodel import PX_PER_M, PlanModel, Room, _valid, find_open_links

OVERLAP_MAX = 0.10       # share of the smaller room two rooms may overlap
DOOR_NEAR_M = 0.6        # a door must lie within this of both rooms it joins
AREA_TOL = 0.15          # traced area vs printed area
MIN_ROOM_M2 = 0.5


def to_planmodel(ex: Extraction) -> PlanModel:
    rooms = []
    for r in ex.rooms:
        pts = [(x / PX_PER_M, y / PX_PER_M) for x, y in r.polygon] if len(r.polygon) >= 3 else []
        rooms.append(Room(r.name, r.type, _valid(Polygon(pts)) if pts else Polygon(), r.printed_area_m2))
    pt = lambda a: Point(a[0] / PX_PER_M, a[1] / PX_PER_M) if len(a) == 2 else None   # noqa: E731
    doors = [(d.between[0], d.between[1], pt(d.at)) for d in ex.doors if len(d.between) == 2]
    windows = [(w.room, pt(w.at)) for w in ex.windows]
    return PlanModel(rooms, doors, windows, find_open_links([r for r in rooms if not r.poly.is_empty]))


def verify(ex: Extraction, image_size: tuple[int, int]) -> list[str]:
    W, H = image_size
    issues = []
    names = [r.name for r in ex.rooms]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        issues.append(f"room names must be unique; repeated: {dup} (number them, e.g. Bedroom 1, Bedroom 2)")
    if not ex.rooms:
        return issues + ["no rooms were extracted"]
    pm = to_planmodel(ex)

    for r, xr in zip(pm.rooms, ex.rooms):
        if len(xr.polygon) < 3 or r.poly.is_empty or r.poly.area < MIN_ROOM_M2:
            issues.append(f"{r.name}: outline is missing or smaller than {MIN_ROOM_M2} m²")
            continue
        xs = [x for x, _ in xr.polygon]
        ys = [y for _, y in xr.polygon]
        if min(xs) < -5 or min(ys) < -5 or max(xs) > W + 5 or max(ys) > H + 5:
            issues.append(f"{r.name}: outline goes outside the image ({W}x{H} px)")
        if r.printed_area and abs(r.poly.area / r.printed_area - 1) > AREA_TOL:
            issues.append(f"{r.name}: traced outline is {r.poly.area:.1f} m² but the drawing prints "
                          f"{r.printed_area:g} m² (at 100 px per metre); retrace it along the inner wall faces")

    good = [r for r in pm.rooms if not r.poly.is_empty]
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            a, b = good[i], good[j]
            ov = a.poly.intersection(b.poly).area
            if ov > OVERLAP_MAX * min(a.poly.area, b.poly.area):
                issues.append(f"{a.name} and {b.name} overlap by {ov:.1f} m²; rooms must not overlap")

    known = set(names) | {"OUTSIDE"}
    for a, b, p in pm.doors:
        unknown = [x for x in (a, b) if x not in known]
        if unknown:
            issues.append(f"door {a}<->{b} names a room that is not in the room list: {unknown}")
            continue
        if a == b:
            issues.append(f"door joins {a} to itself")
            continue
        for x in (a, b):
            rx = pm.room(x)
            if x != "OUTSIDE" and rx is not None and p is not None and not rx.poly.is_empty \
                    and rx.poly.distance(p) > DOOR_NEAR_M:
                issues.append(f"door {a}<->{b} at ({p.x * PX_PER_M:.0f}, {p.y * PX_PER_M:.0f}) px is "
                              f"{rx.poly.distance(p):.1f} m away from {x}; a door must sit in the wall of both rooms")
    if not any("OUTSIDE" in (a, b) for a, b, _ in pm.doors):
        issues.append("no entrance: no door joins a room to OUTSIDE")
    for room, _ in pm.windows:
        if room not in known:
            issues.append(f"window assigned to unknown room {room!r}")

    from plancheck.rules import r3_reachable
    ok, cut_off = r3_reachable(pm)
    if not ok and any("OUTSIDE" in (a, b) for a, b, _ in pm.doors):
        issues.append(f"not reachable from the entrance through any door or open-plan connection: {cut_off} "
                      "(a door is probably missing)")
    return issues
