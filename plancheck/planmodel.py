"""One plan structure for everything the rules and the scorer look at.

Built from an answer key (ground truth) or from a model's extraction, so the SAME rule code
judges both and any difference comes from the extraction, not from the checker.

Coordinates are IMAGE metres: pixel / 100, y pointing down (all our drawings are 100 px/m).
Distances and areas are true metres; the frame is simply the picture's.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

PX_PER_M = 100.0
HABITABLE = {"bedroom", "room", "living"}
WET = {"bathroom", "toilet"}


@dataclass
class Room:
    name: str
    type: str
    poly: Polygon
    printed_area: float | None = None


@dataclass
class PlanModel:
    rooms: list[Room]
    doors: list[tuple[str, str, Point | None]] = field(default_factory=list)       # (a, b, where); "OUTSIDE"
    windows: list[tuple[str, Point | None]] = field(default_factory=list)
    open_links: list[tuple[str, str, Point | None]] = field(default_factory=list)  # no wall between a and b
    outside_rooms: set[str] = field(default_factory=set)   # yard/terrace: part of OUTSIDE for routes, still "outdoor" for daylight

    def room(self, name: str) -> Room | None:
        return next((r for r in self.rooms if r.name == name), None)


def _valid(p: Polygon) -> Polygon:
    if not p.is_valid:
        p = make_valid(p)
        if p.geom_type != "Polygon":
            p = max((g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"), key=lambda g: g.area,
                    default=Polygon())
    return p


def from_swiss_key(key: dict) -> PlanModel:
    """Answer key (plan metres, y up) -> image metres, using the frame saved by the renderer."""
    x0, x1, y0, y1 = key["frame_cm"]

    def tr(x, y):   # plan metres -> image metres (1 px per cm)
        return (x * 100 - x0) / PX_PER_M, (y1 - y * 100) / PX_PER_M

    def poly(pts):
        return _valid(Polygon([tr(x, y) for x, y in pts]))

    rooms = [Room(r["name"], r["type"], poly(r["polygon"])) for r in key["rooms"]]
    doors = [(d["joins"][0], d["joins"][1], poly(d["polygon"]).centroid) for d in key["doors"] if not d["dangling"]]
    windows = [(w["room"], poly(w["polygon"]).centroid) for w in key["windows"] if w["room"] != "OUTSIDE"]
    seen, links = set(), []
    for r in key["rooms"]:
        for o in r["open_to"]:
            pair = tuple(sorted((r["name"], o)))
            if pair not in seen:
                seen.add(pair)
                a, b = (x for x in rooms if x.name in pair)
                links.append((pair[0], pair[1], _seam_point(a.poly, b.poly)))
    return PlanModel(rooms, doors, windows, links)


def _seam_point(a: Polygon, b: Polygon, tol: float = 0.08) -> Point | None:
    seam = a.buffer(tol).intersection(b.buffer(tol))
    return None if seam.is_empty else seam.centroid


def find_open_links(rooms: list[Room], tol: float = 0.08, min_len: float = 0.5) -> list[tuple[str, str, Point]]:
    """For extracted plans (no wall polygons): rooms whose outlines touch along >= min_len metres."""
    from plancheck.geometry import shared_wall_length
    out = []
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            a, b = rooms[i].poly, rooms[j].poly
            if a.is_empty or b.is_empty or a.distance(b) > tol:
                continue
            if shared_wall_length(a, b, tol=tol) >= min_len:
                out.append((rooms[i].name, rooms[j].name, _seam_point(a, b, tol)))
    return out


def from_cubicasa(svg_path, corrected: bool = False) -> PlanModel:
    """CubiCasa expert annotation -> PlanModel (F1_scaled pixels / 100 = image metres).
    corrected=True applies ONE documented correction: a room containing an annotated sauna
    stove is a sauna (the annotators' own furniture; see scripts/sauna_label_check.py)."""
    from shapely import affinity
    from plancheck.cubicasa import is_outside, opening_sides, parse_svg, room_graph
    plan = parse_svg(svg_path)
    s = 1 / PX_PER_M
    polys = [affinity.scale(r.polygon, s, s, origin=(0, 0)) for r in plan.rooms]
    names, seen = [], {}
    counts = {}
    for r in plan.rooms:
        counts[r.label or r.cls] = counts.get(r.label or r.cls, 0) + 1
    for r in plan.rooms:
        base = r.label or r.cls
        seen[base] = seen.get(base, 0) + 1
        names.append(f"{base} {seen[base]}" if counts[base] > 1 else base)
    types = [r.type for r in plan.rooms]
    if corrected:
        from scripts.sauna_label_check import stove_points
        for pt in stove_points(svg_path):
            inside = [i for i, r in enumerate(plan.rooms) if r.polygon.covers(pt)]
            if inside:
                types[min(inside, key=lambda i: plan.rooms[i].polygon.area)] = "sauna"
    rooms = [Room(n, t, p) for n, t, p in zip(names, types, polys)]
    g = room_graph(plan)
    # doors keep the yard's name (a glazed door to the terrace still gives daylight); for routes the
    # yard / terrace / porch counts as OUTSIDE via outside_rooms (same rule as the audit)
    nm = lambda i: "OUTSIDE" if i is None else names[i]   # noqa: E731
    doors = [(nm(a), nm(b), affinity.scale(plan.doors[d["door"]], s, s, origin=(0, 0)).centroid)
             for d in g["doors"] if d["ok"] for a, b in [d["sides"]]]
    windows = []
    for w in plan.windows:
        a, b = opening_sides(w, plan.rooms)
        sides = [x for x in (a, b) if x is not None]
        side = [x for x in sides if plan.rooms[x].type != "outdoor"] or sides
        if side:
            windows.append((names[side[0]], affinity.scale(w, s, s, origin=(0, 0)).centroid))
    links = [(names[i], names[j], _seam_point(polys[i], polys[j])) for o in g["open"] for i, j in [o["rooms"]]]
    return PlanModel(rooms, doors, windows, links,
                     outside_rooms={names[i] for i, r in enumerate(plan.rooms) if is_outside(r)})
