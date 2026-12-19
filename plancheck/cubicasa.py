"""Parse CubiCasa5K expert annotations (model.svg) into Shapely geometry.

SVG structure (per floor plan):
  <g class="Space Bedroom">  <polygon points=...>  ... <text>MH</text>   room + printed label
  <g class="Wall [External]"> <polygon points=...>                       wall body (thick)
  <g class="Door ...">        <polygon points=...>                       door opening (rect in wall)
  <g class="Window ...">      <polygon points=...>                       window (rect in wall)
Coordinates are pixels of F1_scaled.png, y down.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import math

from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

NS = "{http://www.w3.org/2000/svg}"

# CubiCasa space class -> our room type. Every class seen in the audited plans is listed;
# anything else becomes "other" and is reported by the audit, never silently guessed.
TYPE_MAP = {
    "Bedroom": "bedroom",
    "Room": "room", "Alcove": "room",   # "H"/"AH"/"TUPA" = huone/asuinhuone/tupa: habitable, use unstated
    "LivingRoom": "living", "Den Fireplace": "living", "RecreationRoom": "living",
    "Dining": "dining",
    "Kitchen": "kitchen", "Kitchen Open": "kitchen", "Kitchen Kitchenette": "kitchen",
    "Bath": "bathroom", "Bath Shower": "bathroom", "Bath Sauna": "sauna", "Sauna": "sauna",
    "Entry Lobby": "hall", "DraughtLobby": "hall", "Hallway": "hall", "Hall": "hall",
    "Storage": "storage", "Closet WalkIn": "storage", "DressingRoom": "storage", "Storage Cold": "storage",
    "Utility Laundry": "utility", "Utility": "utility",
    "TechnicalRoom": "technical", "TechnicalRoom Boiler": "technical", "Storage Oil": "technical",
    "Garage": "garage", "CarPort": "garage",
    "Outdoor": "outdoor", "Outdoor Terrace": "outdoor", "Outdoor Balcony": "outdoor",
    "Outdoor Porch": "outdoor", "Outdoor Patio Glazed": "outdoor",
    # "Undefined", "UserDefined" (free text, e.g. "WC/PH"), "Elevated" (loft) -> "other" on purpose
}


@dataclass
class CCRoom:
    cls: str              # raw CubiCasa class, e.g. "Bath Shower"
    type: str             # mapped type, "other" if unknown
    label: str            # text printed on the drawing, e.g. "PH"
    polygon: Polygon


@dataclass
class CCPlan:
    id: str
    rooms: list[CCRoom] = field(default_factory=list)
    walls: list[Polygon] = field(default_factory=list)
    doors: list[Polygon] = field(default_factory=list)
    windows: list[Polygon] = field(default_factory=list)
    invalid_polygons: int = 0   # how many annotation polygons needed repair


def _points(poly_el) -> list[tuple[float, float]]:
    nums = [float(v) for v in poly_el.get("points", "").replace(",", " ").split()]
    return list(zip(nums[0::2], nums[1::2]))


def _first_polygon(g):
    for child in g:
        if child.tag == NS + "polygon":
            return child
    return None


def parse_svg(path: str | Path, plan_id: str | None = None) -> CCPlan:
    root = ET.parse(path).getroot()
    plan = CCPlan(id=plan_id or Path(path).parent.name)

    def to_poly(el) -> Polygon | None:
        pts = _points(el)
        if len(pts) < 3:
            return None
        p = Polygon(pts)
        if not p.is_valid:
            plan.invalid_polygons += 1
            p = make_valid(p)
            if p.geom_type != "Polygon":   # keep the largest piece
                p = max((g for g in getattr(p, "geoms", []) if g.geom_type == "Polygon"),
                        key=lambda g: g.area, default=None)
        return p if p is not None and p.area > 0 else None

    for g in root.iter(NS + "g"):
        cls = g.get("class", "")
        el = _first_polygon(g)
        if el is None:
            continue
        if cls.startswith("Space "):
            raw = cls[len("Space "):]
            label = ""
            for t in g.iter(NS + "g"):
                if "NameLabel" in t.get("class", ""):
                    label = " ".join("".join(x.itertext()).strip() for x in t.iter(NS + "text")).strip()
                    break
            p = to_poly(el)
            if p is not None:
                plan.rooms.append(CCRoom(raw, TYPE_MAP.get(raw, "other"), label, p))
        elif cls.startswith("Wall"):
            p = to_poly(el)
            if p is not None:
                plan.walls.append(p)
        elif cls.startswith("Door"):
            p = to_poly(el)
            if p is not None:
                plan.doors.append(p)
        elif cls.startswith("Window"):
            p = to_poly(el)
            if p is not None:
                plan.windows.append(p)
    return plan


OUTSIDE = None   # a door side that lands in no room
PRIVATE = {"bedroom", "bathroom", "sauna"}   # rooms that should not be open-plan


def door_frame(opening: Polygon):
    """(centre, unit vector along the wall, unit normal, length, thickness) of a door/window rectangle.
    opening_sides() reports faces in the order (+normal, -normal)."""
    r = opening.minimum_rotated_rectangle
    c = list(r.exterior.coords)[:4]
    e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
    e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    along, across = (e1, e2) if math.hypot(*e1) >= math.hypot(*e2) else (e2, e1)
    L, T = math.hypot(*along), math.hypot(*across)
    u = (along[0] / L, along[1] / L)
    return opening.centroid, u, (-u[1], u[0]), L, T


def opening_sides(opening: Polygon, rooms: list[CCRoom], max_reach: float = 25.0) -> tuple:
    """Which room is on each face of a door/window, as (index | None, index | None).

    A door is a thin rectangle lying in a wall: long axis along the wall, short axis = wall
    thickness. We step out from the door perpendicular to its long axis, on both faces, at
    three points along it (25/50/75%), and ask which room contains each probe. Each face takes
    the majority answer. Unlike "which rooms touch the door", this cannot pick up a third room
    that merely touches the door's end at a corner.
    """
    m, u, n, L, T = door_frame(opening)
    sides = []
    for s in (1, -1):
        votes = []
        for f in (-0.25, 0.0, 0.25):
            hit = OUTSIDE
            d = T / 2 + 2
            while d <= T / 2 + max_reach:
                q = Point(m.x + f * L * u[0] + s * d * n[0], m.y + f * L * u[1] + s * d * n[1])
                inside = [i for i, rm in enumerate(rooms) if rm.polygon.covers(q)]
                if inside:   # several (overlapping annotation): take the smallest room
                    hit = min(inside, key=lambda i: rooms[i].polygon.area)
                    break
                d += 3
            votes.append(hit)
        sides.append(max(set(votes), key=votes.count))
    return tuple(sides)


def is_outside(room: CCRoom) -> bool:
    """Yard / terrace / porch = the outside world. Balcony, glazed patio = part of the dwelling."""
    return room.type == "outdoor" and "Balcony" not in room.cls and "Glazed" not in room.cls


def room_graph(plan: CCPlan, open_tol: float = 3.0, open_min: float = 20.0, reach: float = 25.0) -> dict:
    """Connections between rooms, in pixels of F1_scaled.

    door  : a door polygon with a room on each face (or OUTSIDE on one face = exterior door)
    open  : two room polygons that share >= open_min px of boundary with no wall between them.
            In CubiCasa, rooms stop at the wall face, so rooms on two sides of a wall are
            separated by the wall thickness (10-20 px). Touching rooms are an open-plan split.
    Ground-level outdoor spaces (yard "ULKOTILA", terrace, porch) are part of OUTSIDE; a
    balcony or glazed patio is not, because it is reached only from inside the dwelling.
    reach : how far past a door face to look for a room (wall thicker than the door rectangle).
    """
    from plancheck.geometry import shared_wall_length

    rooms = plan.rooms
    doors = []
    for k, d in enumerate(plan.doors):
        a, b = opening_sides(d, rooms, max_reach=reach)
        doors.append({"door": k, "sides": (a, b), "ok": a != b and not (a is None and b is None)})
    from shapely.ops import unary_union
    walls = unary_union(plan.walls) if plan.walls else None
    opens = []
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            ri, rj = rooms[i].polygon, rooms[j].polygon
            if ri.distance(rj) > open_tol:
                continue
            # a wall polygon filling the seam (however thin) means NOT open
            seam = ri.buffer(open_tol).intersection(rj.buffer(open_tol))
            if walls is not None and seam.area > 0 and seam.intersection(walls).area > 0.5 * seam.area:
                continue
            L = shared_wall_length(ri, rj, tol=open_tol)
            if L >= open_min:
                # Open plan is normal between living/kitchen/dining/hall. A private room with
                # no wall to its neighbour usually means the annotator left out a sliding door
                # or a thin partition (seen in 772, 2031, 2530): flag it, don't trust it.
                private = {rooms[i].type, rooms[j].type} & PRIVATE
                opens.append({"rooms": (i, j), "length": L, "suspicious": bool(private)})

    def node(i):
        return "OUTSIDE" if i is None or is_outside(rooms[i]) else i

    adj = {i: set() for i in range(len(rooms))}
    adj["OUTSIDE"] = set()
    edges = [d["sides"] for d in doors if d["ok"]] + [o["rooms"] for o in opens]
    for x, y in edges:
        a, b = node(x), node(y)
        adj[a].add(b)
        adj[b].add(a)
    seen, todo = {"OUTSIDE"}, ["OUTSIDE"]
    while todo:
        for nb in adj[todo.pop()]:
            if nb not in seen:
                seen.add(nb)
                todo.append(nb)
    unreachable = [i for i, r in enumerate(rooms) if i not in seen and r.type != "outdoor"]
    return {"doors": doors, "open": opens, "unreachable": unreachable}
