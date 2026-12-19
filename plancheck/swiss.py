"""Swiss Dwellings flats -> the same plan structure we use for CubiCasa, plus an answer key.

Swiss Dwellings (CC BY 4.0) comes from the architects' own CAD/BIM models: every room, wall,
door and window is a polygon in METRES, with its type. Nothing is hand-traced from a picture,
so the labels are complete by construction. There are no drawings: we render them ourselves.

Geometry here is stored in CENTIMETRES (= CubiCasa's 100 px per metre), so the door logic,
room graph and audit written for CubiCasa apply unchanged. The answer key is exported in metres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd
from shapely import affinity, wkt
from shapely.geometry import Polygon
from shapely.validation import make_valid

from plancheck.cubicasa import CCPlan, CCRoom, opening_sides, room_graph

# Swiss subtype -> (our type, CubiCasa-style class, English name on the drawing)
ROOM_MAP = {
    "ROOM": ("room", "Room", "Room"),          # generic "Zimmer": bedroom, studio room or study - not stated
    "BEDROOM": ("bedroom", "Bedroom", "Bedroom"),
    "LIVING_ROOM": ("living", "LivingRoom", "Living Room"),
    "LIVING_DINING": ("living", "LivingRoom", "Living / Dining"),
    "DINING": ("dining", "Dining", "Dining"),
    "KITCHEN": ("kitchen", "Kitchen", "Kitchen"),
    "KITCHEN_DINING": ("kitchen", "Kitchen", "Kitchen / Dining"),
    "BATHROOM": ("bathroom", "Bath", "Bathroom"),          # -> toilet if no shower/bathtub inside
    "CORRIDOR": ("hall", "Hallway", "Corridor"),
    "CORRIDORS_AND_HALLS": ("hall", "Hallway", "Hall"),
    "LOBBY": ("hall", "Entry Lobby", "Lobby"),
    "FOYER": ("hall", "Entry Lobby", "Foyer"),
    "STOREROOM": ("storage", "Storage", "Storage"),
    "CLOAKROOM": ("storage", "Storage", "Cloakroom"),
    "BASEMENT_COMPARTMENT": ("storage", "Storage", "Storage"),
    "WASH_AND_DRY_ROOM": ("utility", "Utility Laundry", "Laundry"),
    "OFFICE": ("room", "Room", "Office"),
    "BALCONY": ("outdoor", "Outdoor Balcony", "Balcony"),
    "LOGGIA": ("outdoor", "Outdoor Balcony", "Loggia"),
    "WINTERGARTEN": ("outdoor", "Outdoor Balcony", "Winter Garden"),
    "TERRACE": ("outdoor", "Outdoor Terrace", "Terrace"),
}
NOT_ROOMS = {"SHAFT", "VOID", "LIGHTWELL", "OUTDOOR_VOID", "ELEVATOR", "STAIRS", "STAIRCASE"}
CM = 100.0
REACH = 70.0     # cm: Swiss exterior/party walls are 40-60 cm, thicker than the door rectangle
OPEN_TOL = 6.0   # cm: open-plan areas in the CAD models sit 3-5 cm apart; real partitions are >= 10 cm


@dataclass
class SwissPlan(CCPlan):
    door_kinds: list[str] = field(default_factory=list)       # "DOOR" | "ENTRANCE_DOOR", parallel to doors
    railings: list[Polygon] = field(default_factory=list)
    features: list[tuple[str, Polygon]] = field(default_factory=list)   # ("TOILET", polygon), ...
    shafts: list[Polygon] = field(default_factory=list)
    swiss_types: list[str] = field(default_factory=list)      # raw subtype per room, parallel to rooms


def _poly(text: str) -> Polygon | None:
    g = wkt.loads(text)
    if not g.is_valid:
        g = make_valid(g)
    if g.geom_type != "Polygon":
        g = max((x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"), key=lambda x: x.area, default=None)
    return g if g is not None and g.area > 0 else None


def _dominant_angle(polys: list[Polygon]) -> float:
    """Main wall direction in degrees (mod 90), length-weighted mean of 4*theta on the circle."""
    sx = sy = 0.0
    for p in polys:
        c = list(p.exterior.coords)
        for (x0, y0), (x1, y1) in zip(c, c[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            t = math.atan2(y1 - y0, x1 - x0)
            sx += L * math.cos(4 * t)
            sy += L * math.sin(4 * t)
    return math.degrees(math.atan2(sy, sx) / 4)


def load_plan(rows: pd.DataFrame) -> SwissPlan:
    """rows = all geometries.csv rows of one apartment_id."""
    aid = rows.apartment_id.iloc[0]
    raw = []
    for t, sub, g in zip(rows.entity_type, rows.entity_subtype, rows.geometry):
        p = _poly(g)
        if p is not None:
            raw.append((t, sub, p))

    # straighten the plan (walls horizontal/vertical), move to the origin, metres -> cm
    ang = _dominant_angle([p for t, s, p in raw if t == "separator"])
    allg = [affinity.rotate(p, -ang, origin=(0, 0)) for _, _, p in raw]
    minx = min(p.bounds[0] for p in allg)
    miny = min(p.bounds[1] for p in allg)
    allg = [affinity.scale(affinity.translate(p, -minx, -miny), CM, CM, origin=(0, 0)) for p in allg]

    plan = SwissPlan(id=str(aid))
    features = [(s, p) for (t, s, _), p in zip(raw, allg) if t == "feature"]
    for (t, sub, _), p in zip(raw, allg):
        if t == "area":
            if sub in NOT_ROOMS:
                plan.shafts.append(p)
                continue
            typ, cls, name = ROOM_MAP.get(sub, ("other", sub, sub.replace("_", " ").title()))
            if sub == "BATHROOM":
                # WC only when the data SHOWS a toilet and no shower/bath. A room with no fixtures
                # in the data stays "Bathroom" (the source type): missing data is not evidence.
                inside = {s for s, f in features if p.contains(f.representative_point())}
                if "TOILET" in inside and not inside & {"SHOWER", "BATHTUB"}:
                    typ, name = "toilet", "WC"
            plan.rooms.append(CCRoom(cls, typ, name, p))
            plan.swiss_types.append(sub)
        elif t == "separator":
            (plan.walls if sub == "WALL" else plan.railings).append(p)
        elif t == "opening":
            if sub == "WINDOW":
                plan.windows.append(p)
            else:
                plan.doors.append(p)
                plan.door_kinds.append(sub)
    plan.features = features

    # number repeated names: Bedroom 1, Bedroom 2 ...
    counts = {}
    for r in plan.rooms:
        counts[r.label] = counts.get(r.label, 0) + 1
    seen = {}
    for r in plan.rooms:
        if counts[r.label] > 1:
            seen[r.label] = seen.get(r.label, 0) + 1
            r.label = f"{r.label} {seen[r.label]}"
    return plan


def _rect_dims(p: Polygon) -> tuple[float, float] | None:
    """Width x length in metres if the room is (nearly) a rectangle, else None."""
    mrr = p.minimum_rotated_rectangle
    if p.area / mrr.area < 0.95:
        return None
    c = list(mrr.exterior.coords)
    a = math.dist(c[0], c[1]) / CM
    b = math.dist(c[1], c[2]) / CM
    return (min(a, b), max(a, b))


def answer_key(plan: SwissPlan) -> dict:
    """Everything a checker needs, in metres: rooms, what each door joins, windows per room."""
    g = room_graph(plan, open_tol=OPEN_TOL, reach=REACH)
    name = lambda i: "OUTSIDE" if i is None else plan.rooms[i].label   # noqa: E731
    doors = []
    for k, d in enumerate(g["doors"]):
        a, b = d["sides"]
        # dangling = no room of this flat on either face (opens onto unmodelled space, e.g. a
        # shared landing). ~2% of Swiss doors. Drawn, but not used by any check.
        doors.append({"id": f"D{k + 1}", "kind": plan.door_kinds[k], "joins": [name(a), name(b)],
                      "dangling": a is None and b is None,
                      "width_m": round(_door_width(plan.doors[k]), 2),
                      "polygon": _m(plan.doors[k])})
    windows = []
    for k, w in enumerate(plan.windows):
        a, b = opening_sides(w, plan.rooms, max_reach=REACH)
        # a window between a room and a balcony belongs to the room, not the balcony
        sides = [x for x in (a, b) if x is not None]
        indoor = [x for x in sides if plan.rooms[x].type != "outdoor"]
        room = (indoor or sides or [None])[0]
        windows.append({"id": f"W{k + 1}", "room": name(room), "polygon": _m(w)})
    rooms = []
    for i, r in enumerate(plan.rooms):
        dims = _rect_dims(r.polygon)
        rooms.append({
            "id": f"R{i + 1}", "name": r.label, "type": r.type, "source_type": plan.swiss_types[i],
            "area_m2": round(r.polygon.area / CM ** 2, 2),
            "dims_m": [round(dims[0], 2), round(dims[1], 2)] if dims else None,
            "doors_to": sorted({name(b if a == i else a) for a, b in (d["sides"] for d in g["doors"]) if i in (a, b)}),
            "suspicious_open": sorted({name(o["rooms"][1] if o["rooms"][0] == i else o["rooms"][0])
                                       for o in g["open"] if i in o["rooms"] and o["suspicious"]}),
            "open_to": sorted({name(o["rooms"][1] if o["rooms"][0] == i else o["rooms"][0])
                               for o in g["open"] if i in o["rooms"]}),
            "windows": sum(1 for w in windows if w["room"] == r.label),
            "polygon": _m(r.polygon),
        })
    return {"id": plan.id, "source": "Swiss Dwellings v3.0.0 (CC BY 4.0)", "units": "m",
            "rooms": rooms, "doors": doors, "windows": windows,
            "unreachable": [name(i) for i in g["unreachable"]],
            "bad_doors": [[name(a), name(b)] for a, b in (d["sides"] for d in g["doors"] if not d["ok"])
                          if not (a is None and b is None)]}


def _door_width(p: Polygon) -> float:
    c = list(p.minimum_rotated_rectangle.exterior.coords)
    return max(math.dist(c[0], c[1]), math.dist(c[1], c[2])) / CM


def _m(p: Polygon) -> list[list[float]]:
    return [[round(x / CM, 3), round(y / CM, 3)] for x, y in list(p.exterior.coords)[:-1]]
