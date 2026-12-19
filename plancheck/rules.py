"""The written spec (data/spec/spec.md) as exact checks on a PlanModel.

Each rule returns (passed, details). The thresholds live in SPEC, one place, with the
clause id from the spec document, so a change to the spec is a change to one number.
"""
from __future__ import annotations

import heapq
import math

from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from plancheck.geometry import shortest_path
from plancheck.planmodel import HABITABLE, WET, PlanModel

SPEC = {
    "R1": {"title": "Every habitable room has daylight: a window or a glazed door to a balcony/terrace"},
    "R2": {"title": "No bathroom or WC door opens directly into the kitchen"},
    "R3": {"title": "Every room is reachable from the entrance"},
    "R4": {"title": "Habitable rooms have at least the minimum floor area", "min_area_m2": 8.0},
    "R5": {"title": "Walking distance from every room to the entrance door is within the limit", "max_m": 15.0},
}


def r1_windows(p: PlanModel):
    # daylight = a window, or a (glazed) door onto a balcony/terrace, as building codes count it
    outdoor = {r.name for r in p.rooms if r.type == "outdoor"}
    lit = {room for room, _ in p.windows}
    lit |= {a for a, b, _ in p.doors if b in outdoor} | {b for a, b, _ in p.doors if a in outdoor}
    bad = [r.name for r in p.rooms if r.type in HABITABLE and r.name not in lit]
    return not bad, bad


def r2_wet_kitchen(p: PlanModel):
    t = {r.name: r.type for r in p.rooms}
    bad = [f"{a}<->{b}" for a, b, _ in p.doors
           if {t.get(a), t.get(b)} & WET and "kitchen" in {t.get(a), t.get(b)}]
    return not bad, bad


def _graph(p: PlanModel):
    adj = {r.name: set() for r in p.rooms}
    adj["OUTSIDE"] = set()
    for a, b, _ in p.doors + p.open_links:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    for y in p.outside_rooms & set(adj):
        adj[y].add("OUTSIDE")
        adj["OUTSIDE"].add(y)
    return adj


def r3_reachable(p: PlanModel):
    adj = _graph(p)
    seen, todo = {"OUTSIDE"}, ["OUTSIDE"]
    while todo:
        for nb in adj[todo.pop()]:
            if nb not in seen:
                seen.add(nb)
                todo.append(nb)
    bad = [r.name for r in p.rooms if r.type != "outdoor" and r.name not in seen]
    return not bad, bad


def r4_min_area(p: PlanModel):
    m = SPEC["R4"]["min_area_m2"]
    bad = [f"{r.name} {r.poly.area:.1f} m²" for r in p.rooms if r.type in HABITABLE and r.poly.area < m]
    return not bad, bad


def _inside(poly, pt: Point) -> Point:
    """A point just inside the room nearest to pt (door points sit in the wall)."""
    core = poly.buffer(-0.05)
    core = core if not core.is_empty else poly
    return pt if core.contains(pt) else nearest_points(core, pt)[0]


def _walk(poly, a: Point, b: Point) -> tuple[float, list]:
    """Shortest walk from a to b inside poly, as (length, waypoints). Straight line if it stays
    inside (convex rooms: almost always); otherwise the exact visibility-graph path on a slightly
    simplified outline."""
    room = poly.buffer(0.02)
    if room.covers(LineString([a, b])):
        return a.distance(b), [(a.x, a.y), (b.x, b.y)]
    L, way = shortest_path(room.simplify(0.05), (a.x, a.y), (b.x, b.y))
    if math.isinf(L):
        return a.distance(b), [(a.x, a.y), (b.x, b.y)]
    return L, [tuple(w) for w in way]


def escape_routes(p: PlanModel) -> dict[str, tuple[float, list]]:
    """For each indoor room: (walking distance to the nearest entrance door, the route as points).
    The route runs from the room's centre through doors and open-plan seams, and inside every room
    it is the exact shortest path within that room's polygon (geometry layer)."""
    rooms = {r.name: r for r in p.rooms}
    openings = [(a, b, pt) for a, b, pt in p.doors + p.open_links if pt is not None]
    edges = {}
    for name, r in rooms.items():
        if r.poly.is_empty:
            continue
        here = [(f"o{k}", pt) for k, (a, b, pt) in enumerate(openings) if name in (a, b)]
        pts = [(f"c:{name}", r.poly.representative_point())] + here
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (u, pu), (v, pv) = pts[i], pts[j]
                L, way = _walk(r.poly, _inside(r.poly, pu), _inside(r.poly, pv))
                way = [(pu.x, pu.y)] + way + [(pv.x, pv.y)]
                edges.setdefault(u, []).append((v, L, way))
                edges.setdefault(v, []).append((u, L, way[::-1]))
    out = {"OUTSIDE"} | p.outside_rooms
    exits = {f"o{k}" for k, (a, b, _) in enumerate(openings) if a in out or b in out}
    dist, prev = {e: 0.0 for e in exits}, {}
    pq = [(0.0, e) for e in exits]
    while pq:                                   # multi-source Dijkstra from the entrance doors
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        for v, w, way in edges.get(u, []):
            if d + w < dist.get(v, math.inf):
                dist[v] = d + w
                prev[v] = (u, way)
                heapq.heappush(pq, (d + w, v))
    routes = {}
    for name, r in rooms.items():
        if r.type == "outdoor":
            continue
        node = f"c:{name}"
        if node not in dist:
            routes[name] = (math.inf, [])
            continue
        path = []
        while node in prev:                     # walk back from the room to the entrance
            u, way = prev[node]
            path += way[::-1]
            node = u
        routes[name] = (dist[f"c:{name}"], path)
    return routes


def escape_distances(p: PlanModel) -> dict[str, float]:
    return {name: d for name, (d, _) in escape_routes(p).items()}


def r5_escape(p: PlanModel):
    m = SPEC["R5"]["max_m"]
    d = escape_distances(p)
    bad = [f"{n} {v:.1f} m" for n, v in d.items() if v > m]
    return not bad, bad


RULES = {"R1": r1_windows, "R2": r2_wet_kitchen, "R3": r3_reachable, "R4": r4_min_area, "R5": r5_escape}


def check_all(p: PlanModel) -> dict:
    out = {}
    for rid, fn in RULES.items():
        ok, details = fn(p)
        out[rid] = {"pass": ok, "details": details}
    return out
