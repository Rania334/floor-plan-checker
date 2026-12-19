"""Geometry layer: deterministic, exact checks on polygons.

Everything here is pure Shapely + math. No VLM, no I/O. Every function is
small enough to verify by hand, which is the point.

Units are metres throughout.
"""
from __future__ import annotations

import heapq
import math
from typing import Iterable

from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

EPS = 1e-9


def box(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


# --------------------------------------------------------------------------- #
# Edges
# --------------------------------------------------------------------------- #
Segment = tuple[tuple[float, float], tuple[float, float]]


def _rings(poly: Polygon):
    yield poly.exterior
    yield from poly.interiors


def edges(poly: Polygon) -> list[Segment]:
    """All boundary segments, exterior and holes."""
    out: list[Segment] = []
    for ring in _rings(poly):
        c = list(ring.coords)
        out += [(c[i], c[i + 1]) for i in range(len(c) - 1) if c[i] != c[i + 1]]
    return out


def _collinear_overlap(s1: Segment, s2: Segment, tol: float, sin_tol: float) -> float:
    """Length along s1 that s2 runs alongside it (parallel, within tol)."""
    (ax, ay), (bx, by) = s1
    L1 = math.hypot(bx - ax, by - ay)
    if L1 < EPS:
        return 0.0
    ux, uy = (bx - ax) / L1, (by - ay) / L1

    (px, py), (qx, qy) = s2
    L2 = math.hypot(qx - px, qy - py)
    if L2 < EPS:
        return 0.0
    vx, vy = (qx - px) / L2, (qy - py) / L2

    # 1. parallel?  |u x v| = sin(angle between them)
    if abs(ux * vy - uy * vx) > sin_tol:
        return 0.0
    # 2. close? perpendicular offset of both s2 endpoints from s1's line
    off_p = abs(ux * (py - ay) - uy * (px - ax))
    off_q = abs(ux * (qy - ay) - uy * (qx - ax))
    if max(off_p, off_q) > tol:
        return 0.0
    # 3. overlap of the projections onto s1's direction
    tp = ux * (px - ax) + uy * (py - ay)
    tq = ux * (qx - ax) + uy * (qy - ay)
    lo, hi = max(0.0, min(tp, tq)), min(L1, max(tp, tq))
    return max(0.0, hi - lo)


def shared_wall_length(a: Polygon, b: Polygon, tol: float = 0.0, angle_tol_deg: float = 2.0) -> float:
    """Length of wall that a and b share.

    tol=0 gives the exact answer (same as a.boundary ∩ b.boundary for clean input).
    tol>0 tolerates small gaps/misalignments, which is what VLM-extracted or
    pixel-snapped coordinates always have. Corner contacts give 0 at any tol,
    because the projections of the touching edges only meet at a point.
    """
    tol = max(tol, EPS)
    sin_tol = math.sin(math.radians(angle_tol_deg))
    return sum(_collinear_overlap(e1, e2, tol, sin_tol) for e1 in edges(a) for e2 in edges(b))


def shared_wall_length_exact(a: Polygon, b: Polygon) -> float:
    """Reference implementation, only correct on exact coordinates."""
    return a.boundary.intersection(b.boundary).length


def adjacent(a: Polygon, b: Polygon, min_len: float = 0.5, tol: float = 0.0) -> bool:
    return shared_wall_length(a, b, tol=tol) >= min_len


# --------------------------------------------------------------------------- #
# Enclosure & doors
# --------------------------------------------------------------------------- #
def encloses(outer: Polygon, inner: BaseGeometry, tol: float = 0.0) -> bool:
    return outer.buffer(tol).covers(inner) if tol > 0 else outer.covers(inner)


def door_on_wall(door: LineString, room: Polygon, tol: float = 0.05) -> bool:
    """A door sits in a room's wall if the whole door segment lies on its boundary."""
    return room.boundary.buffer(tol).covers(door)


def door_connects(door: LineString, a: Polygon, b: Polygon, tol: float = 0.05) -> bool:
    return door_on_wall(door, a, tol) and door_on_wall(door, b, tol)


# --------------------------------------------------------------------------- #
# Shortest path (visibility graph + Dijkstra)
# --------------------------------------------------------------------------- #
def _polys(g: BaseGeometry) -> Iterable[Polygon]:
    if isinstance(g, Polygon):
        yield g
    elif isinstance(g, MultiPolygon):
        yield from g.geoms
    else:
        yield from (p for p in getattr(g, "geoms", []) if isinstance(p, Polygon))


def shortest_path(free: BaseGeometry, start, end) -> tuple[float, list[tuple[float, float]]]:
    """Euclidean shortest path through `free` space.

    In a polygonal domain the shortest path only bends at polygon vertices,
    so we build the visibility graph over {start, end, all vertices} and run
    Dijkstra. O(n^3) via Shapely, fine for floor plans with <~200 vertices.
    Returns (length, waypoints); (inf, []) if unreachable.
    """
    safe = free.buffer(EPS)
    if not (safe.covers(Point(start)) and safe.covers(Point(end))):
        return math.inf, []

    pts = [tuple(start), tuple(end)]
    for p in _polys(free):
        for ring in _rings(p):
            pts += list(ring.coords)[:-1]

    n = len(pts)
    dist = [math.inf] * n
    prev = [-1] * n
    dist[0] = 0.0
    heap = [(0.0, 0)]
    visible: dict[tuple[int, int], bool] = {}

    def sees(i, j):
        k = (min(i, j), max(i, j))
        if k not in visible:
            visible[k] = safe.covers(LineString([pts[i], pts[j]]))
        return visible[k]

    while heap:
        d, i = heapq.heappop(heap)
        if i == 1:
            path, k = [], 1
            while k != -1:
                path.append(pts[k])
                k = prev[k]
            return d, path[::-1]
        if d > dist[i]:
            continue
        for j in range(n):
            if j != i and sees(i, j):
                nd = d + math.dist(pts[i], pts[j])
                if nd < dist[j] - EPS:
                    dist[j], prev[j] = nd, i
                    heapq.heappush(heap, (nd, j))
    return math.inf, []


def shortest_path_length(free: BaseGeometry, start, end) -> float:
    return shortest_path(free, start, end)[0]
