"""Do CubiCasa annotators label sauna rooms as saunas? Test the room label against the
annotators' OWN furniture: a room containing an annotated sauna stove is a sauna.

    python -m scripts.sauna_label_check
SVG transforms (matrix/translate/scale/rotate) are composed from the root down, because
furniture is placed with transforms while room polygons are not.
"""
from __future__ import annotations

import collections
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from shapely.geometry import Point, Polygon

NS = "{http://www.w3.org/2000/svg}"
SRC = Path("data/raw/cubicasa5k")


def _mul(A, B):   # 2D affine as (a,b,c,d,e,f): x' = a x + c y + e, y' = b x + d y + f
    a, b, c, d, e, f = A
    g, h, i, j, k, l = B
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * l + e, b * k + d * l + f)


def _parse(t: str | None):
    M = (1, 0, 0, 1, 0, 0)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", t or ""):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        if name == "matrix":
            T = tuple(v)
        elif name == "translate":
            T = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale":
            T = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            r = math.radians(v[0])
            T = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0)
        else:
            continue
        M = _mul(M, T)
    return M


def _pts(el, M):
    nums = [float(x) for x in el.get("points", "").replace(",", " ").split()]
    a, b, c, d, e, f = M
    return [(a * x + c * y + e, b * x + d * y + f) for x, y in zip(nums[0::2], nums[1::2])]


def stove_points(svg: Path) -> list:
    """Centres of every annotated sauna stove, in SVG (= F1_scaled pixel) coordinates."""
    pts = []

    def walk(el, M):
        M = _mul(M, _parse(el.get("transform")))
        if el.tag == NS + "g" and "SaunaStove" in el.get("class", ""):
            poly = next((x for x in el.iter(NS + "polygon")), None)
            if poly is not None:
                pts.append(Polygon(_pts(poly, M)).buffer(0).centroid)
            return
        for ch in el:
            walk(ch, M)

    walk(ET.parse(svg).getroot(), (1, 0, 0, 1, 0, 0))
    return pts


def scan(svg: Path):
    rooms, stoves = [], []

    def walk(el, M):
        M = _mul(M, _parse(el.get("transform")))
        cls = el.get("class", "")
        if el.tag == NS + "g" and cls.startswith("Space "):
            poly = next((ch for ch in el if ch.tag == NS + "polygon"), None)
            if poly is not None:
                p = Polygon(_pts(poly, M)).buffer(0)
                if p.area > 0:
                    rooms.append((cls[6:], p))
        if el.tag == NS + "g" and "SaunaStove" in cls:
            poly = next((x for x in el.iter(NS + "polygon")), None)
            if poly is not None:
                stoves.append(Polygon(_pts(poly, M)).buffer(0).centroid)
        for ch in el:
            walk(ch, M)

    walk(ET.parse(svg).getroot(), (1, 0, 0, 1, 0, 0))
    saunas = set()
    for s in stoves:
        inside = [i for i, (_, r) in enumerate(rooms) if r.covers(Point(s))]
        if inside:
            saunas.add(min(inside, key=lambda i: rooms[i][1].area))
    return [rooms[i][0] for i in saunas], len(stoves), len(stoves) - len(saunas)


if __name__ == "__main__":
    labels, plans_with, stoves, orphan = collections.Counter(), 0, 0, 0
    files = sorted(SRC.glob("high_quality_architectural_*/model.svg"))
    for f in files:
        cls, n, o = scan(f)
        stoves += n
        orphan += o
        plans_with += bool(cls)
        labels.update(cls)
    n = sum(labels.values())
    print(f"{len(files)} plans; {stoves} annotated sauna stoves; {plans_with} plans with a stove inside a room "
          f"({orphan} stoves outside any room or sharing one)")
    for k, v in labels.most_common():
        print(f"  sauna room labelled {k!r}: {v} of {n} ({100 * v / n:.0f}%)")
