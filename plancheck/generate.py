"""Synthetic floor-plan generator: realistic layout + planted violations.

Layout (before a random mirror / rotation):

    +---------+--------+-----------+--------+
    |         | room   | room      | room   |      top strip
    | LIVING  +--------+-----------+--------+
    |         |  HALL (corridor 1.4 m)       |EXIT?
    |---------+--------+-----------+--------+
    | KITCHEN?| room   | room      | room   |      bottom strip
    +---------+--------+-----------+--------+

Clean rules the generator always follows:
  * every bedroom / bath / storage / strip-kitchen opens onto the HALL
  * the HALL opens onto LIVING; a kitchen in the living block opens onto LIVING
  * the exit is from the HALL or LIVING
Then, with probability p_violation, exactly one violation is planted and
recorded in plan.planted, so evaluation knows the right answer.

Usage:  python -m plancheck.generate --n 30 --seed 0 --out data/plans
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from shapely.geometry import LineString, Polygon

from .geometry import box
from .schema import OUTSIDE, Door, Plan, Planted, Room

MIN_SIDE = 2.4                    # no room narrower than 2.4 m
CORRIDOR_W = 1.4
DOOR_W = 0.9
MIN_WALL_FOR_DOOR = DOOR_W + 0.4  # need 20 cm of wall either side of a door

Rect = tuple[float, float, float, float]
NAMES = {"living": "LIVING", "kitchen": "KITCHEN", "bathroom": "BATH", "storage": "STORAGE", "hall": "HALL"}


def _area(r: Rect) -> float:
    return (r[2] - r[0]) * (r[3] - r[1])


def _split_strip(x0: float, x1: float, y0: float, y1: float, k: int, rng: random.Random) -> list[Rect]:
    """Cut the strip [x0,x1] x [y0,y1] into k rooms side by side, each >= MIN_SIDE wide."""
    L = x1 - x0
    k = max(1, min(k, int(L // MIN_SIDE)))
    weights = [rng.random() + 0.3 for _ in range(k)]
    extra = L - k * MIN_SIDE
    cuts, acc = [x0], x0
    for w in weights[:-1]:
        acc = round(acc + MIN_SIDE + extra * w / sum(weights), 1)
        cuts.append(acc)
    cuts.append(x1)
    return [(cuts[i], y0, cuts[i + 1], y1) for i in range(k)]


def _longest_straight_shared(a: Polygon, b: Polygon) -> LineString | None:
    """Longest straight 2-point piece of a.boundary ∩ b.boundary (exact coords only)."""
    inter = a.boundary.intersection(b.boundary)
    segs = []
    for g in getattr(inter, "geoms", [inter]):
        if isinstance(g, LineString) and g.length > 0:
            c = list(g.coords)
            segs += [LineString([c[i], c[i + 1]]) for i in range(len(c) - 1)]
    return max(segs, key=lambda s: s.length) if segs else None


def _place_door(seg: LineString, rng: random.Random):
    (px, py), (qx, qy) = seg.coords[0], seg.coords[-1]
    L = seg.length
    t0 = rng.uniform(0.2, L - 0.2 - DOOR_W)
    at = lambda t: (round(px + (qx - px) * t / L, 3), round(py + (qy - py) * t / L, 3))
    return at(t0), at(t0 + DOOR_W)


def _try_build(rng: random.Random, plan_id: str, p_violation: float) -> Plan | None:
    W, H = round(rng.uniform(11, 18), 1), round(rng.uniform(8, 12), 1)
    xl = max(4.0, round(rng.uniform(0.3, 0.42) * W, 1))           # living block width
    yc = round(rng.uniform(2.8, H - CORRIDOR_W - 2.8), 1)         # corridor bottom
    yt = round(yc + CORRIDOR_W, 1)                                # corridor top

    types: list[str] = []
    rects: list[Rect] = []

    def add(t: str, r: Rect) -> int:
        types.append(t)
        rects.append(r)
        return len(rects) - 1

    # 1. living block (+ optional kitchen), always spanning the corridor's end
    hall = add("hall", (xl, yc, W, yt))
    kitchen, kitchen_in_living_block = None, False
    sides = [s for s, ok in (("top", H - yt >= 3.0), ("bottom", yc >= 3.0)) if ok]
    if sides and rng.random() < 0.6:
        kitchen_in_living_block = True
        if rng.choice(sides) == "top":
            ky = round(rng.uniform(max(yt, H - 4.5), H - 3.0), 1)
            living, kitchen = add("living", (0, 0, xl, ky)), add("kitchen", (0, ky, xl, H))
        else:
            ky = round(rng.uniform(3.0, min(yc, 4.5)), 1)
            living, kitchen = add("living", (0, ky, xl, H)), add("kitchen", (0, 0, xl, ky))
    else:
        living = add("living", (0, 0, xl, H))

    # 2. strips on both sides of the corridor
    kmax = max(2, min(4, int((W - xl) // MIN_SIDE)))
    slots = (_split_strip(xl, W, yt, H, rng.randint(2, kmax), rng)
             + _split_strip(xl, W, 0, yc, rng.randint(2, kmax), rng))
    slot_type: list[str | None] = [None] * len(slots)
    by_area = sorted(range(len(slots)), key=lambda i: _area(slots[i]))
    slot_type[by_area[0]] = "bathroom"
    if kitchen is None:   # kitchen goes in a strip slot right next to the living room
        near = [i for i in range(len(slots)) if slots[i][0] == xl and slot_type[i] is None]
        slot_type[rng.choice(near)] = "kitchen"
    has_storage = False
    for i in by_area:
        if slot_type[i] is None:
            if not has_storage and _area(slots[i]) < 7 and rng.random() < 0.5:
                slot_type[i], has_storage = "storage", True
            else:
                slot_type[i] = "bedroom"
    if "bedroom" not in slot_type:
        return None
    for t, r in zip(slot_type, slots):
        idx = add(t, r)
        if t == "kitchen":
            kitchen = idx

    # 3. clean doors
    shapes = [box(*r) for r in rects]
    doors: list[list] = []   # [i, j | OUTSIDE, segment]

    def add_door(i: int, j: int) -> bool:
        seg = _longest_straight_shared(shapes[i], shapes[j])
        if seg is None or seg.length < MIN_WALL_FOR_DOOR:
            return False
        doors.append([i, j, _place_door(seg, rng)])
        return True

    for i, t in enumerate(types):
        if t == "hall":
            continue
        target = living if (i == kitchen and kitchen_in_living_block) else hall
        if not add_door(i, target):
            return None

    exit_from = hall if rng.random() < 0.5 else living
    seg = _longest_straight_shared(shapes[exit_from], box(0, 0, W, H))
    doors.append([exit_from, OUTSIDE, _place_door(seg, rng)])

    # 4. maybe plant exactly one violation
    planted: list[tuple[str, list[int]]] = []
    area_delta: dict[int, float] = {}
    if rng.random() < p_violation:
        kinds = ["bath_opens_to_kitchen", "bedroom_through_bedroom", "unreachable_room", "area_label_mismatch"]
        rng.shuffle(kinds)
        bath = types.index("bathroom")
        beds = [i for i, t in enumerate(types) if t == "bedroom"]
        for kind in kinds:
            if kind == "bath_opens_to_kitchen" and add_door(bath, kitchen):
                planted.append((kind, [bath, kitchen]))
            elif kind == "bedroom_through_bedroom":
                pairs = [(a, b) for a in beds for b in beds if a != b
                         and (s := _longest_straight_shared(shapes[a], shapes[b])) and s.length >= MIN_WALL_FOR_DOOR]
                if pairs:
                    a, b = rng.choice(pairs)          # a loses its hall door, gets a door into b
                    doors[:] = [d for d in doors if not (a in d[:2] and hall in d[:2])]
                    add_door(a, b)
                    planted.append((kind, [a, b]))
            elif kind == "unreachable_room":
                cands = [i for i, t in enumerate(types) if t in ("bedroom", "storage")]
                i = rng.choice(cands)
                doors[:] = [d for d in doors if i not in d[:2]]
                planted.append((kind, [i]))
            elif kind == "area_label_mismatch":
                i = rng.choice([k for k, t in enumerate(types) if t != "hall"])
                area_delta[i] = rng.choice([-1, 1]) * round(rng.uniform(1.5, 3.5), 1)
                if shapes[i].area + area_delta[i] < 1:
                    area_delta[i] = abs(area_delta[i])
                planted.append((kind, [i]))
            if planted:
                break

    # 5. random mirror / rotation so the hall is not always horizontal
    mx, my, tr = rng.random() < 0.5, rng.random() < 0.5, rng.random() < 0.35

    def T(x: float, y: float) -> tuple[float, float]:
        if mx:
            x = W - x
        if my:
            y = H - y
        if tr:
            x, y = y, x
        return round(x, 3), round(y, 3)

    rects2 = []
    for x0, y0, x1, y1 in rects:
        (a, b), (c, d) = T(x0, y0), T(x1, y1)
        rects2.append((min(a, c), min(b, d), max(a, c), max(b, d)))

    # 6. ids/names in reading order (top-to-bottom, left-to-right)
    order = sorted(range(len(rects2)), key=lambda i: (-rects2[i][3], rects2[i][0]))
    rid = {old: f"R{k + 1}" for k, old in enumerate(order)}
    rooms, bed = [], 0
    for old in order:
        t = types[old]
        if t == "bedroom":
            bed += 1
        s = box(*rects2[old])
        rooms.append(Room(
            id=rid[old], name=f"BEDROOM {bed}" if t == "bedroom" else NAMES[t], type=t,
            polygon=[(x, y) for x, y in list(s.exterior.coords)[:-1]],
            area_label=round(s.area + area_delta.get(old, 0.0), 1),
        ))
    door_objs = [
        Door(id=f"D{k + 1}", segment=(T(*seg[0]), T(*seg[1])),
             rooms=(rid[i], OUTSIDE if j == OUTSIDE else rid[j]))
        for k, (i, j, seg) in enumerate(doors)
    ]
    W2, H2 = (H, W) if tr else (W, H)
    return Plan(id=plan_id, width=W2, height=H2, rooms=rooms, doors=door_objs,
                planted=[Planted(kind=k, rooms=[rid[i] for i in idx]) for k, idx in planted])


def generate_plan(seed: int, plan_id: str | None = None, p_violation: float = 0.5) -> Plan:
    rng = random.Random(seed)
    for _ in range(100):
        plan = _try_build(rng, plan_id or f"plan_{seed:03d}", p_violation)
        if plan is not None:
            return plan
    raise RuntimeError(f"could not build a valid plan for seed {seed}")


def main() -> None:
    from .render import render

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/plans")
    ap.add_argument("--ppm", type=float, default=100, help="pixels per metre")
    ap.add_argument("--p-violation", type=float, default=0.5)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("plan_*.*")):
        old.unlink()
    kinds: Counter = Counter()
    for k in range(args.n):
        plan = generate_plan(args.seed + k, plan_id=f"plan_{k:03d}", p_violation=args.p_violation)
        plan.render = render(plan, out / f"{plan.id}.png", px_per_m=args.ppm)
        (out / f"{plan.id}.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        tag = ", ".join(f"{p.kind}{p.rooms}" for p in plan.planted) or "clean"
        kinds.update([p.kind for p in plan.planted] or ["clean"])
        print(f"{plan.id}: {plan.width}x{plan.height} m, {len(plan.rooms)} rooms, {len(plan.doors)} doors -> {tag}")
    print("\nsummary:", dict(kinds))


if __name__ == "__main__":
    main()
