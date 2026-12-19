"""The geometry layer checks the generator.

Two kinds of guarantees:
  * always: valid, non-overlapping rooms that tile the outline; doors sit in real walls
  * clean plans are logical (everything opens onto the hall/living);
    planted violations are really there, and nothing else is broken.
"""
from collections import Counter, deque

import pytest
from PIL import Image
from shapely.ops import unary_union

from plancheck.generate import generate_plan
from plancheck.geometry import box, door_connects, door_on_wall
from plancheck.render import render
from plancheck.schema import OUTSIDE, Plan

SEEDS = range(60)


@pytest.fixture(scope="module", params=SEEDS)
def plan(request) -> Plan:
    return generate_plan(request.param)


def planted_rooms(plan, kind):
    return {r for p in plan.planted if p.kind == kind for r in p.rooms}


def neighbours(plan):
    nb = {r.id: set() for r in plan.rooms}
    for d in plan.doors:
        a, b = d.rooms
        if b != OUTSIDE:
            nb[a].add(b)
            nb[b].add(a)
    return nb


# --- geometry is always valid ---------------------------------------------- #
def test_rooms_are_valid_polygons(plan):
    assert all(r.shape.is_valid for r in plan.rooms)


def test_rooms_do_not_overlap(plan):
    shapes = [r.shape for r in plan.rooms]
    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            assert shapes[i].intersection(shapes[j]).area < 1e-9, (plan.rooms[i].name, plan.rooms[j].name)


def test_rooms_tile_the_outline(plan):
    union = unary_union([r.shape for r in plan.rooms])
    assert union.symmetric_difference(box(0, 0, plan.width, plan.height)).area < 1e-9


def test_every_door_sits_in_the_wall_it_claims(plan):
    outline = box(0, 0, plan.width, plan.height)
    for d in plan.doors:
        a, b = d.rooms
        if b == OUTSIDE:
            assert door_on_wall(d.line, plan.room(a).shape) and door_on_wall(d.line, outline)
        else:
            assert door_connects(d.line, plan.room(a).shape, plan.room(b).shape), d.id
        assert d.line.length == pytest.approx(0.9, abs=0.01)


def test_one_of_each_core_type_and_unique_names(plan):
    types = Counter(r.type for r in plan.rooms)
    assert types["living"] == types["kitchen"] == types["bathroom"] == types["hall"] == 1
    assert types["bedroom"] >= 1
    assert len({r.name for r in plan.rooms}) == len(plan.rooms)


def test_exactly_one_exit_from_hall_or_living(plan):
    assert len(plan.exits) == 1
    assert plan.room(plan.exits[0].rooms[0]).type in ("hall", "living")


def test_json_roundtrip(plan):
    assert Plan.model_validate_json(plan.model_dump_json()) == plan


# --- logic: clean unless planted ------------------------------------------- #
def test_printed_areas(plan):
    wrong = planted_rooms(plan, "area_label_mismatch")
    for r in plan.rooms:
        diff = abs(r.area_label - r.shape.area)
        if r.id in wrong:
            assert diff >= 1.5          # planted: clearly wrong
        else:
            assert diff <= 0.05 + 1e-9  # rounding only (9.75 prints as 9.7 or 9.8)


def test_reachability(plan):
    nb = neighbours(plan)
    start = plan.exits[0].rooms[0]
    seen, q = {start}, deque([start])
    while q:
        for n in nb[q.popleft()] - seen:
            seen.add(n)
            q.append(n)
    assert set(nb) - seen == planted_rooms(plan, "unreachable_room")


def test_private_rooms_open_onto_circulation(plan):
    """Bedrooms, bath and storage open onto the hall, except where a violation was planted."""
    nb = neighbours(plan)
    t = {r.id: r.type for r in plan.rooms}
    exempt = planted_rooms(plan, "unreachable_room") | {
        p.rooms[0] for p in plan.planted if p.kind == "bedroom_through_bedroom"}
    for rid, typ in t.items():
        if typ in ("bedroom", "bathroom", "storage") and rid not in exempt:
            assert any(t[n] == "hall" for n in nb[rid]), (plan.id, plan.room(rid).name)


def test_bath_kitchen_door_only_when_planted(plan):
    nb = neighbours(plan)
    bath = next(r.id for r in plan.rooms if r.type == "bathroom")
    kitchen = next(r.id for r in plan.rooms if r.type == "kitchen")
    assert (kitchen in nb[bath]) == any(p.kind == "bath_opens_to_kitchen" for p in plan.planted)


def test_bedroom_through_bedroom_is_real(plan):
    nb = neighbours(plan)
    t = {r.id: r.type for r in plan.rooms}
    for p in plan.planted:
        if p.kind == "bedroom_through_bedroom":
            a, b = p.rooms
            assert nb[a] == {b} and t[b] == "bedroom"


# --- the dataset as a whole -------------------------------------------------- #
def test_violations_are_a_minority_and_varied():
    plans = [generate_plan(s) for s in SEEDS]
    kinds = Counter(p.kind for pl in plans for p in pl.planted)
    clean = sum(not pl.planted for pl in plans)
    assert 0.3 * len(plans) <= clean <= 0.7 * len(plans)
    assert len(kinds) == 4                      # every violation kind shows up
    assert all(len(pl.planted) <= 1 for pl in plans)


def test_same_seed_same_plan():
    assert generate_plan(7) == generate_plan(7)
    assert generate_plan(7) != generate_plan(8)


def test_render_png_size_matches_metadata(tmp_path):
    p = generate_plan(0)
    info = render(p, tmp_path / "p.png", px_per_m=50)
    with Image.open(tmp_path / "p.png") as im:
        assert im.size == (info.width_px, info.height_px)
    assert info.to_px(0, p.height, p.height) == pytest.approx((info.margin_m * 50, info.margin_m * 50))
