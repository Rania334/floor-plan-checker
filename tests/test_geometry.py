"""Each test answers one question with numbers you can check by hand."""
import math

import pytest
from shapely.geometry import LineString, Point, Polygon

from plancheck.geometry import (
    adjacent,
    box,
    door_connects,
    door_on_wall,
    encloses,
    shared_wall_length,
    shared_wall_length_exact,
    shortest_path,
    shortest_path_length,
)


# --- the five starter tests ------------------------------------------------- #
def test_shared_wall():
    assert shared_wall_length(box(0, 0, 4, 4), box(4, 0, 8, 4)) == pytest.approx(4)


def test_corner_touch_is_not_adjacent():
    a, b = box(0, 0, 4, 4), box(4, 4, 8, 8)
    assert a.touches(b)          # shapely says they touch
    assert not adjacent(a, b)    # but there is no shared wall


def test_enclosure():
    assert encloses(box(0, 0, 10, 10), box(2, 2, 4, 4))
    assert not encloses(box(0, 0, 10, 10), box(8, 8, 12, 12))


def test_invalid_polygon_is_caught():
    bowtie = Polygon([(0, 0), (4, 4), (4, 0), (0, 4)])
    assert not bowtie.is_valid   # verification layer should reject this


def test_path_goes_around_wall():
    free = box(0, 0, 10, 10).difference(box(4, 0, 5, 8))
    expected = math.hypot(3, 7) + 1 + math.hypot(4, 7)   # about 16.68
    assert shortest_path_length(free, (1, 1), (9, 1)) == pytest.approx(expected)


# --- segment method agrees with the exact method on clean input ------------- #
@pytest.mark.parametrize(
    "a, b, expected",
    [
        (box(0, 0, 4, 4), box(4, 0, 8, 4), 4),    # full shared wall
        (box(0, 0, 4, 4), box(4, 2, 8, 10), 2),   # partial overlap
        (box(0, 0, 4, 4), box(4, 4, 8, 8), 0),    # corner only
        (box(0, 0, 4, 4), box(5, 0, 8, 4), 0),    # apart
        (box(0, 0, 10, 4), box(2, 4, 5, 9), 3),   # T-junction: short room on long one
    ],
)
def test_segment_method_matches_exact(a, b, expected):
    assert shared_wall_length_exact(a, b) == pytest.approx(expected)
    assert shared_wall_length(a, b) == pytest.approx(expected)


# --- why you need a tolerance ----------------------------------------------- #
def test_tiny_gap_breaks_exact_method():
    a, b = box(0, 0, 4, 4), box(4.001, 0, 8, 4)        # 1 mm gap, typical VLM noise
    assert shared_wall_length_exact(a, b) == 0          # exact: "not adjacent" - wrong
    assert not adjacent(a, b, tol=0)
    assert shared_wall_length(a, b, tol=0.05) == pytest.approx(4)
    assert adjacent(a, b, tol=0.05)                     # tolerant: right


def test_tolerance_does_not_bridge_a_corridor():
    a, b = box(0, 0, 4, 4), box(5.2, 0, 8, 4)           # 1.2 m corridor in between
    assert not adjacent(a, b, tol=0.05)


def test_corner_touch_stays_non_adjacent_with_tolerance():
    a, b = box(0, 0, 4, 4), box(4.01, 4.01, 8, 8)
    assert shared_wall_length(a, b, tol=0.05) == pytest.approx(0)


def test_slightly_rotated_wall_still_counts():
    # b's left wall leans by 0.02 m over 4 m (~0.3 deg), like a sloppy extraction
    a = box(0, 0, 4, 4)
    b = Polygon([(4.0, 0), (8, 0), (8, 4), (4.02, 4)])
    assert shared_wall_length(a, b, tol=0.05) == pytest.approx(4, abs=0.01)


# --- room with a hole (e.g. a structural column / light well) --------------- #
def test_room_with_hole():
    room = box(0, 0, 10, 10).difference(box(4, 4, 6, 6))
    assert room.is_valid
    assert len(room.interiors) == 1
    assert room.area == pytest.approx(96)
    assert not room.contains(Point(5, 5))                 # the hole is not "in" the room
    assert not encloses(room, box(3, 3, 5, 5))            # furniture overlapping the column

    length, path = shortest_path(room, (1, 5), (9, 5))    # must go around the column
    assert length == pytest.approx(2 * math.hypot(3, 1) + 2)   # about 8.32
    assert len(path) == 4                                 # start, 2 column corners, end


# --- doors ------------------------------------------------------------------ #
A, B = box(0, 0, 4, 4), box(4, 0, 8, 4)


def test_door_in_shared_wall_connects_both_rooms():
    door = LineString([(4, 1.5), (4, 2.5)])
    assert door_connects(door, A, B)


def test_door_in_outer_wall_touches_one_room_only():
    door = LineString([(1, 0), (2, 0)])                   # in A's bottom wall
    assert door_on_wall(door, A)
    assert not door_connects(door, A, B)


def test_floating_door_touches_no_wall():
    door = LineString([(2, 1.5), (2, 2.5)])               # middle of room A
    assert not door_on_wall(door, A)
    assert not door_on_wall(door, B)


def test_door_running_past_wall_end_is_rejected():
    door = LineString([(4, 3.5), (4, 4.8)])               # sticks 0.8 m beyond the wall
    assert not door_connects(door, A, B)


def test_unreachable_target():
    free = box(0, 0, 10, 10).difference(box(4, -1, 5, 11))  # wall cuts space in two
    assert shortest_path_length(free, (1, 1), (9, 1)) == math.inf
