"""Verification, rules, scoring and the LangGraph routing, without calling any model.

A hand-made extraction of a 2-room flat (pixels, 100 px = 1 m):
  Room  (0,0)-(400,300)    12 m², window on the left wall, entrance door in its bottom wall
  Bath  (410,0)-(600,300)  5.7 m², door to Room in the shared wall
"""
from __future__ import annotations

import plancheck.pipeline as pl
from plancheck.extract import Extraction, XDoor, XRoom, XWindow
from plancheck.planmodel import PlanModel, Room
from plancheck.rules import check_all, escape_distances
from plancheck.score import score
from plancheck.verify import to_planmodel, verify
from shapely.geometry import Point, box


def _ex(**over) -> Extraction:
    d = dict(
        rooms=[XRoom(name="Room", type="bedroom", polygon=[[0, 0], [400, 0], [400, 300], [0, 300]], printed_area_m2=12.0),
               XRoom(name="Bath", type="bathroom", polygon=[[410, 0], [600, 0], [600, 300], [410, 300]], printed_area_m2=None)],
        doors=[XDoor(between=["Room", "Bath"], at=[405, 150]), XDoor(between=["Room", "OUTSIDE"], at=[200, 305])],
        windows=[XWindow(room="Room", at=[-5, 150])],
        notes="")
    d.update(over)
    return Extraction(**d)


def test_clean_extraction_verifies():
    assert verify(_ex(), (700, 400)) == []


def test_verification_catches_each_problem():
    bad = _ex(rooms=[XRoom(name="Room", type="bedroom", polygon=[[0, 0], [400, 0], [400, 300], [0, 300]], printed_area_m2=20.0),
                     XRoom(name="Bath", type="bathroom", polygon=[[300, 0], [600, 0], [600, 300], [300, 300]], printed_area_m2=None)],
              doors=[XDoor(between=["Room", "Kitchen"], at=[405, 150])])
    issues = " | ".join(verify(bad, (700, 400)))
    assert "prints 20 m²" in issues                     # area vs printed area
    assert "overlap" in issues                           # rooms overlap
    assert "not in the room list" in issues              # door names a room that does not exist
    assert "no entrance" in issues


def test_rules_on_extraction():
    res = check_all(to_planmodel(_ex()))
    assert all(r["pass"] for r in res.values()), res
    no_window = check_all(to_planmodel(_ex(windows=[])))
    assert not no_window["R1"]["pass"] and no_window["R1"]["details"] == ["Room"]


def test_escape_distance_goes_around_a_wall():
    # L-shaped hall: the straight line from its far end to the door leaves the room, the walk does not
    hall = Room("Hall", "hall", box(0, 0, 1, 5).union(box(0, 4, 5, 5)))
    door = Point(5.0, 4.5)                                   # end of the horizontal arm
    p = PlanModel([hall], doors=[("Hall", "OUTSIDE", door)])
    c = hall.poly.representative_point()
    assert c.y < 4                                           # the centre point is in the vertical arm
    d = escape_distances(p)["Hall"]
    corner = Point(1, 4)                                     # the walk must bend around this corner
    around = c.distance(corner) + corner.distance(Point(4.95, 4.5))
    assert d > c.distance(door) + 0.3                        # longer than the straight line through the wall
    assert abs(d - around) < 0.1


def test_score_perfect_and_renamed():
    gt = to_planmodel(_ex())
    s = score(to_planmodel(_ex()), gt)
    assert s["room_recall"] == 1 and s["room_precision"] == 1 and s["door_f1"] == 1
    renamed = _ex()
    renamed.rooms[0].name = "MH"
    renamed.doors = [XDoor(between=["MH", "Bath"], at=[405, 150]), XDoor(between=["MH", "OUTSIDE"], at=[200, 305])]
    renamed.windows = [XWindow(room="MH", at=[-5, 150])]
    assert score(to_planmodel(renamed), gt)["door_f1"] == 1      # matched by geometry, not by name


def test_graph_retries_then_flags(monkeypatch):
    calls = []

    def fake_extract(image, model, effort, previous=None, issues=None):
        calls.append(issues)
        return {"extraction": _ex(doors=[]), "usage": {"input": 1, "output": 1, "cost_usd": 0, "seconds": 0}, "error": None}

    monkeypatch.setattr(pl, "extract", fake_extract)
    monkeypatch.setattr(pl.Image, "open", lambda p: type("I", (), {"size": (700, 400)})())
    s = pl.run("x.png", "fake", max_attempts=2)
    assert len(calls) == 2 and not calls[0] and any("no entrance" in i for i in calls[1])   # retry got the problems
    assert s["status"] == "flagged" and "rules" in s                                              # never silently passed
