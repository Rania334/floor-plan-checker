"""Swiss Dwellings converter on a hand-made flat (metres, WKT) with known answers.

  y=4 +-----------+------+---------+
      |  ROOM     |BATH  | BALCONY |   window W1 sits in the wall between ROOM and BALCONY
      |  (0..4)   |(4..6)| (6.2..8)|   BATH has a TOILET only -> WC; BATH2 has no fixtures -> Bathroom
  y=0 +-----------+------+---------+
  a door joins ROOM and BATH; an entrance door in ROOM's left wall.
"""
from __future__ import annotations

import pandas as pd

from plancheck.swiss import answer_key, load_plan


def _box(x0, y0, x1, y1):
    return f"POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"


def _rows(bath_features):
    rows = [
        ("area", "ROOM", _box(0, 0, 4, 4)),
        ("area", "BATHROOM", _box(4.1, 0, 6, 4)),
        ("area", "BALCONY", _box(6.3, 0, 8, 4)),
        ("separator", "WALL", _box(4, 0, 4.1, 4)),
        ("separator", "WALL", _box(6, 0, 6.3, 4)),
        ("separator", "WALL", _box(-0.2, 0, 0, 4)),
        ("separator", "WALL", _box(0, -0.2, 8, 0)),
        ("opening", "DOOR", _box(4, 1, 4.1, 1.9)),
        ("opening", "ENTRANCE_DOOR", _box(-0.2, 1, 0, 2)),
        ("opening", "WINDOW", _box(6, 2.5, 6.3, 3.5)),
    ] + [("feature", f, _box(5, 3, 5.5, 3.5)) for f in bath_features]
    return pd.DataFrame([{"apartment_id": "toy", "entity_type": t, "entity_subtype": s, "geometry": g}
                         for t, s, g in rows])


def test_toilet_only_room_is_wc():
    k = answer_key(load_plan(_rows(["TOILET"])))
    assert [r["name"] for r in k["rooms"]] == ["Room", "WC", "Balcony"]


def test_room_without_fixtures_stays_bathroom():
    k = answer_key(load_plan(_rows([])))
    assert k["rooms"][1]["type"] == "bathroom"


def test_doors_and_window_assignment():
    k = answer_key(load_plan(_rows(["TOILET", "SHOWER"])))
    joins = {d["kind"]: sorted(d["joins"]) for d in k["doors"]}
    assert joins == {"DOOR": ["Bathroom", "Room"], "ENTRANCE_DOOR": ["OUTSIDE", "Room"]}
    assert k["windows"][0]["room"] == "Bathroom"      # between bathroom and balcony -> the indoor room
    assert k["unreachable"] == [] and k["bad_doors"] == []
    assert k["rooms"][0]["area_m2"] == 16.0 and k["rooms"][0]["dims_m"] == [4.0, 4.0]
