"""CubiCasa parser + door sides + room graph, on a hand-made SVG with known answers.

Layout (pixels, walls 10 px thick):

      0        100 110       210        300
   0  +---------+   +---------+----------+
      |    A    |d1 |    B    |    E     |      E touches B directly: open-plan split
      |         |   |         |          |
 100  +---------+   +---------+----------+
   d1 runs y=30..105 and its end touches D (a room starting at y=105), which a
   "what touches the door" rule would wrongly count as a third room.
 d0 = exterior door in A's left wall.  F = room with no door, far away -> unreachable.
 Y = yard (class "Outdoor"), joined to H by a door -> H is reachable through the yard.
"""
from __future__ import annotations

from plancheck.cubicasa import TYPE_MAP, is_outside, opening_sides, parse_svg, room_graph


def _rect(x0, y0, x1, y1):
    return f"{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"


def _space(cls, label, pts):
    return (f'<g class="Space {cls}"><polygon points="{pts}"/>'
            f'<g class="TextLabel NameLabel"><text>{label}</text></g></g>')


def _svg(tmp_path):
    body = "".join([
        _space("Bedroom", "A", _rect(0, 0, 100, 100)),
        _space("LivingRoom", "B", _rect(110, 0, 210, 100)),
        _space("Kitchen Open", "E", _rect(210, 0, 300, 100)),
        _space("Storage", "D", _rect(100, 105, 210, 200)),
        _space("Undefined", "F", _rect(400, 400, 500, 500)),
        _space("Outdoor", "Y", _rect(600, 0, 700, 100)),
        _space("Bath", "H", _rect(710, 0, 800, 100)),
        _space("Outdoor Balcony", "P", _rect(0, 300, 50, 350)),
        '<g class="Door Swing"><polygon points="%s"/></g>' % _rect(100, 30, 110, 105),   # d1 A|B
        '<g class="Door Swing"><polygon points="%s"/></g>' % _rect(-10, 40, 0, 80),      # d0 A|out
        '<g class="Door Swing"><polygon points="%s"/></g>' % _rect(700, 20, 710, 80),    # d2 Y|H
        '<g class="Wall"><polygon points="%s"/></g>' % _rect(100, 0, 110, 30),
    ])
    p = tmp_path / "model.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>', encoding="utf8")
    return parse_svg(p, "toy")


def test_parse(tmp_path):
    plan = _svg(tmp_path)
    assert [r.label for r in plan.rooms] == ["A", "B", "E", "D", "F", "Y", "H", "P"]
    assert [r.type for r in plan.rooms] == ["bedroom", "living", "kitchen", "storage", "other",
                                            "outdoor", "bathroom", "outdoor"]
    assert len(plan.doors) == 3 and len(plan.walls) == 1


def test_door_sides_ignore_room_touching_the_door_end(tmp_path):
    plan = _svg(tmp_path)
    d1 = plan.doors[0]
    assert d1.buffer(0.5).intersects(plan.rooms[3].polygon)        # D really does touch the door
    assert set(opening_sides(d1, plan.rooms)) == {0, 1}            # ...but the door joins A and B


def test_exterior_door_has_an_outside_face(tmp_path):
    plan = _svg(tmp_path)
    assert set(opening_sides(plan.doors[1], plan.rooms)) == {0, None}


def test_yard_is_outside_balcony_is_not(tmp_path):
    plan = _svg(tmp_path)
    assert is_outside(plan.rooms[5])          # Y, class "Outdoor"
    assert not is_outside(plan.rooms[7])      # P, class "Outdoor Balcony"


def test_room_graph(tmp_path):
    plan = _svg(tmp_path)
    g = room_graph(plan)
    assert all(d["ok"] for d in g["doors"])
    assert [(o["rooms"], round(o["length"])) for o in g["open"]] == [((1, 2), 100)]   # B~E only
    # A via exterior door, B via d1, E via open B~E, H via the yard.
    # D and F have no door; P (balcony) is not counted as an indoor room.
    assert g["unreachable"] == [3, 4]


def test_type_map_covers_audited_classes():
    for cls in ["Kitchen Kitchenette", "Kitchen Open", "Dining", "Den Fireplace", "RecreationRoom",
                "TechnicalRoom", "TechnicalRoom Boiler", "DressingRoom", "Storage Oil", "Outdoor Porch",
                "Room", "Alcove", "CarPort", "Storage Cold", "Outdoor Patio Glazed"]:
        assert cls in TYPE_MAP


def test_open_link_into_private_room_is_flagged(tmp_path):
    body = "".join([
        _space("LivingRoom", "OH", _rect(0, 0, 100, 100)),
        _space("Kitchen", "K", _rect(100, 0, 200, 100)),     # living~kitchen: normal open plan
        _space("Bedroom", "MH", _rect(0, 100, 100, 200)),    # living~bedroom: missing wall/door?
        '<g class="Door Swing"><polygon points="%s"/></g>' % _rect(-10, 40, 0, 80),
    ])
    p = tmp_path / "model.svg"
    p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>', encoding="utf8")
    g = room_graph(parse_svg(p))
    flags = {o["rooms"]: o["suspicious"] for o in g["open"]}
    assert flags == {(0, 1): False, (0, 2): True}
