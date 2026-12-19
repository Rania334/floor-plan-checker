"""Data model for a floor plan.

The generator writes this as ground truth; later the VLM will be asked to
return the same shape, so ground truth and extraction compare 1:1.
Coordinates are metres, origin bottom-left, y up.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import LineString, Polygon

Point2 = tuple[float, float]
RoomType = Literal["living", "kitchen", "bathroom", "bedroom", "storage", "hall"]
OUTSIDE = "OUTSIDE"


class Room(BaseModel):
    id: str
    name: str                      # what is printed on the drawing, e.g. "BEDROOM 2"
    type: RoomType
    polygon: list[Point2] = Field(min_length=3)
    area_label: float | None = None  # the m² number printed under the name

    @property
    def shape(self) -> Polygon:
        return Polygon(self.polygon)


class Door(BaseModel):
    id: str
    segment: tuple[Point2, Point2]  # the opening in the wall
    rooms: tuple[str, str]          # room ids it joins; OUTSIDE for an exit

    @property
    def line(self) -> LineString:
        return LineString(self.segment)

    @property
    def is_exit(self) -> bool:
        return OUTSIDE in self.rooms


class RenderInfo(BaseModel):
    """How metres map to pixels in the PNG, so pixel answers can be converted back."""
    px_per_m: float
    margin_m: float
    width_px: int
    height_px: int

    def to_px(self, x: float, y: float, plan_height: float) -> tuple[float, float]:
        return (x + self.margin_m) * self.px_per_m, (plan_height + self.margin_m - y) * self.px_per_m


PlantedKind = Literal[
    "bath_opens_to_kitchen",      # door between bathroom and kitchen
    "bedroom_through_bedroom",    # rooms[0] only reachable via bedroom rooms[1]
    "unreachable_room",           # rooms[0] has no door at all
    "area_label_mismatch",        # printed m² of rooms[0] disagrees with its geometry
]


class Planted(BaseModel):
    """A violation put into the plan on purpose: the answer key for evaluation."""
    kind: PlantedKind
    rooms: list[str]


class Plan(BaseModel):
    id: str
    width: float
    height: float
    rooms: list[Room]
    doors: list[Door]
    planted: list[Planted] = []
    render: RenderInfo | None = None

    def room(self, room_id: str) -> Room:
        return next(r for r in self.rooms if r.id == room_id)

    @property
    def exits(self) -> list[Door]:
        return [d for d in self.doors if d.is_exit]
