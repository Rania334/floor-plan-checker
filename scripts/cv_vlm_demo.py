"""Computer vision finds WHERE the rooms are; the VLM only says WHAT each one is.

    python -m scripts.cv_vlm_demo data/swiss/dev/images/7f36caea.png

Step 1  walls      : dark pixels = walls and lines (OpenCV threshold), drop the text
Step 2  rooms      : empty space inside the walls, split at doorways (distance transform)
Step 3  polygons   : each room's pixel region -> outline -> Shapely polygon in metres
Step 4  numbers    : draw a number inside each room on the image ("set of marks")
Step 5  VLM        : ask the VLM only "what is room 1, 2, 3...?" (structured output)
Step 6  join       : number -> polygon (from CV) + name/type (from VLM)
Step 7  check      : compare with the answer key (IoU), and printed area vs CV area

The geometry never comes from the model, so it cannot be hallucinated. The model never points.
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field
from shapely.geometry import Polygon
from shapely.validation import make_valid

from plancheck.extract import PRICES, RoomType, _client

PX_PER_M = 100          # these drawings: 100 px = 1 m (checked against printed areas)
DOOR_HALF = 45          # px. Doorways are ~0.8-0.9 m wide: cut every passage narrower than 2 x 45 px
MIN_ROOM_M2 = 0.8


# ---------- Step 1: walls ----------
def wall_mask(gray: np.ndarray) -> np.ndarray:
    """Dark pixels are walls, door/window lines and text. Keep everything big; drop small blobs (text)."""
    dark = (gray < 160).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 400      # a letter is ~50 px; a wall is thousands
    walls = keep[lab].astype(np.uint8)
    return cv2.dilate(walls, np.ones((3, 3), np.uint8))   # seal hairline gaps in thin lines


# ---------- Step 2: rooms ----------
def room_labels(walls: np.ndarray, door_half: int = DOOR_HALF) -> np.ndarray:
    """Label every pixel of free space inside the flat with a room number (0 = not a room)."""
    free = (walls == 0).astype(np.uint8)
    # 2a. distance from each free pixel to the nearest wall or line
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    # 2b. "cores": pixels more than door_half from any wall. A doorway (or a 2 px gap in a window line)
    #     is narrower than 2 x door_half, so it has no core pixels: rooms on either side stay separate.
    cores = (dist > door_half).astype(np.uint8)
    n, core_lab = cv2.connectedComponents(cores, connectivity=4)
    # 2b'. a small closed room (WC, bathroom full of fixtures) may have no core at all: give every
    #      enclosed area of at least MIN_ROOM_M2 without a core a seed at its widest part
    m, comp = cv2.connectedComponents(free, connectivity=4)
    has_core = set(np.unique(comp[cores > 0]))
    sizes = np.bincount(comp.ravel(), minlength=m)
    for k in range(1, m):
        if k not in has_core and sizes[k] >= MIN_ROOM_M2 * PX_PER_M ** 2:
            d = np.where(comp == k, dist, 0)
            core_lab[d >= 0.5 * d.max()] = n
            n += 1
    # 2c. grow each core back out to fill its room. Watershed floods from the cores along the floor only,
    #     so a room can never grow THROUGH a wall; floods from neighbouring rooms meet in the doorway.
    markers = core_lab.astype(np.int32)
    markers[free == 0] = n                        # walls: one extra label that nothing crosses
    relief = cv2.cvtColor((255 - np.clip(dist * 4, 0, 255)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(relief, markers)                # fills markers in place; -1 = boundary pixels
    # 2d. outside = whatever region touches the edge of the image. Done AFTER splitting, so a tiny gap
    #     in a window line can no longer make a whole room count as outside.
    edge = set(np.unique(np.concatenate([markers[1], markers[-2], markers[:, 1], markers[:, -2]])))
    keep = (markers > 0) & (markers < n) & ~np.isin(markers, list(edge)) & (free > 0)
    return np.where(keep, markers, 0)


# ---------- Step 3: polygons ----------
def to_polygons(rooms: np.ndarray) -> list[Polygon]:
    out = []
    for k in range(1, rooms.max() + 1):
        m = (rooms == k).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 3, True)                  # simplify the pixel staircase (3 px = 3 cm)
        if len(c) < 3:
            continue
        p = make_valid(Polygon([(x / PX_PER_M, y / PX_PER_M) for x, y in c[:, 0]]))   # metres, y down
        p = max(getattr(p, "geoms", [p]), key=lambda g: g.area)
        if p.area >= MIN_ROOM_M2:
            out.append(p)
    return out


# ---------- Step 4: numbers on the image ----------
def mark(image_path: str, polys: list[Polygon]) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arialbd.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    for i, p in enumerate(polys, 1):
        d.line([(x * PX_PER_M, y * PX_PER_M) for x, y in p.exterior.coords], fill=(200, 30, 30), width=3)
        # a corner of the room (not its centre), so the number doesn't cover the printed label
        core = p.buffer(-0.35)
        core = core if not core.is_empty else p
        x, y = min(core.exterior.coords if core.geom_type == "Polygon" else core.convex_hull.exterior.coords,
                   key=lambda c: c[0] + c[1])
        cx, cy = x * PX_PER_M, y * PX_PER_M
        d.ellipse([cx - 19, cy - 19, cx + 19, cy + 19], fill=(200, 30, 30))
        d.text((cx, cy), str(i), fill="white", font=font, anchor="mm")
    return img


# ---------- Step 5: ask the VLM what each number is ----------
class Label(BaseModel):
    number: int = Field(description="The red number drawn in the room")
    name: str = Field(description="Room name as printed in that room; if none, a short description")
    type: RoomType
    printed_area_m2: float | None = Field(description="Area printed in that room, if any, else null")


class Labels(BaseModel):
    rooms: list[Label]


ASK = ("Each room in this floor plan has a red outline and a red number. For every number, read the room's "
       "printed name and printed area, and give its type. Do not give coordinates; only the number, name, "
       "type and printed area.")


def ask_vlm(img: Image.Image, model: str, cache: Path) -> tuple[Labels, dict]:
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf8"))
        return Labels.model_validate(d["labels"]), d["usage"]
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(buf.getvalue()).decode()}}
    r = _client().messages.parse(model=model, max_tokens=4000,
                                 messages=[{"role": "user", "content": [block, {"type": "text", "text": ASK}]}],
                                 output_format=Labels)
    pin, pout = PRICES[model]
    usage = {"input": r.usage.input_tokens, "output": r.usage.output_tokens,
             "cost_usd": r.usage.input_tokens / 1e6 * pin + r.usage.output_tokens / 1e6 * pout}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"labels": json.loads(r.parsed_output.model_dump_json()), "usage": usage},
                                indent=1, ensure_ascii=False), encoding="utf8")
    return r.parsed_output, usage


# ---------- Step 6 + 7: join and check ----------
def main(image_path: str, model: str = "claude-haiku-5-5") -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pid = Path(image_path).stem
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    walls = wall_mask(gray)                       # step 1
    rooms = room_labels(walls)                    # step 2
    polys = to_polygons(rooms)                    # step 3
    img = mark(image_path, polys)                 # step 4
    out = Path("data/eval/cv_demo")
    out.mkdir(parents=True, exist_ok=True)
    img.save(out / f"{pid}_numbered.png")
    labels, usage = ask_vlm(img, model, out / f"{pid}_{model}.json")   # step 5

    by_number = {l.number: l for l in labels.rooms}                     # step 6: the join is just the number
    print(f"CV found {len(polys)} rooms; the VLM labelled {len(labels.rooms)}; cost ${usage['cost_usd']:.4f}\n")

    gt = None
    key = Path(f"data/swiss/dev/keys/{pid}.json")
    if key.exists():
        from plancheck.planmodel import from_swiss_key
        gt = from_swiss_key(json.loads(key.read_text(encoding="utf8")))
    print(f"{'#':>2}  {'VLM name':<16} {'VLM type':<9} {'CV m²':>6} {'printed':>7}   "
          f"{'best answer-key room':<16} {'IoU':>5}  type ok")
    for i, p in enumerate(polys, 1):
        l = by_number.get(i)
        row = f"{i:>2}  {(l.name if l else '?'):<16} {(l.type if l else '?'):<9} {p.area:>6.1f} " \
              f"{(f'{l.printed_area_m2:g}' if l and l.printed_area_m2 else '-'):>7}   "
        if gt:
            g = max(gt.rooms, key=lambda r: p.intersection(r.poly).area / p.union(r.poly).area)
            iou = p.intersection(g.poly).area / p.union(g.poly).area
            ok = "yes" if l and (l.type == g.type or {l.type, g.type} <= {"room", "bedroom"}) else "NO"
            row += f"{g.name:<16} {iou:>5.2f}  {ok}"
        print(row)


if __name__ == "__main__":
    main(*sys.argv[1:])
