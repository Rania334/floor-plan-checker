"""VLM extraction: drawing (PNG) -> structured JSON of rooms, doors and windows.

Uses Claude structured outputs (`messages.parse` with a Pydantic schema), so the response is
guaranteed to parse. Being parseable is not being right: the verification layer checks the
geometry afterwards, and on failure the model gets ONE retry with the specific problems.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Literal

import anthropic
from PIL import Image
from pydantic import BaseModel, Field

RoomType = Literal["bedroom", "room", "living", "dining", "kitchen", "bathroom", "toilet", "sauna",
                   "hall", "storage", "utility", "technical", "garage", "outdoor", "other"]

# $ per 1M tokens (input, output), Anthropic first-party prices. Thinking tokens bill as output.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
MAX_EDGE = 2576   # current models read images up to this long edge, coordinates 1:1 with pixels


class XRoom(BaseModel):
    name: str = Field(description="Room name exactly as printed; if printed twice, add 1, 2...; if no text, a short descriptive name")
    type: RoomType
    polygon: list[list[float]] = Field(description="Outline in image pixels [[x, y], ...], along the inner faces of the walls, in order")
    printed_area_m2: float | None = Field(description="Area printed inside the room, if any, else null")


class XDoor(BaseModel):
    between: list[str] = Field(description="The two room names this door connects; use OUTSIDE for the entrance or a door to outside the flat")
    at: list[float] = Field(description="Door centre [x, y] in image pixels")


class XWindow(BaseModel):
    room: str
    at: list[float] = Field(description="Window centre [x, y] in image pixels")


class Extraction(BaseModel):
    rooms: list[XRoom]
    doors: list[XDoor]
    windows: list[XWindow]
    notes: str = Field(description="Anything uncertain or unreadable, briefly")


SYSTEM = """You read architectural floor plans and return their exact structure as data.
Be precise about geometry: coordinates are pixels of the image you are given, origin top-left, x right, y down.
Include every enclosed space of the dwelling, including halls, closets, WCs and balconies (type outdoor).
Do not include neighbouring flats, staircases or anything outside this dwelling's walls.
A space without a door can still be connected: open-plan spaces touch each other directly with no wall between."""


def _client() -> anthropic.Anthropic:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        env = Path(__file__).resolve().parent.parent / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                k, _, v = line.partition("=")
                if k.strip():
                    os.environ.setdefault(k.strip(), v.strip())
    return anthropic.Anthropic(max_retries=4)


def _image_block(path: str | Path) -> tuple[dict, float, tuple[int, int]]:
    img = Image.open(path).convert("RGB")
    scale = 1.0
    if max(img.size) > MAX_EDGE:
        scale = MAX_EDGE / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = base64.standard_b64encode(buf.getvalue()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}, scale, img.size


def extract(image_path: str | Path, model: str, effort: str = "medium",
            previous: Extraction | None = None, issues: list[str] | None = None) -> dict:
    """One VLM call. Returns {"extraction": Extraction | None, "usage": {...}, "error": str | None}."""
    client = _client()
    block, scale, (W, H) = _image_block(image_path)
    task = (f"The image is {W} x {H} pixels. Extract every room (name, type, polygon, printed area), "
            "every door (which two rooms it joins, and where), and every window (which room, and where).")
    if previous is not None:
        task += ("\n\nYour previous answer failed these checks:\n- " + "\n- ".join(issues or []) +
                 "\n\nPrevious answer:\n" + previous.model_dump_json() +
                 "\n\nLook at the drawing again and return a corrected, complete answer.")
    t0 = time.time()
    out = {"extraction": None, "error": None, "model": model, "effort": effort}
    try:
        r = client.messages.parse(
            model=model, max_tokens=16000, system=SYSTEM,
            output_config={"effort": effort},
            messages=[{"role": "user", "content": [block, {"type": "text", "text": task}]}],
            output_format=Extraction,
        )
        usage = {"input": r.usage.input_tokens, "output": r.usage.output_tokens}
        if r.stop_reason == "refusal":
            out["error"] = "refusal"
        elif r.stop_reason == "max_tokens":
            out["error"] = "max_tokens"
        else:
            ex = r.parsed_output
            if scale != 1.0:   # back to the original image's pixels
                for rm in ex.rooms:
                    rm.polygon = [[x / scale, y / scale] for x, y in rm.polygon]
                for d in ex.doors:
                    d.at = [v / scale for v in d.at]
                for w in ex.windows:
                    w.at = [v / scale for v in w.at]
            out["extraction"] = ex
    except anthropic.APIStatusError as e:
        usage = {"input": 0, "output": 0}
        out["error"] = f"api {e.status_code}: {e.message}"
    except Exception as e:   # parse/validation problems end up here
        usage = {"input": 0, "output": 0}
        out["error"] = f"{type(e).__name__}: {e}"
    pin, pout = PRICES.get(model, (0, 0))
    usage["cost_usd"] = usage["input"] / 1e6 * pin + usage["output"] / 1e6 * pout
    usage["seconds"] = round(time.time() - t0, 1)
    out["usage"] = usage
    return out


def to_json(ex: Extraction | None) -> dict | None:
    return None if ex is None else json.loads(ex.model_dump_json())
