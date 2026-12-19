"""Draw a plan (CubiCasa-style structure in cm) as a clean floor-plan picture.

Style follows commercial floor-plan renders: black walls, tinted floors, every room labelled
with its name, area in m2 and (for rectangular rooms) width x length, doors with swing arcs,
windows as double lines, sanitary/kitchen fixtures as outlines, a scale bar.
The picture is the exam question; the answer key (swiss.answer_key) is kept separately.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Polygon as MplPolygon  # noqa: E402
from shapely.ops import polylabel  # noqa: E402

from plancheck.cubicasa import door_frame, opening_sides  # noqa: E402

FLOOR = {"bedroom": "#d8bfa4", "living": "#d8bfa4", "dining": "#d8bfa4", "room": "#d8bfa4",
         "hall": "#d8bfa4", "kitchen": "#eeeeee", "bathroom": "#e4ecef", "toilet": "#e4ecef",
         "storage": "#e2d8cc", "utility": "#e4ecef", "outdoor": "#c9d3c0", "other": "#e6e6e6"}
SWING_INTO = ["bedroom", "bathroom", "toilet", "storage", "utility", "kitchen", "room", "living", "dining"]
PX_PER_M = 100      # same resolution as CubiCasa F1_scaled
MARGIN = 120        # cm around the plan


def _fill(ax, poly, **kw):
    ax.add_patch(MplPolygon(list(poly.exterior.coords), closed=True, **kw))
    for hole in poly.interiors:
        ax.add_patch(MplPolygon(list(hole.coords), closed=True, fc="white", ec="none", zorder=kw.get("zorder", 1)))


def _label(ax, room, dims, pt_per_cm):
    p = room.polygon
    c = polylabel(p, tolerance=2)
    w = p.bounds[2] - p.bounds[0]
    h = p.bounds[3] - p.bounds[1]
    short = min(w, h)
    big = short > 160
    fs = (8.5 if big else 6.5)
    lines = [(room.label, fs, "bold"), (f"{p.area / 1e4:.1f} m²", fs - 1.5, "normal")]
    if dims and big:
        lines.append((f"{dims[0]:.2f} × {dims[1]:.2f} m", fs - 2, "normal"))
    step = fs * 1.35 / pt_per_cm
    y = c.y + step * (len(lines) - 1) / 2
    for text, size, weight in lines:
        ax.text(c.x, y, text, ha="center", va="center", fontsize=size, weight=weight, color="#222", zorder=6)
        y -= step


def _door(ax, plan, k, d):
    m, u, n, L, T = door_frame(d)
    a, b = opening_sides(d, plan.rooms, max_reach=70)
    # swing into the more private room (bedroom over hall), or into the flat for an entrance door
    def rank(i):
        return 99 if i is None else (SWING_INTO.index(plan.rooms[i].type) if plan.rooms[i].type in SWING_INTO else 50)
    s = 1 if rank(a) <= rank(b) else -1
    _fill(ax, d, fc="white", ec="none", zorder=3)
    if L > 130:   # wider than 1.3 m: a sliding door (two overlapping leaves), not a hinged swing
        for off, (f0, f1) in ((-T / 6, (0.0, 0.55)), (T / 6, (0.45, 1.0))):
            x0 = m.x + u[0] * L * (f0 - 0.5) + n[0] * off
            y0 = m.y + u[1] * L * (f0 - 0.5) + n[1] * off
            ax.plot([x0, x0 + u[0] * L * (f1 - f0)], [y0, y0 + u[1] * L * (f1 - f0)], color="#333", lw=1.1, zorder=4)
        return
    hx, hy = m.x - u[0] * L / 2 + s * n[0] * T / 2, m.y - u[1] * L / 2 + s * n[1] * T / 2   # hinge
    tx, ty = hx + s * n[0] * L, hy + s * n[1] * L                                               # open leaf tip
    ax.plot([hx, tx], [hy, ty], color="#333", lw=1.1, zorder=4)
    a_leaf = math.degrees(math.atan2(ty - hy, tx - hx))
    a_shut = math.degrees(math.atan2(u[1], u[0]))
    lo, hi = sorted([a_leaf, a_shut])
    if hi - lo > 180:
        lo, hi = hi, lo + 360
    ax.add_patch(Arc((hx, hy), 2 * L, 2 * L, theta1=lo, theta2=hi, color="#555", lw=0.7, zorder=4))


def _window(ax, w):
    m, u, n, L, T = door_frame(w)
    _fill(ax, w, fc="white", ec="#333", lw=0.8, zorder=3)
    for off in (-T / 6, T / 6):
        x0, y0 = m.x - u[0] * L / 2 + n[0] * off, m.y - u[1] * L / 2 + n[1] * off
        ax.plot([x0, x0 + u[0] * L], [y0, y0 + u[1] * L], color="#333", lw=0.6, zorder=4)


def render(plan, path: str | Path, dims_of=None, title: str | None = None) -> dict:
    """Draw plan to path. dims_of(room_polygon) -> (w, l) in m or None.
    Returns {"size": [W, H], "frame_cm": [x0, x1, y0, y1]}: pixel (px, py) <-> plan cm
    x = x0 + px * (x1 - x0) / W,  y = y1 - py * (y1 - y0) / H   (image y points down)."""
    xs = [c for g in [r.polygon for r in plan.rooms] + plan.walls for c in (g.bounds[0], g.bounds[2])]
    ys = [c for g in [r.polygon for r in plan.rooms] + plan.walls for c in (g.bounds[1], g.bounds[3])]
    x0, x1, y0, y1 = min(xs) - MARGIN, max(xs) + MARGIN, min(ys) - MARGIN, max(ys) + MARGIN
    W, H = (x1 - x0) / 100 * PX_PER_M, (y1 - y0) / 100 * PX_PER_M
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    pt_per_cm = (W / (x1 - x0)) * 72 / 100        # points per cm at this figure size

    for r in plan.rooms:   # grow floors a little: hides the 3-5 cm CAD gaps between open-plan areas
        g = r.polygon.buffer(4, join_style="mitre")
        for part in getattr(g, "geoms", [g]):
            _fill(ax, part, fc=FLOOR.get(r.type, "#e6e6e6"), ec="none", zorder=1)
    for sh in getattr(plan, "shafts", []):
        _fill(ax, sh, fc="#bbbbbb", ec="#555", lw=0.5, hatch="xx", zorder=1)
    for name, f in getattr(plan, "features", []):
        _fill(ax, f, fc="#f8f8f8", ec="#555", lw=0.7, zorder=2)
    for w in plan.walls:
        _fill(ax, w, fc="#111", ec="#111", lw=0.3, zorder=2)
    for rl in getattr(plan, "railings", []):
        _fill(ax, rl, fc="#777", ec="#777", lw=0.3, zorder=2)
    for w in plan.windows:
        _window(ax, w)
    for k, d in enumerate(plan.doors):
        _door(ax, plan, k, d)
    for r in plan.rooms:
        _label(ax, r, dims_of(r.polygon) if dims_of else None, pt_per_cm)

    # scale bar (1 m ticks) bottom-left, title top-left
    bx, by = x0 + 30, y0 + 35
    for i in range(3):
        ax.add_patch(MplPolygon([(bx + 100 * i, by), (bx + 100 * (i + 1), by), (bx + 100 * (i + 1), by + 8),
                                 (bx + 100 * i, by + 8)], fc="#111" if i % 2 == 0 else "white", ec="#111", lw=0.6))
    for i in range(4):
        ax.text(bx + 100 * i, by + 14, f"{i}" + (" m" if i == 3 else ""), ha="center", va="bottom",
                fontsize=6.5, color="#222")
    if title:
        ax.text(x0 + 30, y1 - 30, title, ha="left", va="top", fontsize=8, color="#222")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):      # Windows antivirus/indexer can briefly lock a just-written PNG
        try:
            fig.savefig(path, dpi=100, facecolor="white")
            break
        except OSError:
            if attempt == 4:
                plt.close(fig)
                raise
            time.sleep(0.5 * (attempt + 1))
    plt.close(fig)
    return {"size": [round(W), round(H)], "frame_cm": [x0, x1, y0, y1]}
