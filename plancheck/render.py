"""Render a Plan to a PNG that looks like an architectural drawing.

Thick walls, door gaps with swing arcs, room name + printed area, overall
dimensions and a scale bar (so a VLM can, in principle, convert pixels to m).
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Rectangle  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from .schema import OUTSIDE, Plan, RenderInfo  # noqa: E402

DPI = 100


def render(plan: Plan, path: str | Path, px_per_m: float = 100, margin_m: float = 1.6) -> RenderInfo:
    W, H = plan.width, plan.height
    wpx, hpx = round((W + 2 * margin_m) * px_per_m), round((H + 2 * margin_m) * px_per_m)
    fig = plt.figure(figsize=(wpx / DPI, hpx / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-margin_m, W + margin_m)
    ax.set_ylim(-margin_m, H + margin_m)
    ax.axis("off")

    pt = lambda metres: metres * px_per_m * 72 / DPI   # metres -> matplotlib points
    wall, outer = pt(0.12), pt(0.22)

    # walls
    for r in plan.rooms:
        xs, ys = zip(*(r.polygon + [r.polygon[0]]))
        ax.plot(xs, ys, color="black", lw=wall, solid_joinstyle="miter", zorder=2)
    ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], color="black", lw=outer, solid_joinstyle="miter", zorder=2)

    # doors: white gap + leaf + swing arc into rooms[0]
    for d in plan.doors:
        (px, py), (qx, qy) = d.segment
        w = math.hypot(qx - px, qy - py)
        dx, dy = (qx - px) / w, (qy - py) / w
        nx, ny = -dy, dx
        mx, my = (px + qx) / 2, (py + qy) / 2
        if not plan.room(d.rooms[0]).shape.contains(Point(mx + nx * 0.1, my + ny * 0.1)):
            nx, ny = -nx, -ny
        ax.plot([px, qx], [py, qy], color="white", lw=outer * 1.15, solid_capstyle="butt", zorder=3)
        ax.plot([px, px + nx * w], [py, py + ny * w], color="black", lw=pt(0.03), zorder=4)
        a_door, a_leaf = math.degrees(math.atan2(dy, dx)), math.degrees(math.atan2(ny, nx))
        t1, t2 = (a_door, a_leaf) if (dx * ny - dy * nx) > 0 else (a_leaf, a_door)
        ax.add_patch(Arc((px, py), 2 * w, 2 * w, theta1=t1, theta2=t2, color="black", lw=pt(0.015), zorder=4))
        if OUTSIDE in d.rooms:
            ox, oy = -nx, -ny                  # n points into the room, so -n points outside
            ax.annotate("EXIT", xy=(mx + ox * 0.15, my + oy * 0.15), xytext=(mx + ox * 0.65, my + oy * 0.65),
                        ha="center", va="center", fontsize=pt(0.3), weight="bold", color="#b00",
                        arrowprops=dict(arrowstyle="-|>", color="#b00", lw=pt(0.03)), zorder=5)

    # labels
    for r in plan.rooms:
        c = r.shape.centroid
        ax.text(c.x, c.y + 0.22, r.name, ha="center", va="center", fontsize=pt(0.3), weight="bold", zorder=5)
        if r.area_label is not None:
            ax.text(c.x, c.y - 0.25, f"{r.area_label:.1f} m²", ha="center", va="center", fontsize=pt(0.24), zorder=5)

    # overall dimensions
    # (kept >1.1 m outside the walls so they never collide with an EXIT label)
    yd, xd = H + 1.15, -1.15
    ax.plot([0, W], [yd, yd], color="#333", lw=pt(0.015))
    ax.plot([xd, xd], [0, H], color="#333", lw=pt(0.015))
    for x in (0, W):
        ax.plot([x, x], [yd - 0.15, yd + 0.15], color="#333", lw=pt(0.015))
    for y in (0, H):
        ax.plot([xd - 0.15, xd + 0.15], [y, y], color="#333", lw=pt(0.015))
    ax.text(W / 2, yd + 0.08, f"{W:.2f} m", ha="center", va="bottom", fontsize=pt(0.22))
    ax.text(xd - 0.08, H / 2, f"{H:.2f} m", ha="right", va="center", rotation=90, fontsize=pt(0.22))

    # scale bar 0..5 m
    yb = -1.3
    for k in range(5):
        ax.add_patch(Rectangle((k, yb), 1, 0.15, facecolor="black" if k % 2 == 0 else "white",
                               edgecolor="black", lw=pt(0.01)))
    for k in (0, 1, 5):
        ax.text(k, yb - 0.04, f"{k}", ha="center", va="top", fontsize=pt(0.18))
    ax.text(5.25, yb + 0.07, "m", ha="left", va="center", fontsize=pt(0.18))
    ax.text(W, yb + 0.07, plan.id, ha="right", va="center", fontsize=pt(0.18), color="#666")

    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return RenderInfo(px_per_m=px_per_m, margin_m=margin_m, width_px=wpx, height_px=hpx)
