"""Draw the expert annotation on top of each CubiCasa drawing for human review.

Rooms: coloured fill + "TYPE (label)" (raw class if unmapped, hatched) ; doors: red ;
windows: blue ; walls: grey outline ; open-plan links (no wall between rooms): green dashed.
Output: data/golden_review/<id>.png  and a summary table on stdout.

    python -m scripts.review_cubicasa
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from plancheck.cubicasa import parse_svg, room_graph  # noqa: E402

SRC = Path("data/raw/cubicasa5k")
OUT = Path("data/golden_review")
COLORS = {"bedroom": "#4e79a7", "living": "#f28e2b", "kitchen": "#e15759", "bathroom": "#76b7b2",
          "hall": "#bab0ac", "storage": "#9c755f", "utility": "#59a14f", "garage": "#7f7f7f",
          "sauna": "#edc948", "outdoor": "#b07aa1", "dining": "#ff7f0e", "technical": "#8cd17d",
          "other": "#ff9da7"}


def draw(d: Path) -> dict:
    plan = parse_svg(d / "model.svg", d.name)
    img = Image.open(d / "F1_scaled.png").convert("RGB")
    W, H = img.size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for w in plan.walls:
        ax.plot(*w.exterior.xy, color="#555", lw=0.8, alpha=0.7)
    for r in plan.rooms:
        x, y = r.polygon.exterior.xy
        ax.fill(x, y, color=COLORS.get(r.type, "#ff9da7"), alpha=0.35, lw=0)
        ax.plot(x, y, color=COLORS.get(r.type, "#ff9da7"), lw=1.5)
        c = r.polygon.representative_point()
        ax.text(c.x, c.y, f"{r.type}\n({r.label})", ha="center", va="center", fontsize=max(7, W / 160),
                weight="bold", color="black", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    for o in room_graph(plan)["open"]:
        i, j = o["rooms"]
        seam = plan.rooms[i].polygon.buffer(3).intersection(plan.rooms[j].polygon.buffer(3))
        for g in getattr(seam, "geoms", [seam]):
            if g.geom_type == "Polygon":
                ax.plot(*g.exterior.xy, color="#00a000", lw=2, ls="--")
    for p in plan.doors:
        ax.fill(*p.exterior.xy, color="red", alpha=0.9)
    for p in plan.windows:
        ax.fill(*p.exterior.xy, color="blue", alpha=0.8)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{d.name}.png", dpi=100)
    plt.close(fig)
    return {"id": d.name, "size": f"{W}x{H}", "rooms": len(plan.rooms), "doors": len(plan.doors),
            "windows": len(plan.windows), "walls": len(plan.walls), "repaired": plan.invalid_polygons,
            "labels": ", ".join(f"{r.label or '-'}={r.type}" for r in plan.rooms)}


if __name__ == "__main__":
    for d in sorted(x for x in SRC.glob("high_quality_architectural_*") if (x / "F1_scaled.png").exists()):
        s = draw(d)
        print(f"{s['id'].split('_')[-1]:>6} {s['size']:>10}  rooms={s['rooms']:2d} doors={s['doors']:2d} "
              f"windows={s['windows']:2d} repaired={s['repaired']}  | {s['labels']}")
