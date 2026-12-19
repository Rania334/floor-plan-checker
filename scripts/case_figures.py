"""Draw every pipeline step for one cached run, as pictures on top of the drawing.

    python -m scripts.case_figures swiss claude-haiku-5-5 7f36caea data/eval/cases/A
Writes step1_extract.png, step2_verify.png, step3_retry.png, step4_rules.png, step5_score.png
(and facts.json with the numbers each picture shows).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPoly  # noqa: E402
from PIL import Image  # noqa: E402
from shapely.ops import nearest_points  # noqa: E402

from plancheck.extract import Extraction  # noqa: E402
from plancheck.planmodel import HABITABLE, WET, from_swiss_key  # noqa: E402
from plancheck.rules import SPEC, check_all, escape_routes  # noqa: E402
from plancheck.score import match_rooms, score  # noqa: E402
from plancheck.verify import AREA_TOL, DOOR_NEAR_M, MIN_ROOM_M2, OVERLAP_MAX, to_planmodel, verify  # noqa: E402

S = 100.0   # image metres -> pixels
BLUE, RED, ORANGE, GREEN, GREY = "#1f5fa8", "#c0392b", "#d68910", "#1e8449", "#555555"


def _canvas(img):
    """The drawing pushed back to faint grey, so everything coloured on top is clearly the model's."""
    W, H = img.size
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img.convert("L").convert("RGB"), alpha=0.28)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return fig, ax


def _poly(ax, poly, **kw):
    if poly.is_empty:
        return
    for g in getattr(poly, "geoms", [poly]):
        if g.geom_type == "Polygon":
            ax.add_patch(MplPoly([(x * S, y * S) for x, y in g.exterior.coords], closed=True, **kw))


def _label(ax, poly, text, color="#111", size=10, weight="bold"):
    if poly.is_empty:
        return
    c = poly.representative_point()
    ax.text(c.x * S, c.y * S, text, ha="center", va="center", fontsize=size, weight=weight, color=color,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))


def _rooms(ax, pm, color=BLUE, labels=True, lw=4):
    for r in pm.rooms:
        _poly(ax, r.poly, fill=False, ec=color, lw=lw)
        if labels:
            _label(ax, r.poly, r.name, size=9)


def _doors(ax, pm, color=RED):
    for a, b, p in pm.doors:
        if p is not None:
            ax.plot(p.x * S, p.y * S, "s", ms=13, color=color, mec="white", mew=1.5)


def _windows(ax, pm):
    for _, p in pm.windows:
        if p is not None:
            ax.plot(p.x * S, p.y * S, "o", ms=11, color="#17a589", mec="white", mew=1.5)


def _key(ax, items):
    """A key inside every picture. items: (kind, colour, text)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = []
    for kind, col, txt in items:
        if kind == "line":
            h.append(Line2D([0], [0], color=col, lw=4, label=txt))
        elif kind == "dash":
            h.append(Line2D([0], [0], color=col, lw=3, ls="--", label=txt))
        elif kind == "square":
            h.append(Line2D([0], [0], marker="s", color="w", markerfacecolor=col, markersize=13, label=txt))
        elif kind == "dot":
            h.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=11, label=txt))
        else:
            h.append(Patch(facecolor=col, edgecolor=col, alpha=0.5, label=txt))
    ax.legend(handles=h, loc="lower right", fontsize=13, framealpha=0.95, edgecolor="#999")


DRAWING = ("patch", "#bdbdbd", "faint grey = the drawing (input)")
MODEL = ("line", BLUE, "blue = the model's answer")


def _banner(ax, text, color):
    ax.text(0.015, 0.985, text, transform=ax.transAxes, ha="left", va="top", fontsize=15, weight="bold",
            color="white", bbox=dict(fc=color, ec="none", pad=6))


def _save(fig, path):
    fig.savefig(path, dpi=75)
    plt.close(fig)


def problems(ex: Extraction, pm) -> dict:
    """The same checks as plancheck.verify, kept as shapes so they can be drawn."""
    out = {"area": [], "overlap": [], "door": [], "tiny": [], "entrance": False, "unreachable": []}
    for r in pm.rooms:
        if r.poly.is_empty or r.poly.area < MIN_ROOM_M2:
            out["tiny"].append(r)
        elif r.printed_area and abs(r.poly.area / r.printed_area - 1) > AREA_TOL:
            out["area"].append(r)
    good = [r for r in pm.rooms if not r.poly.is_empty]
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            ov = good[i].poly.intersection(good[j].poly)
            if ov.area > OVERLAP_MAX * min(good[i].poly.area, good[j].poly.area):
                out["overlap"].append((good[i].name, good[j].name, ov))
    for a, b, p in pm.doors:
        for x in (a, b):
            rx = pm.room(x)
            if x != "OUTSIDE" and rx is not None and p is not None and not rx.poly.is_empty \
                    and rx.poly.distance(p) > DOOR_NEAR_M:
                out["door"].append((a, b, x, p, nearest_points(rx.poly, p)[0], rx.poly.distance(p)))
    out["entrance"] = not any("OUTSIDE" in (a, b) for a, b, _ in pm.doors)
    from plancheck.rules import r3_reachable
    ok, cut = r3_reachable(pm)
    if out["entrance"]:      # no entrance at all: "unreachable" would just repeat that, so don't hatch everything
        cut = []
    out["unreachable"] = cut
    return out


def draw_verify(img, ex, pm, path, title):
    fig, ax = _canvas(img)
    _rooms(ax, pm, color=BLUE, labels=False, lw=3)
    pr = problems(ex, pm)
    for r in pr["area"]:
        _poly(ax, r.poly, fc=ORANGE, alpha=0.30, ec=ORANGE, lw=3)
        _label(ax, r.poly, f"{r.name}\ntraced {r.poly.area:.1f} m²\nprinted {r.printed_area:g} m²", color=ORANGE, size=10)
    for a, b, ov in pr["overlap"]:
        _poly(ax, ov, fc=RED, alpha=0.45, ec=RED, lw=2, hatch="///")
        _label(ax, ov, f"overlap {ov.area:.1f} m²\n{a} / {b}", color=RED, size=10)
    for a, b, x, p, q, d in pr["door"]:
        ax.plot([p.x * S, q.x * S], [p.y * S, q.y * S], color=RED, lw=2.5, ls="--")
        ax.plot(p.x * S, p.y * S, "X", ms=16, color=RED, mec="white", mew=1.5)
        ax.text(p.x * S + 12, p.y * S - 12, f"door {a}↔{b}\n{d:.1f} m from {x}", color=RED, fontsize=10, weight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    for r in pr["tiny"]:
        _poly(ax, r.poly.buffer(0.3) if r.poly.is_empty is False else r.poly, fc=RED, alpha=0.3)
    for name in pr["unreachable"]:
        r = pm.room(name)
        if r:
            _poly(ax, r.poly, fc="none", ec=RED, lw=2, hatch="xx")
    issues = verify(ex, img.size)
    n = len(issues)
    _banner(ax, title + (": passed" if not n else f": {n} problem{'s' if n > 1 else ''} found"), GREEN if not n else ORANGE)
    if pr["entrance"]:
        ax.text(0.015, 0.93, "No door joins any room to OUTSIDE: the answer has no entrance", transform=ax.transAxes,
                ha="left", va="top", fontsize=13, weight="bold", color=RED, bbox=dict(fc="white", ec=RED, pad=5))
    _doors(ax, pm, color=BLUE)
    _key(ax, [DRAWING, MODEL, ("patch", ORANGE, "orange = traced area ≠ printed area"),
              ("patch", RED, "red = overlap or misplaced door")])
    _save(fig, path)
    return pr


def draw_extract(img, pm, path, title):
    """Left: the drawing exactly as the model receives it. Right: ONLY the model's answer, drawn
    from its JSON on an empty page, so nothing on the right comes from us."""
    W, H = img.size
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(2 * W / 100, H / 100 + 0.8), dpi=100)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.005, wspace=0.03)
    a1.imshow(img)
    a1.set_title("IN: the drawing the model gets (PNG)", fontsize=22, weight="bold", color="#333")
    for ax in (a1, a2):
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_xticks([])
        ax.set_yticks([])
    a2.set_facecolor("white")
    a2.set_title("OUT: the model's JSON, drawn as shapes", fontsize=22, weight="bold", color=BLUE)
    for r in pm.rooms:
        _poly(a2, r.poly, fc=BLUE, alpha=0.10, ec="none")
        _poly(a2, r.poly, fill=False, ec=BLUE, lw=4)
        _label(a2, r.poly, f"{r.name}\n({r.type})", size=13)
    _doors(a2, pm)
    _windows(a2, pm)
    _key(a2, [("line", BLUE, "room outline it traced"), ("square", RED, "door it placed"),
              ("dot", "#17a589", "window it placed")])
    _save(fig, path)


def draw_rules(img, pm, path, title):
    res = check_all(pm)
    fig, ax = _canvas(img)
    _rooms(ax, pm, color=BLUE, labels=False, lw=3)
    routes = escape_routes(pm)
    worst = max((d for d, _ in routes.values() if not math.isinf(d)), default=0)
    for name, (d, way) in routes.items():
        if len(way) >= 2:
            xs, ys = zip(*[(x * S, y * S) for x, y in way])
            hot = d > SPEC["R5"]["max_m"]
            ax.plot(xs, ys, color=RED if hot else GREEN, lw=3.5 if d == worst else 1.8,
                    alpha=0.95 if d == worst else 0.7)
            ax.plot(xs[0], ys[0], "o", ms=6, color=RED if hot else GREEN)
            r = pm.room(name)
            if r is not None:
                c = r.poly.representative_point()
                ax.text(c.x * S, c.y * S + 22, f"{d:.1f} m", ha="center", fontsize=9, color=GREEN if not hot else RED,
                        weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    t = {r.name: r.type for r in pm.rooms}
    for r in pm.rooms:
        if r.type in HABITABLE and r.poly.area < SPEC["R4"]["min_area_m2"]:
            _poly(ax, r.poly, fc=RED, alpha=0.25, ec=RED, lw=3)
            _label(ax, r.poly, f"R4 FAIL\n{r.name}: {r.poly.area:.1f} m² < 8", color=RED, size=11)
    lit = {room for room, _ in pm.windows}
    outdoor = {r.name for r in pm.rooms if r.type == "outdoor"}
    lit |= {a for a, b, _ in pm.doors if b in outdoor} | {b for a, b, _ in pm.doors if a in outdoor}
    for r in pm.rooms:
        if r.type in HABITABLE and r.name not in lit:
            _poly(ax, r.poly, fc="none", ec=RED, lw=2, hatch="..")
            _label(ax, r.poly, f"R1 FAIL: no daylight\n{r.name}", color=RED, size=10)
    for a, b, p in pm.doors:
        if {t.get(a), t.get(b)} & WET and "kitchen" in {t.get(a), t.get(b)} and p is not None:
            ax.add_patch(plt.Circle((p.x * S, p.y * S), 30, fill=False, ec=RED, lw=3))
    _windows(ax, pm)
    _doors(ax, pm, color=BLUE)
    _key(ax, [DRAWING, MODEL, ("line", GREEN, "green = walking route to the entrance"),
              ("patch", RED, "red = rule broken")])
    line ="   ".join(f"{k} {'PASS' if v['pass'] else 'FAIL'}" for k, v in res.items())
    _banner(ax, f"{title}   {line}", GREEN if all(v["pass"] for v in res.values()) else RED)
    _save(fig, path)
    return res


def draw_score(img, pm, gt, path, title):
    sc = score(pm, gt)
    m = match_rooms(pm, gt)
    fig, ax = _canvas(img)
    matched_gt = set(m.values())
    for g in gt.rooms:
        _poly(ax, g.poly, fill=False, ec=GREEN, lw=5, ls="--")
        if g.name not in matched_gt:
            _poly(ax, g.poly, fc=ORANGE, alpha=0.35)
            _label(ax, g.poly, f"missed: {g.name}", color=ORANGE)
    for r in pm.rooms:
        if r.name in m:
            g = gt.room(m[r.name])
            inter = r.poly.intersection(g.poly).area
            iou = inter / (r.poly.area + g.poly.area - inter)
            _poly(ax, r.poly, fill=False, ec=BLUE, lw=3)
            _label(ax, r.poly, f"{r.name}: overlap {iou:.2f}", size=11, weight="normal")
        else:
            _poly(ax, r.poly, fc=RED, alpha=0.35, ec=RED, lw=2)
            _label(ax, r.poly, f"extra: {r.name}", color=RED)
    rename = lambda x: "OUTSIDE" if x == "OUTSIDE" else m.get(x, f"?{x}")   # noqa: E731
    gt_edges = {frozenset((a, b)) for a, b, _ in gt.doors}
    for a, b, p in pm.doors:
        if p is not None:
            ok = frozenset((rename(a), rename(b))) in gt_edges
            ax.plot(p.x * S, p.y * S, "s", ms=13, color=GREEN if ok else RED, mec="white", mew=1.5)
    _key(ax, [DRAWING, MODEL, ("dash", GREEN, "green dashed = answer key (the truth)"),
              ("square", GREEN, "door joins the right rooms"), ("square", RED, "door joins the wrong rooms")])
    _banner(ax, f"{title}   rooms {sc['rooms_found']}/{sc['rooms_gt']}   door F1 {sc['door_f1']:.2f}", BLUE)
    _save(fig, path)
    return sc


def main(dataset: str, model: str, pid: str, out: str, extra_model: str | None = None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((Path("data/eval/runs") / dataset / model / f"{pid}.json").read_text(encoding="utf8"))
    image = f"data/swiss/dev/images/{pid}.png"
    img = Image.open(image).convert("RGB")
    gt = from_swiss_key(json.loads(Path(f"data/swiss/dev/keys/{pid}.json").read_text(encoding="utf8")))
    att = [a for a in rec["attempts"] if a["extraction"]]
    ex1 = Extraction.model_validate(att[0]["extraction"])
    pm1 = to_planmodel(ex1)
    facts = {"id": pid, "model": model, "status": rec["status"], "attempts": []}
    draw_extract(img, pm1, out / "step1_extract.png", "1 · Extract: the model's first answer")
    draw_verify(img, ex1, pm1, out / "step2_verify.png", "2 · Verify attempt 1")
    for a in rec["attempts"]:
        facts["attempts"].append({"issues": a["issues"], "usage": a["usage"],
                                  "rooms": len(a["extraction"]["rooms"]) if a["extraction"] else 0})
    exf = Extraction.model_validate(att[-1]["extraction"])
    pmf = to_planmodel(exf)
    if len(att) > 1:
        draw_verify(img, exf, pmf, out / "step3_retry.png", "3 · Verify attempt 2")
    facts["rules"] = {k: v for k, v in draw_rules(img, pmf, out / "step4_rules.png", "4 · Rules").items()}
    facts["rules_answer_key"] = check_all(gt)
    sc = draw_score(img, pmf, gt, out / "step5_score.png", "5 · Score vs answer key")
    sc1 = score(pm1, gt)
    facts["score_final"] = {k: v for k, v in sc.items() if k != "rules"}
    facts["score_first"] = {k: v for k, v in sc1.items() if k != "rules"}
    facts["rules_first"] = check_all(pm1)
    if extra_model:
        rec2 = json.loads((Path("data/eval/runs") / dataset / extra_model / f"{pid}.json").read_text(encoding="utf8"))
        ex2 = Extraction.model_validate([a for a in rec2["attempts"] if a["extraction"]][-1]["extraction"])
        pm2 = to_planmodel(ex2)
        sc2 = draw_score(img, pm2, gt, out / "step6_escalate.png", f"6 · Escalated to {extra_model.replace('claude-', '')}")
        facts["escalation"] = {"model": extra_model, "status": rec2["status"],
                               "attempts": [{"issues": a["issues"], "usage": a["usage"]} for a in rec2["attempts"]],
                               "rules": check_all(pm2), "score": {k: v for k, v in sc2.items() if k != "rules"}}
    (out / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False, default=str), encoding="utf8")
    print(json.dumps({k: facts[k] for k in ("status", "score_first", "score_final")}, default=str)[:600])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:5], *(sys.argv[5:6] or [None]))
