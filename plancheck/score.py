"""Score an extracted PlanModel against the answer key's PlanModel.

Rooms are matched by overlap (IoU >= 0.5, greedy, best first), so names don't have to agree.
Then: room precision/recall, type accuracy on matched rooms, area error, door-connection F1
(after translating extracted names to answer-key names), and per-rule verdict agreement.
"""
from __future__ import annotations

import statistics as st

from plancheck.planmodel import PlanModel
from plancheck.rules import check_all

IOU_MIN = 0.5
SAME = [{"bedroom", "room"}]      # the answer key's "room" is a generic habitable room


def _same_type(a: str, b: str, extra=()) -> bool:
    return a == b or any(a in s and b in s for s in list(SAME) + list(extra))


def match_rooms(ext: PlanModel, gt: PlanModel) -> dict[str, str]:
    pairs = []
    for e in ext.rooms:
        for g in gt.rooms:
            if e.poly.is_empty or g.poly.is_empty or not e.poly.intersects(g.poly):
                continue
            inter = e.poly.intersection(g.poly).area
            iou = inter / (e.poly.area + g.poly.area - inter)
            if iou >= IOU_MIN:
                pairs.append((iou, e.name, g.name))
    m, used = {}, set()
    for iou, e, g in sorted(pairs, reverse=True):
        if e not in m and g not in used:
            m[e] = g
            used.add(g)
    return m


def _edges(doors, rename=lambda x: x) -> set[frozenset]:
    return {frozenset((rename(a), rename(b))) for a, b, _ in doors if a != b}


def score(ext: PlanModel, gt: PlanModel, ext_rules: dict | None = None, gt_rules: dict | None = None,
          same=()) -> dict:
    """same: extra type equivalences for this dataset (CubiCasa's "Bath" class covers WCs)."""
    m = match_rooms(ext, gt)
    n_ext, n_gt = len(ext.rooms), len(gt.rooms)
    typed = [_same_type(next(r.type for r in ext.rooms if r.name == e), next(r.type for r in gt.rooms if r.name == g), same)
             for e, g in m.items()]
    area_err = [abs(ext.room(e).poly.area / gt.room(g).poly.area - 1) for e, g in m.items() if gt.room(g).poly.area > 0]

    rename = lambda x: "OUTSIDE" if x == "OUTSIDE" else m.get(x, f"?{x}")   # noqa: E731
    pe, pg = _edges(ext.doors, rename), _edges(gt.doors)
    tp = len(pe & pg)
    ext_rules = ext_rules or check_all(ext)
    gt_rules = gt_rules or check_all(gt)
    rules = {rid: {"gt_pass": gt_rules[rid]["pass"], "ext_pass": ext_rules[rid]["pass"]} for rid in gt_rules}
    return {
        "rooms_found": len(m), "rooms_gt": n_gt, "rooms_ext": n_ext,
        "room_recall": len(m) / n_gt if n_gt else 0.0,
        "room_precision": len(m) / n_ext if n_ext else 0.0,
        "type_acc": sum(typed) / len(typed) if typed else 0.0,
        "area_err_median": st.median(area_err) if area_err else None,
        "door_precision": tp / len(pe) if pe else 0.0,
        "door_recall": tp / len(pg) if pg else 0.0,
        "door_f1": 2 * tp / (len(pe) + len(pg)) if (pe or pg) else 1.0,
        "rules": rules,
    }
