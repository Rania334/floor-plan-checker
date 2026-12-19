"""Pull a random sample of flats out of the 1 GB Swiss Dwellings geometries.csv.

Pass 1 reads only the small columns to describe every apartment; pass 2 keeps the rows
(with geometry) of the chosen ones. Selection: residential, a single floor, and at least one
kitchen, bathroom, bedroom-type room and entrance door.

    python -m scripts.extract_swiss --n 300 --seed 0
Writes data/swiss/subset.csv (a few MB).
"""
from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path

import pandas as pd

SRC = Path("data/raw/swiss_dwellings/swiss-dwellings-v3.0.0/geometries.csv")
OUT = Path("data/swiss/subset.csv")
CHUNK = 500_000


def main(n: int, seed: int) -> None:
    floors = collections.defaultdict(set)
    kinds = collections.defaultdict(collections.Counter)
    usage = {}
    cols = ["apartment_id", "floor_id", "unit_usage", "entity_type", "entity_subtype"]
    for ch in pd.read_csv(SRC, usecols=cols, chunksize=CHUNK):
        ch = ch.dropna(subset=["apartment_id"])
        for a, f, u, t in zip(ch.apartment_id, ch.floor_id, ch.unit_usage, ch.entity_subtype):
            floors[a].add(f)
            kinds[a][t] += 1
            usage[a] = u
    ok = [a for a in floors
          if usage[a] == "RESIDENTIAL" and len(floors[a]) == 1
          and kinds[a]["KITCHEN"] + kinds[a]["KITCHEN_DINING"] >= 1
          and kinds[a]["BATHROOM"] >= 1
          and kinds[a]["ROOM"] + kinds[a]["BEDROOM"] >= 1
          and kinds[a]["ENTRANCE_DOOR"] >= 1]
    print(f"apartments: {len(floors)}, eligible (residential, one floor, K+bath+room+entrance): {len(ok)}")
    pick = set(random.Random(seed).sample(sorted(ok), min(n, len(ok))))

    parts = [ch[ch.apartment_id.isin(pick)] for ch in pd.read_csv(SRC, chunksize=CHUNK)]
    sub = pd.concat(parts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)
    print(f"kept {sub.apartment_id.nunique()} apartments, {len(sub)} rows -> {OUT} "
          f"({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.n, a.seed)
