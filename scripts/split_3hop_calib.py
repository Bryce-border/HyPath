"""Carve a 300-question 3-hop calibration split out of the official 3-hop test set.

The eight demo examples are kept in the test split.  The remaining test set
(13,974 questions) is used for all reported 3-hop evaluations.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "metaqa"


def main():
    test_path = DATA / "test_3hop.jsonl"
    items = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()]
    demo_ids = {"hop3_000000", "hop3_000051"}
    candidates = [(i, it) for i, it in enumerate(items) if it["id"] not in demo_ids]
    rng = random.Random(2027)
    rng.shuffle(candidates)
    calib_ids = {items[i]["id"] for i, _ in candidates[:300]}
    calib = [it for it in items if it["id"] in calib_ids]
    test = [it for it in items if it["id"] not in calib_ids]
    with open(DATA / "calib_3hop.jsonl", "w", encoding="utf-8") as f:
        for it in calib:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(test_path, "w", encoding="utf-8") as f:
        for it in test:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("calib_3hop", len(calib), "test_3hop", len(test), "demo kept",
          all(any(it["id"] == d for it in test) for d in demo_ids))


if __name__ == "__main__":
    main()
