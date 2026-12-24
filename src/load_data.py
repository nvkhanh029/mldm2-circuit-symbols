"""Load the main-collection drawings and apply the automatic cleaning.

The raw JSON files are never changed. Cleaning is applied in memory:
1. Repeated points: a point that is an exact copy of the point before it
   (same x, y and time) is removed. Same place with a later time is kept (a pause).
2. Tiny marks: a drawing whose ink box is smaller than TINY_MARK_PX on its
   longest side is removed. Whole drawings only, never single strokes
   (switch dots are often strokes of length 0).
3. Removal list: drawings removed by id after a visual check (REMOVE_IDS).

Usage: python src/load_data.py <folder with the raw JSON files>
"""
import json
import sys
from pathlib import Path

TINY_MARK_PX = 10

REMOVE_IDS = {
    "P1_r1_0140": "wrong label",
    "P1_r1_0141": "wrong label",
    "P3_r1_0099": "wrong label",
    "P3_r1_0109": "wrong label",
    "P3_r1_0148": "stray stroke",
    "P5_r1_0107": "wrong label",
    "P5_r1_0109": "wrong label",
    "P5_r1_0010": "stray stroke",
    "P3_r2_0070": "wrong label",
    "P3_r2_0135": "wrong label",
    "P4_r2_0004": "stray stroke",
    "P7_r2_0113": "stray stroke",
    "P7_r2_0161": "stray stroke",
    "P5_r2_0151": "extra ink drawn over the symbol",
    "P3_r2_0097": "not the symbol: line between the dots missing",
    "P3_r2_0078": "not the symbol: unfinished",
}


def remove_repeated_points(points):
    return [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]


def ink_size(drawing):
    xs = [p[0] for s in drawing["strokes"] for p in s["points"]]
    ys = [p[1] for s in drawing["strokes"] for p in s["points"]]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def load_drawings(folder, people):
    """Load and clean the drawings of the given people (P1-P5).

    Returns (drawings, removed): the kept drawings, and a list of
    (id, reason) for the removed ones.
    """
    drawings, removed = [], []
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["mode"] != "main":
            continue
        for d in data["drawings"]:
            if d["person"] not in people:
                continue
            for s in d["strokes"]:
                s["points"] = remove_repeated_points(s["points"])
            if d["id"] in REMOVE_IDS:
                removed.append((d["id"], REMOVE_IDS[d["id"]]))
            elif ink_size(d) < TINY_MARK_PX:
                removed.append((d["id"], "tiny mark"))
            else:
                drawings.append(d)
    return drawings, removed


if __name__ == "__main__":
    kept, removed = load_drawings(sys.argv[1], {"P1", "P2", "P3", "P4", "P5"})
    print("kept:", len(kept), "| removed:", len(removed))
    for i, reason in removed:
        print(" ", i, "-", reason)
