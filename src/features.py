"""Turn each cleaned drawing into one row of numbers.

Simple features describe the strokes. Landmark features count the endpoints,
junctions, corners and dots.

All distances are fractions of the drawing size: each drawing is scaled so
that the diagonal of its ink box is 1.

Usage: python src/features.py data
Saves: data/features_dev.csv (P1-P5) and data/features_test.csv (P6-P7)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from load_data import load_drawings

# Thresholds, chosen on P1-P5 only
SNAP = 0.04          # lines closer than this are touching; landmarks closer than this are one
SMOOTH = 0.02        # each point is averaged with its neighbours up to this distance
CORNER_ANGLE = 55    # a turn sharper than this is a corner, in degrees
DOT_SIZE = 0.12      # a curled stroke smaller than this is a dot (or a part of one)

STEP = 0.01          # distance between two points after resampling
CORNER_ARM = 0.05    # the turn at a point is measured this far before and after it
SAME_ARM_ANGLE = 25  # lines leaving in almost the same direction count as one, in degrees
DOT_CURL = 1.5       # a stroke is curled if its path is longer than this many times its size


# ---------- Cleaning ----------

def normalize(drawing):
    """Scale the drawing so that the diagonal of its ink box is 1."""
    strokes = [np.array([p[:2] for p in s["points"]], dtype=float) for s in drawing["strokes"]]
    points = np.vstack(strokes)
    low = points.min(axis=0)
    size = np.hypot(*(points.max(axis=0) - low))
    return [(s - low) / size for s in strokes]


def length(stroke):
    return np.hypot(*np.diff(stroke, axis=0).T).sum()


def resample(stroke):
    """Put the points at equal distances (STEP). A dot stays one point."""
    if length(stroke) == 0:
        return stroke[:1]
    position = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(stroke, axis=0).T))])
    new = np.linspace(0, position[-1], int(np.ceil(position[-1] / STEP)) + 1)
    return np.column_stack([np.interp(new, position, stroke[:, 0]),
                            np.interp(new, position, stroke[:, 1])])


def smooth_stroke(stroke):
    """Replace each point by the average of its neighbours. The two ends do not move."""
    k = round(SMOOTH / STEP)
    result = stroke.copy()
    for i in range(len(stroke)):
        r = min(k, i, len(stroke) - 1 - i)
        result[i] = stroke[i - r:i + r + 1].mean(axis=0)
    return result


# ---------- Landmarks ----------

def turn_angle(before, point, after):
    """Change of direction at a point: 0 = straight on, 180 = turn back."""
    a, b = point - before, after - point
    return np.degrees(np.abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))


def lines_leaving(center, strokes):
    """Draw a circle of radius SNAP around `center`. Return the points where a line leaves it."""
    exits = []
    for s in strokes:
        inside = np.hypot(*(s - center).T) < SNAP
        for i in range(len(s) - 1):
            if inside[i] != inside[i + 1]:
                exits.append(s[i] if inside[i + 1] else s[i + 1])
    different = []
    for e in exits:
        # 2 * center - d is the point opposite to d, so this is the angle between the two lines
        if all(turn_angle(2 * center - d, center, e) > SAME_ARM_ANGLE for d in different):
            different.append(e)
    return different


def touching_places(strokes):
    """Places to look at: each stroke end (moved onto the line it almost touches) and each crossing."""
    points = np.vstack(strokes)
    stroke_id = np.repeat(np.arange(len(strokes)), [len(s) for s in strokes])
    order = np.arange(len(points))

    def other_ink(i):
        # Points of other strokes, or of the same stroke but much further along it
        return (stroke_id != stroke_id[i]) | (np.abs(order - order[i]) * STEP > 4 * SNAP)

    ends = {i for k in range(len(strokes)) for i in np.flatnonzero(stroke_id == k)[[0, -1]]}
    places = []
    for i in range(len(points)):
        distance = np.where(other_ink(i), np.hypot(*(points - points[i]).T), np.inf)
        nearest = distance.argmin()
        if distance[nearest] < (SNAP if i in ends else STEP):
            places.append(points[nearest])
        elif i in ends:
            places.append(points[i])
    return places


def find_corners(stroke):
    """Points of one stroke where the direction changes sharply."""
    s = smooth_stroke(stroke)
    k = round(CORNER_ARM / STEP)
    turns = np.zeros(len(s))
    for i in range(k, len(s) - k):
        turns[i] = turn_angle(s[i - k], s[i], s[i + k])
    corners = []
    while turns.max() > CORNER_ANGLE:
        i = turns.argmax()
        corners.append(s[i])
        turns[max(0, i - k):i + k + 1] = 0  # one corner gives one landmark
    return corners


def find_dots(strokes):
    """Dots of a switch: small curled strokes or taps. Return a list of (center, radius)."""
    dots = []  # each dot is a list of strokes
    for s in strokes:
        size = np.hypot(*np.ptp(s, axis=0))
        is_tap = size < SNAP / 2
        if size < DOT_SIZE and (is_tap or length(s) > DOT_CURL * size):
            same, others = [s], []
            for dot in dots:  # strokes close together are one dot
                if np.hypot(*(np.vstack(dot).mean(axis=0) - s.mean(axis=0))) < DOT_SIZE:
                    same += dot
                else:
                    others.append(dot)
            dots = others + [same]
    circles = []
    for dot in dots:
        points = np.vstack(dot)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        circles.append((center, np.hypot(*(points - center).T).max() + SNAP))
    return circles


def find_landmarks(drawing):
    """Return the positions of the endpoints, junctions and corners, and the dots (center, radius)."""
    strokes = [resample(s) for s in normalize(drawing)]
    endpoints, junctions, corners = [], [], []

    def is_new(place, landmarks):
        return all(np.hypot(*(place - p)) > SNAP for p in landmarks)

    places = [(p, lines_leaving(p, strokes)) for p in touching_places(strokes)]
    places.sort(key=lambda x: -len(x[1]))  # junctions first
    for place, lines in places:
        if len(lines) >= 3 and is_new(place, junctions):
            junctions.append(place)
        elif len(lines) == 2 and is_new(place, junctions + corners):
            if turn_angle(lines[0], place, lines[1]) > CORNER_ANGLE:
                corners.append(place)
        elif len(lines) == 1 and is_new(place, junctions + corners + endpoints):
            endpoints.append(place)
    for s in strokes:
        for c in find_corners(s):
            # a corner next to an endpoint is only a small hook of the pen
            if is_new(c, junctions + corners + endpoints):
                corners.append(c)

    # Landmarks inside a dot are only scribble: ignore them
    dots = find_dots(strokes)

    def outside_dots(landmarks):
        return [p for p in landmarks if all(np.hypot(*(p - c)) > radius for c, radius in dots)]

    return outside_dots(endpoints), outside_dots(junctions), outside_dots(corners), dots


# ---------- Features ----------

def simple_features(drawing):
    strokes = normalize(drawing)
    points = np.vstack(strokes)
    width, height = points.max(axis=0) - points.min(axis=0)
    lengths = [length(s) for s in strokes]
    total = sum(lengths)
    heights = sorted((np.ptp(s[:, 1]) for s in strokes), reverse=True)
    start_to_end = sum(np.hypot(*(s[-1] - s[0])) for s in strokes)
    return {
        "n_strokes": len(strokes),
        "ink_length": total,
        "width_share": width / (width + height),
        "straightness": start_to_end / total if total > 0 else 0,
        "longest_stroke_share": max(lengths) / total if total > 0 else 0,
        "height_ratio": heights[1] / heights[0] if len(strokes) > 1 and heights[0] > 0 else 0,
    }


def landmark_features(drawing):
    endpoints, junctions, corners, dots = find_landmarks(drawing)
    e, j, c = len(endpoints), len(junctions), len(corners)
    return {
        "n_endpoints": e,
        "n_junctions": j,
        "n_corners": c,
        "n_dots": len(dots),
        "junction_share": j / (e + j) if e + j > 0 else 0,
    }


def feature_table(folder, people):
    drawings, _ = load_drawings(folder, people)
    rows = []
    for d in drawings:
        row = {key: d[key] for key in ["id", "person", "round", "device_pair", "label"]}
        row.update(simple_features(d))
        row.update(landmark_features(d))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for name, people in [("features_dev.csv", {"P1", "P2", "P3", "P4", "P5"}),
                         ("features_test.csv", {"P6", "P7"})]:
        table = feature_table(folder, people)
        if table.empty:
            print(name, "not saved: no drawings of", sorted(people))
            continue
        table.to_csv(folder / name, index=False)
        print(name, "| rows:", len(table), "| features:", len(table.columns) - 5,
              "| empty values:", int(table.isna().sum().sum()))
