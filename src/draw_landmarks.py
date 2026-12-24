"""Draw the detected landmarks for a check by eye.

One row per symbol, with one random drawing of each person P1-P5.

Usage: python src/draw_landmarks.py data
Saves: data/landmark_check.png (private, never in figures/)
"""
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import find_landmarks, normalize
from load_data import load_drawings

PEOPLE = ["P1", "P2", "P3", "P4", "P5"]
MARKS = [("endpoints", "o", "tab:blue"), ("junctions", "s", "tab:red"), ("corners", "^", "tab:green")]


def draw(ax, drawing):
    for s in normalize(drawing):
        ax.plot(s[:, 0], s[:, 1], color="0.6", linewidth=1.5, marker="." if len(s) == 1 else None)
    *landmarks, dots = find_landmarks(drawing)
    for (name, marker, color), places in zip(MARKS, landmarks):
        ax.scatter([p[0] for p in places], [p[1] for p in places], marker=marker, s=45,
                   facecolors="none", edgecolors=color, linewidths=1.8, label=name, zorder=3)
    for center, radius in dots:
        ax.add_patch(plt.Circle(center, radius, color="tab:orange", alpha=0.35))
    e, j, c = [len(places) for places in landmarks]
    ax.set_title(f"{drawing['id']}\nE {e}  J {j}  C {c}  dots {len(dots)}", fontsize=9)
    ax.set_aspect("equal")
    ax.margins(0.1)
    ax.invert_yaxis()  # y grows downward in the drawings
    ax.set_xticks([])
    ax.set_yticks([])


if __name__ == "__main__":
    drawings, _ = load_drawings(sys.argv[1], set(PEOPLE))
    labels = sorted({d["label"] for d in drawings})
    random.seed(0)
    fig, axes = plt.subplots(len(labels), len(PEOPLE), figsize=(16, 2.3 * len(labels)))
    for row, label in zip(axes, labels):
        for ax, person in zip(row, PEOPLE):
            draw(ax, random.choice([d for d in drawings if d["label"] == label and d["person"] == person]))
        row[0].set_ylabel(label, fontsize=11, rotation=0, labelpad=60, va="center")
    handles, names = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Circle((0, 0), 1, color="tab:orange", alpha=0.35))
    names.append("dots")
    fig.legend(handles, names, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = Path(sys.argv[1]) / "landmark_check.png"
    fig.savefig(out, dpi=100)
    print("saved:", out)
