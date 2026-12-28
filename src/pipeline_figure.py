"""Draw the project pipeline figure.

Output: figures/pipeline.pdf (vector PDF, 16 x 9 inches).
Usage: python3 src/pipeline_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

W, H = 1152, 648  # 16 x 9 inches at 72 points per inch
OUT = Path("figures/pipeline.pdf")

NAVY = "#24425E"
INK = "#1F2A35"
MUTED = "#5B6B7C"
RULE = "#D7E0E9"
BOX_EDGE = "#A9B9C9"
WHITE = "#FFFFFF"
ARROW = "#4C6078"
DEV_FILL, DEV_EDGE, DEV_TEXT = "#EAF2FB", "#3D77B5", "#173F6B"
TEST_FILL, TEST_EDGE, TEST_TEXT = "#FDF2E3", "#C57C1E", "#7A4A0B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
})

checks = []


def text(ax, x, y, s, size, bold=False, color=INK, align="left", max_width=None):
    artist = ax.text(
        x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
        color=color, ha=align, va="baseline", zorder=3,
    )
    if max_width is not None:
        checks.append((artist, max_width))
    return artist


def box(ax, x, y_top, w, h, fill, stroke=None, lw=1.0, r=0.0):
    if r:
        patch = FancyBboxPatch(
            (x, y_top), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fill, edgecolor=stroke or "none", linewidth=lw, zorder=1,
        )
    else:
        patch = Rectangle(
            (x, y_top), w, h, facecolor=fill,
            edgecolor=stroke or "none", linewidth=lw, zorder=1,
        )
    ax.add_patch(patch)


def arrow(ax, x1, x2, y):
    ax.annotate(
        "", xy=(x2, y), xytext=(x1, y),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.5,head_width=0.3",
            color=ARROW, lw=2.2, mutation_scale=16, shrinkA=0, shrinkB=0,
        ),
        zorder=2,
    )


STAGES = [
    {
        "title": ["Drawings (JSON)"],
        "sub": "input data",
        "lines": [
            "11 hand-drawn",
            "circuit-symbol classes",
            "drawn by P1\u2013P7",
            "on 5 device pairs",
            "raw strokes + labels",
        ],
    },
    {
        "title": ["Cleaning"],
        "sub": "src/load_data.py",
        "lines": [
            "exact repeated points",
            "removed",
            "tiny marks (< 10 px),",
            "whole drawings only",
            "visual removal list:",
            "wrong label, stray",
            "stroke, extra ink,",
            "unfinished, missing line",
        ],
    },
    {
        "title": ["Landmark features"],
        "sub": "src/features.py",
        "lines": [
            "scale by ink-box",
            "diagonal",
            "snap, smooth",
            "corners (turn > 55\u00b0), dots",
            "11 features per drawing:",
            "6 stroke + 5 landmark",
        ],
    },
    {
        "title": ["Feature selection", "or PCA"],
        "sub": "fitted inside each training fold",
        "lines": [
            "A  all features:",
            "   standardize",
            "B  variance filter,",
            "   standardize, then",
            "   RF importance",
            "C  standardize, then",
            "   PCA (80\u201390% variance)",
        ],
    },
    {
        "title": ["Models"],
        "sub": "tuned on P1\u2013P5",
        "lines": [
            "kNN  (tune k)",
            "random forest",
            "   number of trees,",
            "   features per split",
            "decision tree:",
            "   building block of",
            "   random forest",
        ],
    },
    {
        "title": ["Evaluation"],
        "sub": "accuracy \u00b7 confusion matrix",
        "lines": [
            "Development (P1\u2013P5):",
            "leave-one-person-out",
            "cross-validation, 5 folds",
            "Final test (P6\u2013P7):",
            "fit on all P1\u2013P5,",
            "predict once",
            "running time measured",
        ],
    },
]

MARGIN = 36
BOX_TOP = 68
BOX_H = 252
GAP = 28
BOX_W = (W - 2 * MARGIN - GAP * (len(STAGES) - 1)) / len(STAGES)


def draw(ax):
    text(ax, MARGIN, 46, "Pipeline: hand-drawn circuit-symbol recognition", 20, True, NAVY)

    for i, stage in enumerate(STAGES):
        x = MARGIN + i * (BOX_W + GAP)
        box(ax, x, BOX_TOP, BOX_W, BOX_H, WHITE, BOX_EDGE, 1.2, 9)
        ax.add_patch(Circle((x + 20, BOX_TOP + 21), 10, facecolor=NAVY, edgecolor="none", zorder=2))
        text(ax, x + 20, BOX_TOP + 25, str(i + 1), 10.5, True, WHITE, "center")
        shift = 14 * (len(stage["title"]) - 1)
        for j, title in enumerate(stage["title"]):
            text(ax, x + 37, BOX_TOP + 26 + 14 * j, title, 12.2, True, NAVY,
                 max_width=BOX_W - 37 - 6)
        text(ax, x + 12, BOX_TOP + 58 + shift, stage["sub"], 9.0, False, MUTED,
             max_width=BOX_W - 24)
        rule_y = BOX_TOP + 68 + shift
        ax.plot([x + 12, x + BOX_W - 12], [rule_y, rule_y], color=RULE, lw=0.8, zorder=2)
        y = BOX_TOP + 90 + shift
        for entry in stage["lines"]:
            text(ax, x + 12, y, entry, 10.0, False, INK, max_width=BOX_W - 24)
            y += 16.5
        if i < len(STAGES) - 1:
            arrow(ax, x + BOX_W + 4, x + BOX_W + GAP - 4, BOX_TOP + BOX_H / 2)

    band_top, band_h = 348, 196
    dev_w, test_w, band_gap = 632, 424, 24
    dev_x = MARGIN
    test_x = MARGIN + dev_w + band_gap

    box(ax, dev_x, band_top, dev_w, band_h, DEV_FILL, DEV_EDGE, 1.5, 10)
    text(ax, dev_x + 20, band_top + 44, "Development set \u2014 P1\u2013P5", 13.5, True, DEV_TEXT)
    for k, entry in enumerate([
        "1,636 drawings after cleaning",
        "Used for all analysis, tuning and choices: thresholds, feature list, model settings.",
        "Leave-one-person-out cross-validation: 5 folds, one person held out per fold.",
        "Standardization, feature selection and PCA are fitted inside each training fold only.",
    ]):
        text(ax, dev_x + 20, band_top + 86 + 23 * k, entry, 10.2, False, DEV_TEXT,
             max_width=dev_w - 40)

    box(ax, test_x, band_top, test_w, band_h, TEST_FILL, TEST_EDGE, 1.5, 10)
    text(ax, test_x + 20, band_top + 44, "Final test set \u2014 P6\u2013P7", 13.5, True, TEST_TEXT)
    for k, entry in enumerate([
        "658 drawings (before cleaning)",
        "One final evaluation only, after all",
        "settings are fixed: fit on all P1\u2013P5,",
        "predict P6\u2013P7 once.",
    ]):
        text(ax, test_x + 20, band_top + 86 + 23 * k, entry, 10.2, False, TEST_TEXT,
             max_width=test_w - 40)

    text(ax, W / 2, 594,
         "All thresholds, features and settings are chosen on P1\u2013P5 only. "
         "P6\u2013P7 are used once, for the final test.",
         9.2, False, MUTED, "center", max_width=W - 2 * MARGIN)


def main():
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    draw(ax)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist, max_width in checks:
        width = artist.get_window_extent(renderer).width
        if width > max_width + 0.5:
            raise ValueError(
                f"text is too wide ({width:.1f} > {max_width:.1f}): {artist.get_text()!r}"
            )

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, format="pdf")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
