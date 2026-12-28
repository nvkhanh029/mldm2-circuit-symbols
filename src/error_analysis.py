"""Error analysis on the predictions made by D.

Reads data/predictions_dev.csv (P1-P5) and, when it exists,
data/predictions_test.csv (P6-P7), and reports, for kNN and random forest:
- accuracy and number of errors,
- the most frequent confused pairs (correct symbol, predicted symbol),
- the number of errors for each person.
When the raw JSON drawings are in data/, it also draws 2-3 wrongly
classified drawings for each of the most frequent pairs into
data/error_pictures/, and one picture for every wrongly classified drawing
into data/wrong_items/ with index.csv (private, never committed).

Usage: python3 src/error_analysis.py
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from load_data import load_drawings

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "data" / "predictions_dev.csv"
TEST_PREDICTIONS = ROOT / "data" / "predictions_test.csv"
DATA = ROOT / "data"
PICTURES = DATA / "error_pictures"
TEST_PICTURES = PICTURES / "test"
WRONG_ITEMS = DATA / "wrong_items"
COLUMNS = ["id", "person", "label", "model", "predicted"]
MODELS = ["knn", "random_forest"]
DEV_PEOPLE = {"P1", "P2", "P3", "P4", "P5"}
TEST_PEOPLE = {"P6", "P7"}
TOP = 5
PICTURES_PER_PAIR = 3


def read_predictions(path, people):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"expected columns {COLUMNS}, got {reader.fieldnames}")
        rows = list(reader)
    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model]
        ids = [r["id"] for r in model_rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate drawing id for model {model}")
        for r in model_rows:
            if r["person"] not in people:
                raise ValueError(f"person outside {sorted(people)}: {r['person']}")
    if {r["model"] for r in rows} != set(MODELS):
        raise ValueError(f"expected models {MODELS}")
    return rows


def errors_of(rows, model):
    return [r for r in rows if r["model"] == model and r["label"] != r["predicted"]]


def most_frequent_pairs(errors, top=TOP):
    """Pairs sorted by error count; ties at place top are kept."""
    counts = Counter((r["label"], r["predicted"]) for r in errors)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return []
    cutoff = ranked[top - 1][1]
    return [(pair, n) for pair, n in ranked if n >= cutoff]


def print_report(rows, path, title):
    drawings = len({r["id"] for r in rows})
    print(f"\n########## {title} ##########")
    print(f"Predictions: {path}")
    print(f"Rows: {len(rows)} | drawings: {drawings} | models: {', '.join(MODELS)}")

    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model]
        errors = errors_of(rows, model)
        accuracy = 1 - len(errors) / len(model_rows)
        print(f"\n===== {model} =====")
        print(f"Accuracy: {accuracy:.4f} | errors: {len(errors)} / {len(model_rows)}")

        pairs = most_frequent_pairs(errors)
        print(f"Most frequent confused pairs (correct -> predicted); "
              f"ties at place {TOP} included ({len(pairs)} pairs):")
        for rank, ((label, predicted), n) in enumerate(pairs, start=1):
            print(f"  {rank:>2}. {label} -> {predicted}: {n}")

        error_by_person = Counter(r["person"] for r in errors)
        total_by_person = Counter(r["person"] for r in model_rows)
        print("Errors per person:")
        for person in sorted(total_by_person):
            n_errors = error_by_person[person]
            n_total = total_by_person[person]
            print(f"  {person}: {n_errors} / {n_total} "
                  f"(accuracy {1 - n_errors / n_total:.4f})")

    wrong = defaultdict(set)
    for r in rows:
        if r["label"] != r["predicted"]:
            wrong[r["model"]].add(r["id"])
    both = wrong["knn"] & wrong["random_forest"]
    either = wrong["knn"] | wrong["random_forest"]
    print(f"\nDrawings wrong for both models: {len(both)}")
    print(f"Drawings wrong for at least one model: {len(either)} / {drawings}")


def draw_symbol(ax, drawing):
    for stroke in drawing["strokes"]:
        points = np.array([[p[0], p[1]] for p in stroke["points"]], dtype=float)
        if len(points) == 1 or np.allclose(points, points[0]):
            ax.plot(points[0, 0], points[0, 1], "o", color="black", markersize=4)
        else:
            ax.plot(points[:, 0], points[:, 1], color="black", linewidth=1.5)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


def draw_error_pictures(rows, people, out_dir):
    drawings, _ = load_drawings(DATA, people)
    if not drawings:
        print("\nNo raw JSON drawings in data/: error pictures skipped.")
        return
    by_id = {d["id"]: d for d in drawings}
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        errors = errors_of(rows, model)
        for (label, predicted), n in most_frequent_pairs(errors):
            chosen = sorted(
                (r for r in errors
                 if (r["label"], r["predicted"]) == (label, predicted)),
                key=lambda r: r["id"],
            )[:PICTURES_PER_PAIR]
            chosen = [r for r in chosen if r["id"] in by_id]
            if not chosen:
                continue
            fig, axes = plt.subplots(1, len(chosen), figsize=(3.2 * len(chosen), 3.8))
            axes = np.atleast_1d(axes)
            for ax, r in zip(axes, chosen):
                draw_symbol(ax, by_id[r["id"]])
                ax.set_title(
                    f"{r['id']}\nCorrect: {r['label']} | Predicted: {r['predicted']}",
                    fontsize=8,
                )
            fig.suptitle(f"{model}: {label} as {predicted} ({n} errors)", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.9))
            out = out_dir / f"{model}_{label}_as_{predicted}.png"
            fig.savefig(out, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print("saved", out)


def export_wrong_items(rows, people, out_dir, split):
    """Draw one picture for every drawing that is wrong for at least one model."""
    drawings, _ = load_drawings(DATA, people)
    if not drawings:
        print("\nNo raw JSON drawings in data/: wrong items skipped.")
        return []
    by_id = {d["id"]: d for d in drawings}
    label, person = {}, {}
    predicted = defaultdict(dict)
    for r in rows:
        label[r["id"]] = r["label"]
        person[r["id"]] = r["person"]
        predicted[r["id"]][r["model"]] = r["predicted"]
    wrong_ids = [i for i in sorted(predicted)
                 if any(predicted[i][m] != label[i] for m in MODELS)]
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    saved = 0
    for i in wrong_ids:
        if i not in by_id:
            continue
        fig, ax = plt.subplots(figsize=(3.2, 3.0))
        draw_symbol(ax, by_id[i])
        lines = [i, f"Correct: {label[i]}"]
        for model in MODELS:
            is_wrong = predicted[i][model] != label[i]
            mark = " (wrong)" if is_wrong else " (correct)"
            lines.append(f"{model}: {predicted[i][model]}{mark}")
            if is_wrong:
                index_rows.append({
                    "split": split, "id": i, "person": person[i],
                    "label": label[i], "model": model,
                    "predicted": predicted[i][model],
                })
        ax.set_title("\n".join(lines), fontsize=8)
        fig.savefig(out_dir / f"{i}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved += 1
    print(f"saved {saved} wrong items to {out_dir}")
    return index_rows


def analyse(path, people, out_dir, title, split):
    rows = read_predictions(path, people)
    print_report(rows, path, title)
    draw_error_pictures(rows, people, out_dir)
    return export_wrong_items(rows, people, WRONG_ITEMS, split)


if __name__ == "__main__":
    index = []
    index += analyse(PREDICTIONS, DEV_PEOPLE, PICTURES,
                     "Development set (P1-P5)", "dev")
    if TEST_PREDICTIONS.exists():
        index += analyse(TEST_PREDICTIONS, TEST_PEOPLE, TEST_PICTURES,
                         "Final test set (P6-P7)", "test")
    if index:
        WRONG_ITEMS.mkdir(parents=True, exist_ok=True)
        with open(WRONG_ITEMS / "index.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["split", "id", "person", "label", "model", "predicted"])
            writer.writeheader()
            writer.writerows(index)
        print("saved", WRONG_ITEMS / "index.csv")

