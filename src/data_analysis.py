"""Data analysis: number of drawings, and mean / std of each feature.

Usage (from the root folder): python src/data_analysis.py data
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from load_data import load_drawings

folder = Path(sys.argv[1])
dev = {"P1", "P2", "P3", "P4", "P5"}
everyone = dev | {"P6", "P7"}
Path("figures").mkdir(exist_ok=True)

# ---------- Part 1: number of drawings (needs the raw JSON files) ----------
raw = []
for path in folder.glob("*.json"):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["mode"] == "main":
        raw += data["drawings"]

if raw:
    kept, removed = load_drawings(folder, everyone)
    before = pd.DataFrame([d for d in raw if d["person"] in everyone])
    after = pd.DataFrame(kept)

    for column in ["label", "person", "device_pair"]:
        b, a = before, after
        if column != "person":          # P1-P5 only for symbols and devices
            b = b[b["person"].isin(dev)]
            a = a[a["person"].isin(dev)]
        table = pd.DataFrame({"before": b[column].value_counts(),
                              "after": a[column].value_counts()}).fillna(0).astype(int).sort_index()
        print("\n", table, "\nTotal after cleaning:", table["after"].sum())
        table.to_csv(folder / f"count_by_{column}.csv")

        table["after"].plot.bar()
        plt.title(f"Drawings by {column} (after cleaning)")
        plt.xlabel(column)
        plt.ylabel("Number of drawings")
        plt.tight_layout()
        plt.savefig(f"figures/count_by_{column}.png", dpi=300)
        plt.close()

    print("\nRemoved, by reason:")
    print(pd.Series([reason for _, reason in removed]).value_counts())
else:
    print("No raw JSON files: part 1 is skipped.")

# ---------- Part 2: mean and std of each feature, P1-P5 ----------
features = pd.read_csv(folder / "features_dev.csv")
values = features.iloc[:, 5:]           # the first 5 columns are information
stats = pd.DataFrame({"mean": values.mean(), "std": values.std()}).round(3)
print("\nRows:", len(features), "| people:", sorted(features["person"].unique()))
print(stats)
stats.to_csv(folder / "feature_mean_std.csv")