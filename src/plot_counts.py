"""Figures 1-4: number of drawings.

Usage (from the root folder): python src/plot_counts.py
"""
import json
from pathlib import Path
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_data import load_drawings
kept, removed = load_drawings("data", {f"P{i}" for i in range(1, 8)})
a = pd.DataFrame(kept)
dev = a[a.person <= "P5"]
Path("figures").mkdir(exist_ok=True)
out = "figures/"
for col, data, name in [("label", dev, "Symbol (P1-P5)"), ("person", a, "Person"), ("device_pair", dev, "Device pair (P1-P5)")]:
    c = data[col].value_counts().sort_index()
    plt.figure(figsize=(9, 5))
    bars = plt.bar(c.index, c.values)
    plt.bar_label(bars)
    plt.title(f"Drawings by {name}, after cleaning")
    plt.ylabel("Number of drawings"); plt.xticks(rotation=30, ha="right")
    plt.tight_layout(); plt.savefig(out + f"count_by_{col}.pdf"); plt.close()
t = pd.crosstab(a.person, a.device_pair)
plt.figure(figsize=(9, 5))
plt.imshow(t, cmap="Blues", vmin=0, aspect="auto"); plt.colorbar(label="Number of drawings")
plt.xticks(range(t.shape[1]), t.columns, rotation=30, ha="right"); plt.yticks(range(t.shape[0]), t.index)
for i in range(t.shape[0]):
    for j in range(t.shape[1]):
        v = t.iat[i, j]; plt.text(j, i, v, ha="center", va="center", color="white" if v > 100 else "black")
plt.title("Drawings by person and device pair, after cleaning")
plt.tight_layout(); plt.savefig(out + "count_person_x_device_pair.pdf"); plt.close()

# ---------- Tables: before cleaning, after cleaning, removed ----------
raw = []
for path in Path("data").glob("*.json"):
    content = json.loads(path.read_text(encoding="utf-8"))
    if content["mode"] == "main":
        raw += content["drawings"]
before = pd.DataFrame(raw)

for col in ["label", "person", "device_pair"]:
    b, after = before, a
    if col != "person":                  # symbols and devices: P1-P5 only
        b, after = b[b.person <= "P5"], dev
    table = pd.DataFrame({"before": b[col].value_counts(), "after": after[col].value_counts()})
    table = table.fillna(0).astype(int).sort_index()
    table["removed"] = table["before"] - table["after"]
    print("\n", table)

print("\nRemoved, by reason (P1-P7):")
print(pd.Series([reason for _, reason in removed]).value_counts())