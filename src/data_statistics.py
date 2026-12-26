"""Statistics on P1-P5. Usage (from the root folder): python src/data_statistics.py"""
import pandas as pd

from features import feature_table
from load_data import load_drawings

people = {"P1", "P2", "P3", "P4", "P5"}

# 1. Strokes and points per drawing
drawings, removed = load_drawings("data", people)
rows = []
for d in drawings:
    rows.append({"symbol": d["label"],
                 "strokes": len(d["strokes"]),
                 "points": sum(len(s["points"]) for s in d["strokes"])})
table = pd.DataFrame(rows).groupby("symbol").agg(["mean", "std", "min", "max"]).round(1)
print("Drawings:", len(rows))
print(table.to_string())

# 2. Almost constant features: one value in more than 95% of the drawings
features = pd.DataFrame(feature_table("data", people))
values = features.iloc[:, 5:]           # the first 5 columns are information
print("\nShare of the most common value:")
for name in values.columns:
    share = values[name].value_counts(normalize=True).iloc[0]
    note = "  <-- almost constant" if share > 0.95 else ""
    print(f"{name}: {share:.1%}{note}")

# 3. Strongly correlated pairs: |r| >= 0.9
r = values.corr()
names = list(values.columns)
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        pairs.append((names[i], names[j], round(r.iloc[i, j], 2)))
pairs.sort(key=lambda p: abs(p[2]), reverse=True)
print("\nStrong pairs:", [p for p in pairs if abs(p[2]) >= 0.9])
print("Five strongest pairs:", pairs[:5])
print("\nMean and std:")
print(values.agg(["mean", "std"]).T.round(3))