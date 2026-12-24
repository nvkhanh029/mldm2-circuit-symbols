"""Check whether the symbols form natural groups, on P1-P5.

k-means and AHC (complete linkage) get only the standardized features. The
labels are used only afterwards, to score the clusters.

Usage: python src/clustering.py
Saves: figures/clustering_symbols.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

N_INFO = 5  # the first five columns are information, all others are features
K = 11      # number of symbols


def accuracy(counts):
    """Lecture formula: add the count of the most frequent symbol of each cluster,
    then divide by the number of drawings. `counts` has one column per cluster."""
    return counts.max(axis=0).sum() / counts.to_numpy().sum()


def count_table(labels, clusters):
    """Number of drawings of each symbol (row) in each cluster (column).

    The clusters are ordered by their most frequent symbol and numbered from 1,
    only to make the table easier to read.
    """
    counts = pd.crosstab(labels, clusters)
    order = sorted(counts.columns, key=lambda c: (counts[c].argmax(), -counts[c].max()))
    counts = counts[order]
    counts.columns = range(1, len(order) + 1)
    return counts


def plot_counts(tables, path):
    fig, axes = plt.subplots(1, len(tables), figsize=(13, 5.2), sharey=True, layout="constrained")
    top = max(t.to_numpy().max() for t in tables.values())
    for ax, (method, counts) in zip(axes, tables.items()):
        image = ax.imshow(counts, cmap="Blues", vmin=0, vmax=top)
        for row in range(counts.shape[0]):
            for column in range(counts.shape[1]):
                n = counts.iat[row, column]
                if n > 0:
                    ax.text(column, row, n, ha="center", va="center", fontsize=8,
                            color="white" if n > top / 2 else "black")
        ax.set_xticks(range(counts.shape[1]), counts.columns)
        ax.set_yticks(range(counts.shape[0]), counts.index)
        ax.set_title(method)
        ax.set_xlabel("Cluster")
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Symbol")
    fig.colorbar(image, ax=axes, label="Number of drawings", shrink=0.8)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    table = pd.read_csv("data/features_dev.csv")
    assert set(table["person"]) <= {"P1", "P2", "P3", "P4", "P5"}, "only P1-P5 may be used"
    x = StandardScaler().fit_transform(table[table.columns[N_INFO:]])

    # k-means depends on its random start: run it 300 times and keep the run with the
    # smallest inertia. With 50 runs, the result still changed with the random seed
    methods = {
        "k-means": KMeans(n_clusters=K, n_init=300, random_state=0),
        "AHC, complete linkage": AgglomerativeClustering(n_clusters=K, metric="euclidean",
                                                         linkage="complete"),
    }
    tables, scores = {}, []
    for method, model in methods.items():
        clusters = model.fit_predict(x)  # no labels here
        tables[method] = count_table(table["label"], clusters)
        scores.append({
            "method": method,
            "Davies-Bouldin": davies_bouldin_score(x, clusters),
            "Accuracy": accuracy(tables[method]),
            "NMI": normalized_mutual_info_score(table["label"], clusters, average_method="geometric"),
        })
    print("drawings:", len(table), "| features:", x.shape[1], "| K:", K)
    print(pd.DataFrame(scores).round(3).to_string(index=False))
    for method, counts in tables.items():
        print(f"\n{method}")
        print(counts.to_string())

    Path("figures").mkdir(exist_ok=True)
    plot_counts(tables, "figures/clustering_symbols.pdf")
    print("\nsaved: figures/clustering_symbols.pdf")
