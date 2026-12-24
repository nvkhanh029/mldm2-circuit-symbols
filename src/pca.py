"""Describe the structure of the features with PCA, on P1-P5.

This is a descriptive study: all of P1-P5 is used together, and the result is
not used to train the models.

Usage: python src/pca.py
Saves: figures/pca_variance.pdf and figures/pca_2d.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_INFO = 5       # the first five columns are information, all others are features
N_WEIGHTS = 5    # number of features listed for each component

# One color and one marker for each symbol, so that no symbol depends on color only
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#4a3aa7", "#e34948", "#7f7f7f", "#000000", "#8c564b"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "p"]


def pca(features):
    """The five steps of the lecture, on the standardized features."""
    # Step 1: center the data. Dividing by the standard deviation also standardizes it
    z = (features - features.mean(axis=0)) / features.std(axis=0, ddof=1)
    # Step 2: covariance matrix
    covariance = np.cov(z, rowvar=False)
    # Step 3: eigenvalues (variance of each component) and eigenvectors (its direction)
    values, vectors = np.linalg.eigh(covariance)
    # Step 4: order the components from the largest variance to the smallest
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    # The sign of an eigenvector is free: make its largest weight positive
    largest = np.abs(vectors).argmax(axis=0)
    vectors = vectors * np.sign(vectors[largest, np.arange(len(values))])
    # Step 5: project the data on the components
    return values, vectors, z @ vectors


def components_needed(cumulative, share):
    """Smallest number of components that keeps at least this share of the variance."""
    return int(np.argmax(cumulative >= share)) + 1


def plot_variance(share, cumulative, path):
    number = np.arange(1, len(share) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(number, share * 100, width=0.6, color="#2a78d6", label="Each component")
    ax.plot(number, cumulative * 100, color="#eb6834", linewidth=2, marker="o", label="Cumulative")
    for level in (0.8, 0.9):
        k = components_needed(cumulative, level)
        ax.axhline(level * 100, color="0.6", linewidth=0.8, linestyle="--", zorder=0)
        ax.annotate(f"{level:.0%}: {k} components", (k, cumulative[k - 1] * 100),
                    xytext=(10, -16), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_xticks(number)
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_2d(scores, labels, share, path):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for symbol, color, marker in zip(sorted(set(labels)), COLORS, MARKERS):
        points = scores[labels == symbol]
        ax.scatter(points[:, 0], points[:, 1], s=20, color=color, marker=marker,
                   alpha=0.6, linewidths=0, label=symbol)
    ax.set_xlabel(f"Component 1 ({share[0]:.1%} of the variance)")
    ax.set_ylabel(f"Component 2 ({share[1]:.1%} of the variance)")
    ax.spines[["top", "right"]].set_visible(False)
    legend = ax.legend(title="Symbol", loc="center left", bbox_to_anchor=(1, 0.5),
                       frameon=False, markerscale=1.6)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    table = pd.read_csv("data/features_dev.csv")
    assert set(table["person"]) <= {"P1", "P2", "P3", "P4", "P5"}, "only P1-P5 may be used"
    names = table.columns[N_INFO:]
    values, vectors, scores = pca(table[names].to_numpy(dtype=float))
    share = values / values.sum()
    cumulative = share.cumsum()

    print("drawings:", len(table), "| features:", len(names))
    print("\ncomponent  eigenvalue  variance  cumulative")
    for i in range(len(share)):
        print(f"{i + 1:9d}  {values[i]:10.3f}  {share[i]:8.1%}  {cumulative[i]:10.1%}")
    for level in (0.8, 0.9):
        print(f"components for {level:.0%}:", components_needed(cumulative, level))
    for i in range(2):
        weights = pd.Series(vectors[:, i], index=names)
        top = weights.abs().sort_values(ascending=False).index[:N_WEIGHTS]
        print(f"\nlargest weights of component {i + 1}:")
        print(weights[top].round(2).to_string())
    print("\nmean position of each symbol:")
    means = pd.DataFrame(scores[:, :2], columns=["component 1", "component 2"])
    print(means.groupby(table["label"]).mean().round(2).to_string())

    Path("figures").mkdir(exist_ok=True)
    plot_variance(share, cumulative, "figures/pca_variance.pdf")
    plot_2d(scores, table["label"].to_numpy(), share, "figures/pca_2d.pdf")
    print("\nsaved: figures/pca_variance.pdf, figures/pca_2d.pdf")
