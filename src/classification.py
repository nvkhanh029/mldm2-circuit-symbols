"""Run development evaluation by default. --final runs the frozen P6-P7 test once."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INFO = ["id", "person", "round", "device_pair", "label"]
DEV_PEOPLE = {"P1", "P2", "P3", "P4", "P5"}


def preprocessing(kind, *, keep=None, variance_threshold=0.0, pca_variance=0.90):
    """Build an unfitted pipeline for input A, B or C in the task guide."""
    scale = ("scale", StandardScaler())
    if kind == "all":
        return Pipeline([scale])
    if kind == "selected":
        # Filter before scaling, while the original variances are still available.
        selector = SelectFromModel(
            RandomForestClassifier(n_estimators=100, random_state=0),
            threshold=-np.inf if keep is not None else "mean",
            max_features=None if keep is None else lambda X: min(keep, X.shape[1]),
        )
        return Pipeline([
            ("variance", VarianceThreshold(variance_threshold)),
            scale,
            ("importance", selector),
        ])
    if kind == "pca":
        return Pipeline([scale, ("pca", PCA(n_components=pca_variance, svd_solver="full"))])
    raise ValueError(f"Unknown input: {kind}")


def fitted_folds(table, pipeline):
    """Yield row positions and a fresh fitted pipeline, optionally ending in a classifier."""
    if list(table.columns[:5]) != INFO:
        raise ValueError(f"Expected the first five columns to be {INFO}")
    if set(table["person"]) != DEV_PEOPLE:
        raise ValueError("Development evaluation requires exactly P1-P5")
    if table.isna().any().any() or not table["id"].is_unique:
        raise ValueError("Expected complete rows with unique drawing IDs")

    X = table.iloc[:, 5:]
    y = table["label"]
    for train, valid in LeaveOneGroupOut().split(X, y, groups=table["person"]):
        fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        yield train, valid, fitted


def inputs():
    yield "all", "all", preprocessing("all")
    for keep in (5, 8, 10):
        yield "selected", f"top {keep}", preprocessing("selected", keep=keep)
    for variance in (0.80, 0.90):
        yield "pca", f"PCA {variance:.0%}", preprocessing("pca", pca_variance=variance)


def classifiers():
    for k in (1, 3, 5, 10):
        yield "knn", f"k={k}", KNeighborsClassifier(n_neighbors=k)
    for trees in (100, 200):
        for features in ("sqrt", 0.5):
            yield "random_forest", f"trees={trees} max_features={features}", RandomForestClassifier(
                n_estimators=trees, max_features=features, random_state=0, n_jobs=4
            )


def evaluate(table):
    """Reuse each fold's transformed data across classifiers, never across folds."""
    X = table.iloc[:, 5:]
    y = table["label"].to_numpy()
    scores = []
    predictions = {}
    for kind, setting, pipeline in inputs():
        runs = list(classifiers())
        for train, valid, fitted in fitted_folds(table, pipeline):
            X_train = fitted.transform(X.iloc[train])
            X_valid = fitted.transform(X.iloc[valid])
            for name, params, model in runs:
                key = (name, setting, params)
                if key not in predictions:
                    predictions[key] = np.empty(len(table), dtype=object)
                classifier = clone(model).fit(X_train, y[train])
                predictions[key][valid] = classifier.predict(X_valid)

        for name, params, _ in runs:
            predicted = predictions[name, setting, params]
            accuracy = pd.Series(predicted == y).groupby(table["person"].to_numpy()).mean()
            scores.append(dict(model=name, kind=kind, setting=setting, params=params,
                               **accuracy.to_dict(), mean=accuracy.mean(), std=accuracy.std(ddof=0)))

    # Equal weight per person. In a tie, keep the first setting tried.
    scores = pd.DataFrame(scores).sort_values("mean", ascending=False, kind="stable")
    winners = []
    for row in scores.drop_duplicates("model").itertuples():
        result = table[["id", "person", "label"]].copy()
        result["model"] = row.model
        result["predicted"] = predictions[row.model, row.setting, row.params]
        winners.append(result)
    return scores, pd.concat(winners, ignore_index=True)


def save_confusion(model, rows, labels, split="dev"):
    counts = confusion_matrix(rows["label"], rows["predicted"], labels=labels)
    matrix = pd.DataFrame(counts, index=labels, columns=labels)
    matrix.to_csv(f"data/confusion_{model}_{split}.csv", index_label="true_label")
    print(model, "pooled accuracy", counts.trace() / counts.sum())

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    image = ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.sum(axis=1).max())
    fig.colorbar(image, ax=ax, shrink=0.75, label="Drawings")
    ticks = range(len(labels))
    ax.set_xticks(ticks, labels, rotation=45, ha="right")
    ax.set_yticks(ticks, labels)
    name = "kNN" if model == "knn" else "Random forest"
    protocol = "P1–P5 leave-one-person-out" if split == "dev" else "P6–P7 final test"
    ax.set(title=f"{name}  |  {protocol}", xlabel="Predicted symbol",
           ylabel="True symbol")
    for (i, j), count in np.ndenumerate(counts):
        color = "white" if image.norm(count) > 0.55 else "#153355"
        ax.text(j, i, count, ha="center", va="center", color=color)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(f"figures/confusion_{model}_{split}.pdf")
    plt.close(fig)


def run_dev(dev):
    scores, predictions = evaluate(dev)
    scores.to_csv("data/scores_dev.csv", index=False)
    best = scores.drop_duplicates(["model", "kind"])
    print(best.to_string(index=False))
    predictions.to_csv("data/predictions_dev.csv", index=False)

    labels = sorted(dev["label"].unique())
    for model, rows in predictions.groupby("model"):
        save_confusion(model, rows, labels)


def frozen_models():
    # Both development winners use all standardized features.
    yield "knn", KNeighborsClassifier(n_neighbors=1, weights="uniform", metric="minkowski", p=2)
    yield "random_forest", RandomForestClassifier(
        n_estimators=200, max_features="sqrt", criterion="gini", max_depth=None,
        random_state=0, n_jobs=4
    )


def timed_predictions(dev, test, classifier):
    pipeline = Pipeline([("scale", StandardScaler()), ("classifier", classifier)])
    X_train, y_train = dev.iloc[:, 5:], dev["label"]
    X_test = test.iloc[:, 5:]
    start = perf_counter()
    pipeline.fit(X_train, y_train)
    fitted = perf_counter()
    predicted = pipeline.predict(X_test)
    end = perf_counter()
    return predicted, fitted - start, end - fitted


def check_split(dev, test):
    if list(dev.columns[:5]) != INFO or not dev.columns.equals(test.columns):
        raise ValueError("Inconsistent feature schema or column order")
    if dev.shape != (1636, 16) or dev["label"].nunique() != 11:
        raise ValueError("Unexpected development table")
    for frame, people in [(dev, DEV_PEOPLE), (test, {"P6", "P7"})]:
        if set(frame["person"]) != people or not frame["id"].is_unique:
            raise ValueError("Unexpected people or duplicate drawing IDs")
        if frame.isna().any().any() or not np.isfinite(frame.iloc[:, 5:].to_numpy()).all():
            raise ValueError("Missing or non-finite values")
    if set(dev["id"]) & set(test["id"]) or set(test["label"]) != set(dev["label"]):
        raise ValueError("Overlapping IDs or inconsistent classes")


def run_final(dev):
    output = Path("data/predictions_test.csv")
    marker = Path("data/final_test.started")
    if output.exists() or marker.exists():
        raise FileExistsError("Final test already started. Use saved predictions for analysis.")
    test = pd.read_csv("data/features_test.csv")
    check_split(dev, test)
    # Exclusive creation also blocks two concurrent launches.
    marker.touch(exist_ok=False)
    for name, classifier in frozen_models():
        predicted, train_s, predict_s = timed_predictions(dev, test, classifier)
        rows = test[["id", "person", "label"]].copy()
        rows["model"] = name
        rows["predicted"] = predicted
        first = name == "knn"
        rows.to_csv(output, index=False, mode="x" if first else "a", header=first)
        score = dict(model=name, drawings=len(rows), accuracy=(predicted == rows["label"]).mean(),
                     train_seconds=train_s, predict_seconds=predict_s)
        pd.DataFrame([score]).to_csv("data/scores_test.csv", index=False,
                                     mode="x" if first else "a", header=first)
        print(score)

    # Charts can be reproduced from disk without running either model again.
    predictions = pd.read_csv(output)
    for model, rows in predictions.groupby("model"):
        save_confusion(model, rows, sorted(dev["label"].unique()), split="test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Run the one-time final evaluation")
    args = parser.parse_args()
    dev = pd.read_csv("data/features_dev.csv")
    if args.final:
        run_final(dev)
    else:
        run_dev(dev)
