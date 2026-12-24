"""Leave-one-person-out evaluation on the development table (P1-P5)."""

import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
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
            RandomForestClassifier(random_state=0),
            threshold="-inf" if keep is not None else "mean",
            max_features=keep,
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
    if not table["id"].is_unique:
        raise ValueError("Drawing IDs must be unique")

    X = table.iloc[:, 5:]
    y = table["label"]
    for train, valid in LeaveOneGroupOut().split(X, y, groups=table["person"]):
        fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        yield train, valid, fitted


def evaluate(table, pipeline):
    """Predict each drawing once, preserving table order for later scoring."""
    predictions = table[["id", "person", "label"]].copy()
    predictions["predicted"] = pd.NA
    for _, valid, fitted in fitted_folds(table, pipeline):
        predictions.iloc[valid, -1] = fitted.predict(table.iloc[valid, 5:])
    return predictions


if __name__ == "__main__":
    # Check the fold splits and transformations without tuning or scoring models.
    dev = pd.read_csv("data/features_dev.csv")
    for kind in ("all", "selected", "pca"):
        print(f"{kind} | validation person | train rows | validation rows | features")
        for train, valid, fitted in fitted_folds(dev, preprocessing(kind)):
            person = dev["person"].iloc[valid[0]]
            transformed = fitted.transform(dev.iloc[valid, 5:])
            print(kind, person, len(train), len(valid), transformed.shape[1], sep=" | ")
