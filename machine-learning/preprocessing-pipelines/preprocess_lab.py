"""SUP08 preprocessing lab: mixed table, six pipeline variants, repeated CV and a holdout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 20261224
SPLIT_SEED = 0
MISSING_RATE = 0.10
NEIGHBORS = 7
VARIANTS = ("full", "no_scale", "mean", "no_indicators", "ordinal", "no_cat")
CATEGORICAL = ["radius_band", "texture_band"]
MISSING_NUMERIC = ["mean radius", "mean texture", "mean smoothness", "mean concavity", "worst radius", "worst area"]
_RAW = load_breast_cancer(as_frame=True)
NUMERIC: list[str] = [str(name) for name in _RAW.feature_names]


def load_table() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Breast-cancer features plus two fixed-cutoff bands and deterministic missingness."""
    raw = _RAW
    numeric = NUMERIC
    frame = raw.frame
    features = frame[numeric].copy()
    target = frame["target"].to_numpy()
    features["radius_band"] = pd.cut(features["mean radius"], bins=[0, 11, 14, 100], labels=["small", "medium", "large"]).astype("object")
    features["texture_band"] = pd.cut(features["mean texture"], bins=[0, 16, 20, 100], labels=["smooth", "medium", "rough"]).astype("object")
    rng = np.random.default_rng(SEED)
    for column in MISSING_NUMERIC + CATEGORICAL:
        count = round(MISSING_RATE * len(features))
        chosen = rng.choice(len(features), size=count, replace=False)
        features.loc[chosen, column] = np.nan
    return features, target, numeric


def split_data(features: pd.DataFrame, target: np.ndarray):
    """Same 60/20/20 stratified split as F05: train_test_split twice with seed 0."""
    x_train, x_rest, y_train, y_rest = train_test_split(features, target, test_size=0.40, random_state=SPLIT_SEED, stratify=target)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.50, random_state=SPLIT_SEED, stratify=y_rest)
    return x_train, x_val, x_test, y_train, y_val, y_test


def build_pipeline(variant: str = "full", unknown: str = "ignore", neighbors: int = NEIGHBORS) -> Pipeline:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    if variant == "no_scale":
        num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    elif variant == "mean":
        num_steps = [("imputer", SimpleImputer(strategy="mean", add_indicator=True)), ("scaler", StandardScaler())]
    elif variant == "no_indicators":
        num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=False)), ("scaler", StandardScaler())]
    else:
        num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())]
    num_pipe = Pipeline(num_steps)
    numeric = NUMERIC
    if variant == "no_cat":
        prep = ColumnTransformer([("num", num_pipe, numeric)])
    elif variant == "ordinal":
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]
        )
        prep = ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, CATEGORICAL)])
    else:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown=unknown, sparse_output=False)),
            ]
        )
        prep = ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", KNeighborsClassifier(n_neighbors=neighbors))])

def missing_summary(features: pd.DataFrame, target: np.ndarray, x_train: pd.DataFrame, x_val: pd.DataFrame, x_test: pd.DataFrame) -> dict[str, object]:
    parts = {"train": x_train, "validation": x_val, "test": x_test}
    out: dict[str, object] = {}
    for name, part in parts.items():
        miss = part.isna().sum()
        out[name] = {
            "rows": len(part),
            "positive": int(target[part.index.to_numpy()].sum()),
            "majority": round(float(target[part.index.to_numpy()].mean()), 4),
            "missing_cells": int(miss.sum()),
            "rows_with_missing": int(part.isna().any(axis=1).sum()),
            "numeric_missing": int(miss[NUMERIC].sum()),
            "categorical_missing": int(miss[CATEGORICAL].sum()),
            "by_column": {str(k): int(v) for k, v in miss.items() if v},
        }
    return out


def cv_summary(x_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, object]:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    folds = list(cv.split(x_train, y_train))
    scores: dict[str, dict[str, np.ndarray]] = {}
    features: dict[str, int] = {}
    for variant in VARIANTS:
        pipe = build_pipeline(variant)
        result = cross_validate(pipe, x_train, y_train, cv=folds, scoring={"auc": "roc_auc", "acc": "accuracy"}, error_score="raise")
        scores[variant] = {"auc": result["test_auc"], "acc": result["test_acc"]}
        fitted = build_pipeline(variant).fit(x_train, y_train)
        features[variant] = len(fitted.named_steps["prep"].get_feature_names_out())
    full = scores["full"]
    rows = []
    for variant in VARIANTS:
        entry: dict[str, object] = {
            "features": features[variant],
            "auc_mean": round(float(scores[variant]["auc"].mean()), 4),
            "auc_sd": round(float(scores[variant]["auc"].std(ddof=1)), 4),
            "acc_mean": round(float(scores[variant]["acc"].mean()), 4),
            "acc_sd": round(float(scores[variant]["acc"].std(ddof=1)), 4),
            "delta_auc": round(float((scores[variant]["auc"] - full["auc"]).mean()), 4),
            "delta_acc": round(float((scores[variant]["acc"] - full["acc"]).mean()), 4),
            "auc_wins_vs_full": int((scores[variant]["auc"] > full["auc"]).sum()),
            "auc_losses_vs_full": int((scores[variant]["auc"] < full["auc"]).sum()),
            "acc_wins_vs_full": int((scores[variant]["acc"] > full["acc"]).sum()),
            "acc_losses_vs_full": int((scores[variant]["acc"] < full["acc"]).sum()),
        }
        rows.append({"variant": variant, **entry})
    return {"folds": len(folds), "n_splits": 5, "n_repeats": 10, "variants": rows}


def holdout(x_train: pd.DataFrame, x_val: pd.DataFrame, x_test: pd.DataFrame, y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
    pipe = build_pipeline("full").fit(x_train, y_train)
    out: dict[str, object] = {}
    for name, x_part, y_part in (("validation", x_val, y_val), ("test", x_test, y_test)):
        pred = pipe.predict(x_part)
        proba = pipe.predict_proba(x_part)[:, 1]
        matrix = confusion_matrix(y_part, pred)
        out[name] = {
            "rows": len(y_part),
            "accuracy": round(float(accuracy_score(y_part, pred)), 4),
            "auc": round(float(roc_auc_score(y_part, proba)), 4),
            "majority": round(float((y_part == 1).mean()), 4),
            "confusion": matrix.tolist(),
            "malignant_correct": int(matrix[0, 0]),
            "malignant_as_benign": int(matrix[0, 1]),
            "benign_as_malignant": int(matrix[1, 0]),
            "benign_correct": int(matrix[1, 1]),
            "malignant_total": int(matrix[0].sum()),
            "benign_total": int(matrix[1].sum()),
        }
    return out


def learned(x_train: pd.DataFrame, x_val: pd.DataFrame, y_train: np.ndarray) -> dict[str, object]:
    pipe = build_pipeline("full").fit(x_train, y_train)
    prep = pipe.named_steps["prep"]
    num_pipe = prep.named_transformers_["num"]
    imputer = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]
    cat_pipe = prep.named_transformers_["cat"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    onehot = cat_pipe.named_steps["onehot"]
    names = list(prep.get_feature_names_out())
    probe = x_val.iloc[[0]].copy()
    probe["texture_band"] = "unseen"
    ignore_pipe = build_pipeline("full", unknown="ignore").fit(x_train, y_train)
    ignore_matrix = ignore_pipe.named_steps["prep"].transform(probe)
    probe_onehot = ignore_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"].transform(probe[CATEGORICAL].to_numpy())
    error_pipe = build_pipeline("full", unknown="error").fit(x_train, y_train)
    error_type = None
    error_message = None
    try:
        error_pipe.predict(probe)
    except ValueError as exc:
        error_type = type(exc).__name__
        error_message = str(exc).split(" during transform")[0]
    return {
        "feature_count": len(names),
        "feature_names": names,
        "numeric_count": 30,
        "indicator_count": len(imputer.indicator_.features_),
        "onehot_count": int(sum(len(c) for c in onehot.categories_)),
        "medians": {column: round(float(imputer.statistics_[NUMERIC.index(column)]), 4) for column in MISSING_NUMERIC},
        "means": {column: round(float(imputer.statistics_[NUMERIC.index(column)]), 4) for column in MISSING_NUMERIC},
        "most_frequent": {column: str(cat_imputer.statistics_[i]) for i, column in enumerate(CATEGORICAL)},
        "categories": {column: [str(v) for v in onehot.categories_[i]] for i, column in enumerate(CATEGORICAL)},
        "scaler_means": {"mean radius": round(float(scaler.mean_[NUMERIC.index("mean radius")]), 4), "worst area": round(float(scaler.mean_[NUMERIC.index("worst area")]), 4)},
        "probe": {
            "rows": 1,
            "unseen_value": "unseen",
            "ignore_shape": list(ignore_matrix.shape),
            "radius_dummies": [int(v) for v in probe_onehot[0][:3]],
            "texture_dummies": [int(v) for v in probe_onehot[0][-3:]],
            "ignore_prediction": int(ignore_pipe.predict(probe)[0]),
            "ignore_benign_probability": round(float(ignore_pipe.predict_proba(probe)[0, 1]), 4),
            "error_type": error_type,
            "error_message": error_message,
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/preprocessing.json")
    args = parser.parse_args()
    features, target, _ = load_table()
    x_train, x_val, x_test, y_train, y_val, y_test = split_data(features, target)
    payload = {
        "settings": {"seed": SEED, "split_seed": SPLIT_SEED, "missing_rate": MISSING_RATE, "neighbors": NEIGHBORS, "variants": list(VARIANTS), "bands": {"radius": [11, 14], "texture": [16, 20]}, "cv": "RepeatedStratifiedKFold(n_splits=5, n_repeats=10)"},
        "dataset": {"rows": len(features), "numeric_columns": 30, "band_columns": 2, "raw_columns": 32, "benign": int(target.sum()), "malignant": int((target == 0).sum()), "missing_cells": int(features.isna().sum().sum())},
        "missing": missing_summary(features, target, x_train, x_val, x_test),
        "cv": cv_summary(x_train, y_train),
        "holdout": holdout(x_train, x_val, x_test, y_train, y_val, y_test),
        "learned": learned(x_train, x_val, y_train),
    }
    import json

    path = Path(args.out)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("missing", {k: {"rows": v["rows"], "missing": v["missing_cells"], "rows_with_missing": v["rows_with_missing"]} for k, v in payload["missing"].items()})
    print("cv", [(row["variant"], row["auc_mean"], row["auc_sd"], row["acc_mean"], row["features"], row["delta_auc"], row["auc_wins_vs_full"], row["auc_losses_vs_full"]) for row in payload["cv"]["variants"]])
    print("holdout", payload["holdout"])
    print("probe", payload["learned"]["probe"])


if __name__ == "__main__":
    main()
