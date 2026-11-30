"""Load and clean the messy CSV, and provide the two encodings for comparison."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

DATA = Path(__file__).resolve().parent / "data" / "clinical_sites.csv"
NUMERIC = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean concave points",
]
TEST_SIZE = 0.25


def read_raw(path: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["?"])


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["site"] = out["site"].str.strip().str.lower().astype("category")
    for column in NUMERIC:
        out[column] = pd.to_numeric(out[column], errors="raise")
    out["target"] = out["target"].astype(int)
    out = out.drop_duplicates().reset_index(drop=True)
    return out


def split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        frame, test_size=TEST_SIZE, random_state=seed, stratify=frame["target"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def correct_pipeline(features: list[str]) -> Pipeline:
    numeric = [column for column in features if column in NUMERIC]
    steps: list[tuple[str, object]] = []
    if numeric:
        numeric_pipe = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        steps.append(("numeric", numeric_pipe, numeric))
    if "site" in features:
        steps.append(("site", TargetEncoder(cv=KFold(n_splits=5, shuffle=True, random_state=0)), ["site"]))
    return Pipeline(
        [
            ("prepare", ColumnTransformer(steps, remainder="drop")),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def leaky_site_encoding(frame: pd.DataFrame) -> pd.DataFrame:
    """Target encoding computed before the split: the mistake being measured."""
    means = frame.groupby("site", observed=True)["target"].mean()
    out = frame.copy()
    out["site_mean"] = out["site"].map(means).astype(float)
    return out


def leaky_pipeline() -> Pipeline:
    """The same numeric preparation and model as the correct pipeline, with the
    site replaced by the leaked ``site_mean`` column, so only the leak differs."""
    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    return Pipeline(
        [
            (
                "prepare",
                ColumnTransformer(
                    [("numeric", numeric_pipe, NUMERIC), ("site", "passthrough", ["site_mean"])],
                    remainder="drop",
                ),
            ),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
