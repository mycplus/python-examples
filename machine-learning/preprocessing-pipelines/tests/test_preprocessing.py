"""Tests for the preprocessing lab: shapes, splits, variants, imputation and the unseen category."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import preprocess_lab as lab


def test_table_has_32_columns_and_deterministic_missingness() -> None:
    features, target, numeric = lab.load_table()
    assert features.shape == (569, 32)
    assert len(numeric) == 30
    assert list(features.columns[-2:]) == ["radius_band", "texture_band"]
    assert int(target.sum()) == 357
    assert int(features.isna().sum().sum()) == 456
    assert sorted(features.columns[features.isna().any()].tolist()) == sorted(lab.MISSING_NUMERIC + lab.CATEGORICAL)


def test_split_matches_f05_and_is_disjoint() -> None:
    features, target, _ = lab.load_table()
    x_train, x_val, x_test, y_train, y_val, y_test = lab.split_data(features, target)
    assert (len(x_train), len(x_val), len(x_test)) == (341, 114, 114)
    assert (int(y_train.sum()), int(y_val.sum()), int(y_test.sum())) == (214, 72, 71)
    indices = [set(part.index) for part in (x_train, x_val, x_test)]
    assert len(indices[0] | indices[1] | indices[2]) == 569
    assert not (indices[0] & indices[1]) and not (indices[0] & indices[2]) and not (indices[1] & indices[2])
    assert round(float((y_train == 1).mean()), 4) == 0.6276
    assert round(float((y_val == 1).mean()), 4) == 0.6316
    assert round(float((y_test == 1).mean()), 4) == 0.6228


def test_full_pipeline_learns_42_features() -> None:
    features, target, _ = lab.load_table()
    x_train, x_val, _, y_train, _, _ = lab.split_data(features, target)
    pipe = lab.build_pipeline("full").fit(x_train, y_train)
    prep = pipe.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    assert len(names) == 42
    transformed = prep.transform(x_val)
    assert transformed.shape == (114, 42)
    assert not np.isnan(transformed).any()
    assert sum("missingindicator" in name for name in names) == 6
    assert sum(name.startswith("cat__") for name in names) == 6
    assert sum(name.startswith("num__") and "missingindicator" not in name for name in names) == 30


def test_variant_feature_counts() -> None:
    features, target, _ = lab.load_table()
    x_train, _, _, y_train, _, _ = lab.split_data(features, target)
    expected = {"full": 42, "no_scale": 42, "mean": 42, "no_indicators": 36, "ordinal": 38, "no_cat": 36}
    for variant, count in expected.items():
        pipe = lab.build_pipeline(variant).fit(x_train, y_train)
        assert len(pipe.named_steps["prep"].get_feature_names_out()) == count


def test_unseen_category_error_or_ignore() -> None:
    features, target, _ = lab.load_table()
    x_train, x_val, _, y_train, _, _ = lab.split_data(features, target)
    probe = x_val.iloc[[0]].copy()
    probe["texture_band"] = "unseen"
    ignore_pipe = lab.build_pipeline("full", unknown="ignore").fit(x_train, y_train)
    matrix = ignore_pipe.named_steps["prep"].transform(probe)
    assert matrix.shape == (1, 42)
    assert matrix[0, -3:].tolist() == [0.0, 0.0, 0.0]
    assert ignore_pipe.predict(probe).tolist() == [1]
    error_pipe = lab.build_pipeline("full", unknown="error").fit(x_train, y_train)
    with pytest.raises(ValueError, match="Found unknown categories"):
        error_pipe.predict(probe)


def test_tiny_imputation_hand_values() -> None:
    train = np.array([[1.0], [np.nan], [3.0], [100.0]])
    median = SimpleImputer(strategy="median", add_indicator=True).fit(train)
    assert float(median.statistics_[0]) == 3.0
    assert median.transform(train).tolist() == [[1.0, 0.0], [3.0, 1.0], [3.0, 0.0], [100.0, 0.0]]
    mean = SimpleImputer(strategy="mean").fit(train)
    assert round(float(mean.statistics_[0]), 4) == 34.6667


def test_scaler_hand_values() -> None:
    scaler = StandardScaler().fit(np.array([[1.0], [2.0], [3.0]]))
    assert round(float(scaler.mean_[0]), 4) == 2.0
    assert round(float(scaler.scale_[0]), 4) == 0.8165
    scaled = scaler.transform(np.array([[1.0], [2.0], [4.0]]))[:, 0]
    assert [round(float(v), 4) for v in scaled] == [-1.2247, 0.0, 2.4495]


def test_onehot_hand_values() -> None:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(np.array([["small"], ["medium"], ["large"]]))
    assert [str(v) for v in encoder.categories_[0]] == ["large", "medium", "small"]
    assert encoder.transform(np.array([["large"], ["unseen"]])).astype(int).tolist() == [[1, 0, 0], [0, 0, 0]]


def test_holdout_matches_capture() -> None:
    features, target, _ = lab.load_table()
    x_train, x_val, x_test, y_train, y_val, y_test = lab.split_data(features, target)
    pipe = lab.build_pipeline("full").fit(x_train, y_train)
    for part, y_part, accuracy, auc in ((x_val, y_val, 0.9386, 0.9623), (x_test, y_test, 0.9561, 0.9887)):
        pred = pipe.predict(part)
        assert round(float(accuracy_score(y_part, pred)), 4) == accuracy
        assert round(float(roc_auc_score(y_part, pipe.predict_proba(part)[:, 1])), 4) == auc


def test_cv_has_50_folds_and_rejects_unknown_variant() -> None:
    features, target, _ = lab.load_table()
    x_train, _, _, y_train, _, _ = lab.split_data(features, target)
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=lab.SEED).split(x_train, y_train))
    assert len(folds) == 50
    with pytest.raises(ValueError, match="unknown variant"):
        lab.build_pipeline("drop_rows")
