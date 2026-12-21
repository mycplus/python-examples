"""Datasets and models for the F06 metric-choice experiments."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_diabetes, make_classification
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split

CLASSIFICATION_SEED = 42
CLASSIFICATION_ROWS = 4000
FINANCE_FN_COST = 10.0
FINANCE_FP_COST = 1.0


def classification_data():
    x, y = make_classification(
        n_samples=CLASSIFICATION_ROWS,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        weights=[0.95, 0.05],
        class_sep=1.0,
        random_state=CLASSIFICATION_SEED,
    )
    return train_test_split(x, y, test_size=0.30, random_state=0, stratify=y)


def classifier_models():
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "prevalence": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }


def regression_outlier_data():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 600)
    y = 3 * x + rng.normal(0, 1.5, 600)
    outliers = rng.choice(600, size=30, replace=False)
    y[outliers] += rng.normal(25, 8, 30)
    return train_test_split(x.reshape(-1, 1), y, test_size=0.30, random_state=0)


def outlier_models():
    return {
        "mean": DummyRegressor(strategy="mean"),
        "OLS": LinearRegression(),
        "Huber": HuberRegressor(max_iter=1000),
        "forest": RandomForestRegressor(n_estimators=200, random_state=0),
    }


def diabetes_data():
    data = load_diabetes()
    return train_test_split(data.data, data.target, test_size=0.30, random_state=0)


def diabetes_models():
    return {
        "mean": DummyRegressor(strategy="mean"),
        "OLS": LinearRegression(),
        "Huber": HuberRegressor(max_iter=1000),
        "forest": RandomForestRegressor(n_estimators=100, random_state=0),
        "boosting": GradientBoostingRegressor(n_estimators=100, random_state=0),
    }
