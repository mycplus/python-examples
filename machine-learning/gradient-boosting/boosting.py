"""Datasets for gradient boosting: diabetes regression and breast-cancer classification."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

SEED = 0
TINY_X = np.arange(1.0, 9.0).reshape(-1, 1)
TINY_Y = np.array([2.0, 3.0, 5.0, 6.0, 7.0, 9.0, 10.0, 12.0])


def load_diabetes_split():
    data = load_diabetes()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.30, random_state=SEED
    )
    return np.asarray(x_train), np.asarray(x_test), np.asarray(y_train), np.asarray(y_test)


def load_breast_split():
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.30, random_state=SEED, stratify=data.target
    )
    return np.asarray(x_train), np.asarray(x_test), np.asarray(y_train), np.asarray(y_test)
