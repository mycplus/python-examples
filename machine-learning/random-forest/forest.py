"""Digits split, a three-tree forest and a manual out-of-bag score."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SEED = 0


def load_split():
    digits = load_digits()
    features = digits.data.astype(np.float64) / 16.0
    labels = digits.target
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    return x_train, x_test, y_train, y_test, digits.images


def tree_vote(forest: RandomForestClassifier, features: np.ndarray) -> np.ndarray:
    """Majority vote of the individual trees."""
    predictions = np.stack([tree.predict(features) for tree in forest.estimators_], axis=1).astype(int)
    counts = np.zeros((features.shape[0], forest.n_classes_), dtype=int)
    for row in range(features.shape[0]):
        counts[row] = np.bincount(predictions[row], minlength=forest.n_classes_)
    return forest.classes_[counts.argmax(axis=1)].astype(int)


def manual_oob(forest: RandomForestClassifier, features: np.ndarray, labels: np.ndarray) -> float:
    """Out-of-bag accuracy: average the trees that did not see each training sample."""
    n_classes = forest.n_classes_
    totals = np.zeros((features.shape[0], n_classes))
    counts = np.zeros(features.shape[0])
    for tree, sample_indices in zip(forest.estimators_, forest.estimators_samples_):
        mask = np.ones(features.shape[0], dtype=bool)
        mask[sample_indices] = False
        if not mask.any():
            continue
        probabilities = tree.predict_proba(features[mask])
        totals[mask] += probabilities
        counts[mask] += 1
    seen = counts > 0
    predicted = forest.classes_[totals[seen].argmax(axis=1)]
    return float(np.mean(predicted == labels[seen]))
