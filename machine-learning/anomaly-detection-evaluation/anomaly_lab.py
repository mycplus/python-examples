"""Data and metric helpers for the SUP05 anomaly evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM


def make_data(rng: np.random.Generator, n_normal: int, n_anomalies: int = 10):
    """Two normal clusters plus three anomaly types: shifted, gap and cluster."""
    half = n_normal // 2
    normal = np.vstack([
        rng.normal(loc=(-2, 0), scale=0.8, size=(half, 2)),
        rng.normal(loc=(2, 0), scale=0.8, size=(n_normal - half, 2)),
    ])
    shifted = rng.normal(loc=(0, 6), scale=0.7, size=(n_anomalies, 2))
    gap = rng.normal(loc=(0, 0), scale=0.18, size=(n_anomalies, 2))
    cluster = rng.normal(loc=(0, -4), scale=0.2, size=(n_anomalies, 2))
    anomalies = np.vstack([shifted, gap, cluster])
    types = np.array(["normal"] * n_normal + ["shifted"] * n_anomalies + ["gap"] * n_anomalies + ["cluster"] * n_anomalies)
    X = np.vstack([normal, anomalies])
    y = np.array([0] * n_normal + [1] * (3 * n_anomalies))
    return X, y, types


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(y)
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": None if precision is None else round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "accuracy": round(accuracy, 4),
    }


def detector_scores(X_train: np.ndarray, X_test: np.ndarray) -> tuple[dict, dict]:
    """Fit five unsupervised detectors on normal rows; return anomaly-oriented train and test scores."""
    iso = IsolationForest(n_estimators=300, random_state=0).fit(X_train)
    oc = OneClassSVM(nu=0.01, gamma="scale").fit(X_train)
    lof = LocalOutlierFactor(novelty=True, n_neighbors=20).fit(X_train)
    nn = NearestNeighbors(n_neighbors=20).fit(X_train)
    test_dist, _ = nn.kneighbors(X_test)
    train_dist, _ = nn.kneighbors(X_train)
    mu = X_train.mean(axis=0)
    cov = np.cov(X_train, rowvar=False)
    inv = np.linalg.inv(cov)
    test_diff = X_test - mu
    train_diff = X_train - mu
    test_scores = {
        "Isolation forest": -iso.score_samples(X_test),
        "One-class SVM": -oc.decision_function(X_test),
        "LOF": -lof.score_samples(X_test),
        "kNN distance": test_dist.mean(axis=1),
        "Mahalanobis": np.sqrt(np.einsum("ij,jk,ik->i", test_diff, inv, test_diff)),
    }
    train_scores = {
        "Isolation forest": -iso.score_samples(X_train),
        "One-class SVM": -oc.decision_function(X_train),
        "LOF": -lof.score_samples(X_train),
        "kNN distance": train_dist.mean(axis=1),
        "Mahalanobis": np.sqrt(np.einsum("ij,jk,ik->i", train_diff, inv, train_diff)),
    }
    return test_scores, train_scores


def precision_recall_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> tuple[float, float]:
    order = np.argsort(-scores)
    tp = int(np.asarray(y)[order[:k]].sum())
    return tp / k, tp / int(np.sum(y))
