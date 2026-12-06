"""Four leakage experiments, each paired with the honest version of the same split."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def target_leak(seed: int) -> dict[str, float]:
    """A field recorded after the outcome, then the same model without it."""
    bunch = load_breast_cancer()
    features = bunch.data[:, [1, 4, 8]]
    labels = bunch.target
    rng = np.random.default_rng(seed)
    flipped = rng.random(len(labels)) < 0.05
    follow_up = np.where(flipped, 1 - labels, labels)

    indices = np.arange(len(labels))
    train_index, test_index = train_test_split(
        indices, test_size=0.25, random_state=seed, stratify=labels
    )
    clean = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    clean.fit(features[train_index], labels[train_index])
    clean_auc = roc_auc_score(
        labels[test_index], clean.predict_proba(features[test_index])[:, 1]
    )

    leaky = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    leaky.fit(
        np.column_stack([features[train_index], follow_up[train_index]]),
        labels[train_index],
    )
    leaky_auc = roc_auc_score(
        labels[test_index],
        leaky.predict_proba(
            np.column_stack([features[test_index], follow_up[test_index]])
        )[:, 1],
    )
    return {"clean": float(clean_auc), "leaky": float(leaky_auc)}


def group_leak(seed: int) -> dict[str, float]:
    """Repeated rows per subject: a row split memorises the subject, a group split cannot."""
    rng = np.random.default_rng(seed)
    subjects, per_subject, feature_count = 120, 8, 20
    effect = rng.normal(0.0, 1.2, subjects)
    subject_label = (rng.random(subjects) < 1 / (1 + np.exp(-1.2 * effect))).astype(int)
    baseline = rng.normal(0.0, 1.0, (subjects, feature_count))
    rows, groups, labels = [], [], []
    for subject in range(subjects):
        signature = baseline[subject] + rng.normal(0.0, 0.01, (per_subject, feature_count))
        rows.append(signature)
        groups.extend([subject] * per_subject)
        labels.extend([subject_label[subject]] * per_subject)
    features = np.vstack(rows)
    groups = np.asarray(groups)
    labels = np.asarray(labels)

    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.25, random_state=seed, stratify=labels
    )
    row_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    row_model.fit(train_x, train_y)
    row_auc = roc_auc_score(test_y, row_model.predict_proba(test_x)[:, 1])

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_index, test_index = next(splitter.split(features, labels, groups))
    group_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    group_model.fit(features[train_index], labels[train_index])
    group_auc = roc_auc_score(
        labels[test_index], group_model.predict_proba(features[test_index])[:, 1]
    )
    return {
        "clean": float(group_auc),
        "leaky": float(row_auc),
        "subject_overlap": len(set(groups[train_index]) & set(groups[test_index])),
    }


def temporal_leak(seed: int) -> dict[str, float]:
    """A random split interpolates a drifting series; a time split extrapolates it."""
    rng = np.random.default_rng(seed)
    length, warmup = 1200, 20
    level = np.cumsum(rng.normal(0.0, 0.3, length))
    values = level + rng.normal(0.0, 0.5, length)
    lags = np.column_stack([values[warmup - lag:length - lag] for lag in range(1, 6)])
    rolling = np.array([values[i - 7:i].mean() for i in range(warmup, length)])
    features = np.column_stack([lags, rolling])
    target = values[warmup:]

    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.25, random_state=seed
    )
    random_model = LinearRegression().fit(train_x, train_y)
    random_r2 = r2_score(test_y, random_model.predict(test_x))
    cut = int(len(features) * 0.75)
    time_model = LinearRegression().fit(features[:cut], target[:cut])
    time_r2 = r2_score(target[cut:], time_model.predict(features[cut:]))
    return {"clean": float(time_r2), "leaky": float(random_r2)}


def selection_leak(seed: int) -> dict[str, float]:
    """Correlation screening on the full table against screening inside each fold."""
    rng = np.random.default_rng(seed)
    rows, feature_count = 300, 200
    features = rng.normal(0.0, 1.0, (rows, feature_count))
    labels = (rng.random(rows) < 0.5).astype(int)

    correlations = np.array(
        [abs(np.corrcoef(features[:, column], labels)[0, 1]) for column in range(feature_count)]
    )
    chosen = np.argsort(-correlations)[:10]
    leaky_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    leaky_scores = cross_val_score(leaky_model, features[:, chosen], labels, cv=5, scoring="roc_auc")

    honest_model = make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=10),
        LogisticRegression(max_iter=5000),
    )
    honest_scores = cross_val_score(honest_model, features, labels, cv=5, scoring="roc_auc")
    return {
        "clean": float(honest_scores.mean()),
        "leaky": float(leaky_scores.mean()),
        "honest_sd": float(honest_scores.std(ddof=1)),
        "leaky_sd": float(leaky_scores.std(ddof=1)),
    }
