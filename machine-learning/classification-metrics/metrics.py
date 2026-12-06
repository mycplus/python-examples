"""Classification metrics from scratch, written so every number can be checked by hand."""

from __future__ import annotations

import numpy as np


def _as_arrays(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true)
    score = np.asarray(y_score, dtype=float)
    if truth.ndim != 1 or score.ndim != 1:
        raise ValueError("y_true and y_score must be one-dimensional")
    if truth.shape != score.shape:
        raise ValueError("y_true and y_score must have the same length")
    if not np.all(np.isfinite(score)):
        raise ValueError("y_score contains a non-finite value")
    labels = np.unique(truth)
    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError("y_true must contain only 0 and 1")
    if len(labels) != 2:
        raise ValueError("y_true must contain both classes")
    return truth.astype(int), score


def confusion_counts(y_true, y_score, threshold: float = 0.5) -> dict[str, int]:
    """Counts at one threshold. A score equal to the threshold counts as positive."""
    truth, score = _as_arrays(y_true, y_score)
    predicted = score >= threshold
    positive = truth == 1
    return {
        "tp": int(np.sum(positive & predicted)),
        "fp": int(np.sum(~positive & predicted)),
        "fn": int(np.sum(positive & ~predicted)),
        "tn": int(np.sum(~positive & ~predicted)),
    }


def rates(counts: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": matthews(counts),
    }


def matthews(counts: dict[str, int]) -> float:
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return float((tp * tn - fp * fn) / denominator)


def roc_points(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    """False positive rate, true positive rate at every distinct score, with the corners."""
    truth, score = _as_arrays(y_true, y_score)
    order = np.argsort(-score, kind="mergesort")
    truth = truth[order]
    score = score[order]
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("roc_points needs both classes")
    last_of_group = np.r_[np.where(np.diff(score))[0], len(score) - 1]
    true_positives = np.cumsum(truth)[last_of_group]
    predicted_positives = last_of_group + 1
    false_positives = predicted_positives - true_positives
    tpr = true_positives / positives
    fpr = false_positives / negatives
    return np.r_[0.0, fpr, 1.0], np.r_[0.0, tpr, 1.0]


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Trapezoidal area under a curve through (0, 0) and (1, 1)."""
    return float(np.trapezoid(tpr, fpr))


def pr_points(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall at every distinct score, highest score first."""
    truth, score = _as_arrays(y_true, y_score)
    order = np.argsort(-score, kind="mergesort")
    truth = truth[order]
    score = score[order]
    positives = int(truth.sum())
    last_of_group = np.r_[np.where(np.diff(score))[0], len(score) - 1]
    true_positives = np.cumsum(truth)[last_of_group]
    predicted_positives = last_of_group + 1
    precision = true_positives / predicted_positives
    recall = true_positives / positives
    return precision, recall


def average_precision(y_true, y_score) -> float:
    """Step-interpolated area under the precision-recall curve, as scikit-learn reports it."""
    precision, recall = pr_points(y_true, y_score)
    steps = np.diff(np.r_[0.0, recall])
    return float(np.sum(steps * precision))


def per_class_counts(y_true, y_pred, labels: np.ndarray) -> dict[int, dict[str, int]]:
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    out = {}
    for label in labels:
        tp = int(np.sum((truth == label) & (prediction == label)))
        fp = int(np.sum((truth != label) & (prediction == label)))
        fn = int(np.sum((truth == label) & (prediction != label)))
        support = int(np.sum(truth == label))
        out[int(label)] = {"tp": tp, "fp": fp, "fn": fn, "support": support}
    return out


def macro_scores(y_true, y_pred, labels: np.ndarray) -> dict[str, float]:
    """Unweighted mean of per-class precision, recall and F1."""
    counts = per_class_counts(y_true, y_pred, labels)
    precisions, recalls, f1s = [], [], []
    for stats in counts.values():
        precision = stats["tp"] / (stats["tp"] + stats["fp"]) if stats["tp"] + stats["fp"] else 0.0
        recall = stats["tp"] / stats["support"] if stats["support"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
    }


def micro_scores(y_true, y_pred, labels: np.ndarray) -> dict[str, float]:
    """Pool all one-vs-rest counts, which makes micro F1 equal accuracy for single-label data."""
    counts = per_class_counts(y_true, y_pred, labels)
    tp = sum(stats["tp"] for stats in counts.values())
    fp = sum(stats["fp"] for stats in counts.values())
    fn = sum(stats["fn"] for stats in counts.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def weighted_scores(y_true, y_pred, labels: np.ndarray) -> dict[str, float]:
    """Support-weighted mean of per-class scores."""
    counts = per_class_counts(y_true, y_pred, labels)
    total = sum(stats["support"] for stats in counts.values())
    precision = recall = f1 = 0.0
    for stats in counts.values():
        class_precision = (
            stats["tp"] / (stats["tp"] + stats["fp"]) if stats["tp"] + stats["fp"] else 0.0
        )
        class_recall = stats["tp"] / stats["support"] if stats["support"] else 0.0
        class_f1 = (
            2 * class_precision * class_recall / (class_precision + class_recall)
            if class_precision + class_recall
            else 0.0
        )
        weight = stats["support"] / total
        precision += weight * class_precision
        recall += weight * class_recall
        f1 += weight * class_f1
    return {"precision": precision, "recall": recall, "f1": f1}
