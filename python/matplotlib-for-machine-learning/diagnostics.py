"""Five diagnostic plots for one classifier and one regressor.

Each figure answers a question that a single score cannot: how the model
improves with data, where its residuals go, which classes it confuses, how it
ranks, and whether its probabilities mean anything. Every figure is saved as
SVG for the article and PNG for inspection, and the numbers printed here are
the numbers the article quotes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import style

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0


def save(figure: plt.Figure, name: str) -> None:
    style.FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(style.FIGURES / f"{name}.svg", format="svg", metadata={"Date": None})
    figure.savefig(style.FIGURES / f"{name}.png", dpi=100)
    plt.close(figure)


def classifier_split():
    bunch = load_breast_cancer()
    features = bunch.data
    target = bunch.target
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.25, random_state=SEED, stratify=target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(train_x, train_y)
    return bunch, model, train_x, test_x, train_y, test_y


def learning_curve_figure(features, target):
    sizes, train_scores, validation_scores = learning_curve(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        features,
        target,
        train_sizes=np.linspace(0.1, 1.0, 6),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring="accuracy",
        random_state=SEED,
    )
    train_mean = train_scores.mean(axis=1)
    train_sd = train_scores.std(axis=1, ddof=1)
    validation_mean = validation_scores.mean(axis=1)
    validation_sd = validation_scores.std(axis=1, ddof=1)

    figure, axes = plt.subplots()
    axes.plot(sizes, train_mean, color=style.BLUE, marker="o", label="training rows")
    axes.fill_between(sizes, train_mean - train_sd, train_mean + train_sd, color=style.BLUE, alpha=0.15)
    axes.plot(sizes, validation_mean, color=style.GREEN, marker="o", label="validation rows")
    axes.fill_between(
        sizes, validation_mean - validation_sd, validation_mean + validation_sd,
        color=style.GREEN, alpha=0.15,
    )
    axes.set_xlabel("training rows used")
    axes.set_ylabel("accuracy")
    axes.set_ylim(0.85, 1.005)
    axes.grid(axis="y")
    axes.legend(loc="lower right")
    axes.set_title("Validation accuracy rises and the gap narrows")
    save(figure, "learning-curve")
    return sizes, train_mean, validation_mean


def residual_figure():
    bunch = load_diabetes()
    train_x, test_x, train_y, test_y = train_test_split(
        bunch.data, bunch.target, test_size=0.25, random_state=SEED
    )
    model = LinearRegression().fit(train_x, train_y)
    predicted = model.predict(test_x)
    residuals = test_y - predicted

    figure, axes = plt.subplots()
    axes.scatter(predicted, residuals, s=22, color=style.BLUE, alpha=0.75, edgecolors="none")
    axes.axhline(0.0, color=style.RED, linewidth=1.0, linestyle="--")
    axes.set_xlabel("predicted progression")
    axes.set_ylabel("residual (actual minus predicted)")
    axes.grid(axis="y")
    axes.set_title("Residuals should look like noise, not a shape")
    save(figure, "residuals")
    return residuals


def confusion_figure(model, test_x, test_y, bunch):
    matrix = confusion_matrix(test_y, model.predict(test_x))
    figure, axes = plt.subplots()
    axes.imshow(matrix, cmap="Blues")
    axes.set_xticks([0, 1], bunch.target_names)
    axes.set_yticks([0, 1], bunch.target_names)
    axes.set_xlabel("predicted")
    axes.set_ylabel("actual")
    for row in range(2):
        for column in range(2):
            value = int(matrix[row, column])
            axes.text(
                column, row, str(value), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else style.INK,
                fontsize=12,
            )
    axes.set_title("The counts a single accuracy score hides")
    save(figure, "confusion-matrix")
    return matrix


def roc_pr_figure(model, test_x, test_y):
    probabilities = model.predict_proba(test_x)[:, 1]
    false_positive, true_positive, _ = roc_curve(test_y, probabilities)
    precision, recall, _ = precision_recall_curve(test_y, probabilities)
    roc_area = auc(false_positive, true_positive)
    average_precision = average_precision_score(test_y, probabilities)

    figure, (left, right) = plt.subplots(1, 2)
    left.plot(false_positive, true_positive, color=style.BLUE, linewidth=2, label=f"AUC {roc_area:.4f}")
    left.plot([0, 1], [0, 1], color=style.GREY, linestyle="--", linewidth=1)
    left.set_xlabel("false positive rate")
    left.set_ylabel("true positive rate")
    left.set_title("ROC curve")
    left.legend(loc="lower right")

    right.plot(recall, precision, color=style.GREEN, linewidth=2, label=f"AP {average_precision:.4f}")
    right.set_xlabel("recall")
    right.set_ylabel("precision")
    right.set_title("Precision and recall")
    right.legend(loc="lower left")

    figure.tight_layout()
    save(figure, "roc-and-precision-recall")
    return roc_area, average_precision


def calibration_figure(model, test_x, test_y):
    probabilities = model.predict_proba(test_x)[:, 1]
    fraction_positive, mean_predicted = calibration_curve(
        test_y, probabilities, n_bins=8, strategy="quantile"
    )
    brier = brier_score_loss(test_y, probabilities)

    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1], color=style.GREY, linestyle="--", linewidth=1, label="perfect")
    axes.plot(mean_predicted, fraction_positive, color=style.AMBER, marker="o", label="model")
    axes.set_xlabel("predicted probability")
    axes.set_ylabel("observed share positive")
    axes.set_ylim(0.0, 1.05)
    axes.set_xlim(0.0, 1.05)
    axes.grid(axis="y")
    axes.legend(loc="upper left")
    axes.set_title(f"Calibration, Brier {brier:.4f}")
    save(figure, "calibration")
    return mean_predicted, fraction_positive, brier


def main() -> None:
    style.apply()
    RESULTS.mkdir(parents=True, exist_ok=True)

    bunch, model, train_x, test_x, _train_y, test_y = classifier_split()
    probabilities = model.predict_proba(test_x)[:, 1]

    print(f"data              breast cancer, {len(train_x)} training and {len(test_x)} test rows")
    print("model             StandardScaler and logistic regression")
    print(f"accuracy          {accuracy_score(test_y, model.predict(test_x)):.4f}")
    print(f"brier score       {brier_score_loss(test_y, probabilities):.4f}")

    sizes, train_mean, validation_mean = learning_curve_figure(bunch.data, bunch.target)
    print()
    print("learning curve    training rows, training accuracy, validation accuracy")
    for size, train_value, validation_value in zip(sizes, train_mean, validation_mean):
        print(f"                  {int(size):>4}   {train_value:.4f}   {validation_value:.4f}")
    print(f"gap at full size  {(train_mean[-1] - validation_mean[-1]) * 100:.2f} accuracy points")

    matrix = confusion_figure(model, test_x, test_y, bunch)
    print()
    print(f"confusion matrix  {matrix.tolist()}")
    false_negative = int(matrix[1, 0])
    false_positive = int(matrix[0, 1])
    print(f"errors            {false_positive} false positives, {false_negative} false negatives")

    roc_area, average_precision = roc_pr_figure(model, test_x, test_y)
    print()
    print(f"roc auc           {roc_area:.4f}")
    print(f"average precision {average_precision:.4f}")

    mean_predicted, fraction_positive, brier = calibration_figure(model, test_x, test_y)
    print()
    print("calibration       predicted, observed")
    for predicted, observed in zip(mean_predicted, fraction_positive):
        print(f"                  {predicted:.4f}   {observed:.4f}")

    residuals = residual_figure()
    print()
    print(f"residuals         mean {residuals.mean():+.3f}, "
          f"median absolute {np.median(np.abs(residuals)):.3f}, "
          f"max absolute {np.abs(residuals).max():.3f}")

    payload = {
        "accuracy": float(accuracy_score(test_y, model.predict(test_x))),
        "brier": float(brier),
        "roc_auc": float(roc_area),
        "average_precision": float(average_precision),
        "confusion_matrix": matrix.tolist(),
        "learning_curve": {
            "sizes": [int(size) for size in sizes],
            "train": [float(value) for value in train_mean],
            "validation": [float(value) for value in validation_mean],
        },
        "calibration": {
            "predicted": [float(value) for value in mean_predicted],
            "observed": [float(value) for value in fraction_positive],
        },
        "residuals": {
            "mean": float(residuals.mean()),
            "median_absolute": float(np.median(np.abs(residuals))),
            "max_absolute": float(np.abs(residuals).max()),
        },
    }
    (RESULTS / "diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print()
    print("wrote diagnostics.json and five figures")


if __name__ == "__main__":
    main()
