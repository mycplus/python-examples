"""The four-method comparison, alpha sweep and reliability bins."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB

import naive_bayes

RESULTS = Path(__file__).resolve().parent / "results"


def brier(probabilities: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.eye(probabilities.shape[1])[labels]
    return float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))


def reliability(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10):
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == labels).astype(float)
    edges = np.linspace(1.0 / probabilities.shape[1], 1.0, bins + 1)
    out = []
    for low, high in itertools.pairwise(edges):
        mask = (confidence > low) & (confidence <= high)
        if mask.sum() >= 10:
            out.append(
                {
                    "low": float(low),
                    "high": float(high),
                    "count": int(mask.sum()),
                    "confidence": float(confidence[mask].mean()),
                    "accuracy": float(correct[mask].mean()),
                }
            )
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_texts, test_texts, train_y, test_y, names = naive_bayes.load_data()
    counts_train, counts_test, count_vectorizer = naive_bayes.vectorize(train_texts, test_texts)
    tfidf_train, tfidf_test, _ = naive_bayes.vectorize(train_texts, test_texts, tfidf=True)
    dense_train = counts_train.toarray()
    dense_test = counts_test.toarray()
    print("vocabulary", len(count_vectorizer.vocabulary_), "train", len(train_y), "test", len(test_y))

    scratch = naive_bayes.ScratchMultinomialNB(alpha=1.0).fit(dense_train, train_y)
    library = MultinomialNB(alpha=1.0).fit(counts_train, train_y)
    scratch_pred = scratch.predict(dense_test)
    library_pred = library.predict(counts_test)
    check = {
        "agreement": float(np.mean(scratch_pred == library_pred)),
        "scratch_accuracy": float(accuracy_score(test_y, scratch_pred)),
        "library_accuracy": float(accuracy_score(test_y, library_pred)),
        "probability_difference": float(
            np.max(np.abs(scratch.predict_proba(dense_test) - library.predict_proba(counts_test)))
        ),
        "log_probability_difference": float(
            np.max(np.abs(scratch.predict_log_proba(dense_test) - library.predict_log_proba(counts_test)))
        ),
    }
    print("scratch check", check)
    print(f"scratch rounded p {check['probability_difference']:.5e} logp {check['log_probability_difference']:.6e}")

    models = {
        "MultinomialNB": (MultinomialNB(alpha=1.0), counts_train, counts_test),
        "BernoulliNB": (BernoulliNB(alpha=1.0), counts_train, counts_test),
        "ComplementNB": (ComplementNB(alpha=1.0), counts_train, counts_test),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000),
            tfidf_train,
            tfidf_test,
        ),
    }
    rows = []
    probabilities = {}
    for name, (model, features_train, features_test) in models.items():
        model.fit(features_train, train_y)
        predicted = model.predict(features_test)
        proba = model.predict_proba(features_test)
        probabilities[name] = proba
        row = {
            "name": name,
            "accuracy": float(accuracy_score(test_y, predicted)),
            "f1": float(f1_score(test_y, predicted, average="macro")),
            "log_loss": float(log_loss(test_y, proba)),
            "brier": brier(proba, test_y),
        }
        rows.append(row)
        print(name, {key: round(value, 4) if isinstance(value, float) else value for key, value in row.items()})

    sweep = []
    for alpha in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0):
        model = MultinomialNB(alpha=alpha).fit(counts_train, train_y)
        proba = model.predict_proba(counts_test)
        predicted = model.predict(counts_test)
        sweep.append(
            {
                "alpha": alpha,
                "accuracy": float(accuracy_score(test_y, predicted)),
                "f1": float(f1_score(test_y, predicted, average="macro")),
                "log_loss": float(log_loss(test_y, proba)),
            }
        )
        print("alpha", alpha, sweep[-1])

    reliability_curve = {
        "MultinomialNB": reliability(probabilities["MultinomialNB"], test_y),
        "LogisticRegression": reliability(probabilities["LogisticRegression"], test_y),
    }
    for name, bins in reliability_curve.items():
        print("reliability rounded", name, [(round(b["confidence"], 3), round(b["accuracy"], 3), b["count"]) for b in bins])
    print("alpha rounded", [(row["alpha"], f"{row['accuracy']:.4f}", f"{row['f1']:.4f}", f"{row['log_loss']:.4f}") for row in sweep])

    payload = {
        "categories": names,
        "vocabulary": len(count_vectorizer.vocabulary_),
        "train_rows": len(train_y),
        "test_rows": len(test_y),
        "scratch_check": check,
        "models": rows,
        "alpha_sweep": sweep,
        "reliability": reliability_curve,
    }
    (RESULTS / "naive_bayes.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote naive_bayes.json")


if __name__ == "__main__":
    main()
