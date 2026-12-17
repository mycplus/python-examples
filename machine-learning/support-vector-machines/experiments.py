"""Models, scaling, C and gamma sweeps and the 2D margin model."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

import svm

RESULTS = Path(__file__).resolve().parent / "results"


def score(model, x_test, y_test) -> dict:
    predicted = model.predict(x_test)
    row = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "f1": float(f1_score(y_test, predicted, average="macro")),
    }
    if isinstance(model, SVC):
        row["support_vectors"] = len(model.support_vectors_)
    return row


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    x_train, x_test, raw_train, raw_test, y_train, y_test, _names = svm.load_split()
    print("split", x_train.shape, x_test.shape)

    pegasos = []
    for lam in (1e-4, 1e-3, 1e-2):
        weights, bias = svm.train_pegasos(x_train, y_train, epochs=30, lam=lam)
        predicted = (x_test @ weights + bias > 0).astype(int)
        pegasos.append(
            {
                "lam": lam,
                "accuracy": float(accuracy_score(y_test, predicted)),
                "hinge": svm.hinge_loss(x_train, y_train, weights, bias),
            }
        )
        print("pegasos", pegasos[-1])

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000),
        "LinearSVC": SVC(kernel="linear", C=1.0),
        "RBF SVC": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }
    rows = []
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        seconds = time.perf_counter() - started
        row = {"name": name, **score(model, x_test, y_test), "seconds": seconds}
        rows.append(row)
        print(name, row)

    scaling = []
    for label, features_train, features_test in (
        ("scaled", x_train, x_test),
        ("raw", raw_train, raw_test),
    ):
        model = SVC(kernel="rbf", C=1.0, gamma="scale").fit(features_train, y_train)
        row = {"features": label, **score(model, features_test, y_test)}
        scaling.append(row)
        print("scaling", row)

    c_sweep = []
    for c in (0.01, 0.1, 1.0, 10.0, 100.0):
        model = SVC(kernel="rbf", C=c, gamma="scale").fit(x_train, y_train)
        c_sweep.append({"c": c, **score(model, x_test, y_test)})
        print("C", c_sweep[-1])

    gamma_sweep = []
    for gamma in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0):
        model = SVC(kernel="rbf", C=1.0, gamma=gamma).fit(x_train, y_train)
        gamma_sweep.append({"gamma": gamma, **score(model, x_test, y_test)})
        print("gamma", gamma_sweep[-1])

    margin_model = SVC(kernel="linear", C=1.0).fit(x_train[:, :2], y_train)
    weights = margin_model.coef_.ravel()
    margin = {
        "weights": weights.tolist(),
        "bias": float(margin_model.intercept_[0]),
        "margin_width": 2.0 / float(np.linalg.norm(weights)),
        "accuracy": float(accuracy_score(y_test, margin_model.predict(x_test[:, :2]))),
        "support_vectors": len(margin_model.support_vectors_),
        "support_points": margin_model.support_vectors_.tolist(),
        "points": x_train[:, :2].tolist(),
        "labels": y_train.tolist(),
        "test_points": x_test[:, :2].tolist(),
        "test_labels": y_test.tolist(),
    }
    print("margin model", margin["weights"], margin["bias"], margin["accuracy"], margin["support_vectors"])

    print("gamma rounded", [(row["gamma"], f"{row['accuracy']:.4f}") for row in gamma_sweep])
    print("c rounded", [(row["c"], f"{row['accuracy']:.4f}") for row in c_sweep])
    print("pegasos rounded", [(row["lam"], f"{row['accuracy']:.4f}", f"{row['hinge']:.4f}") for row in pegasos])
    print("models rounded", [(row["name"], f"{row['accuracy']:.4f}", f"{row['f1']:.4f}") for row in rows])

    payload = {
        "train_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "features": x_train.shape[1],
        "pegasos": pegasos,
        "models": rows,
        "scaling": scaling,
        "c_sweep": c_sweep,
        "gamma_sweep": gamma_sweep,
        "margin": margin,
    }
    (RESULTS / "svm.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote svm.json")


if __name__ == "__main__":
    main()
