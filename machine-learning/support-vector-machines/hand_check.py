"""The tiny linear SVM and the RBF kernel, worked by hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

import svm

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    model = SVC(kernel="linear", C=1.0).fit(svm.TINY_X, svm.TINY_Y)
    weights = model.coef_.ravel()
    bias = float(model.intercept_[0])
    manual = svm.TINY_X @ weights + bias
    print("weights", weights, "bias", bias)
    print("support vectors", model.support_vectors_)
    print("margin", 2.0 / float(np.linalg.norm(weights)))
    print("decision function", model.decision_function(svm.TINY_X))
    print("manual dot product", manual)
    print("decision difference", float(np.max(np.abs(model.decision_function(svm.TINY_X) - manual))))

    first = np.array([[1.0, 2.0], [0.0, 0.0]])
    second = np.array([[3.0, 0.0]])
    manual_kernel = svm.rbf_kernel_manual(first, second, 0.5).ravel()
    library_kernel = rbf_kernel(first, second, gamma=0.5).ravel()
    print("rbf manual", manual_kernel)
    print("rbf library", library_kernel)
    print("kernel difference", float(np.max(np.abs(manual_kernel - library_kernel))))

    payload = {
        "weights": weights.tolist(),
        "bias": bias,
        "support_vectors": model.support_vectors_.tolist(),
        "margin": 2.0 / float(np.linalg.norm(weights)),
        "decision": model.decision_function(svm.TINY_X).tolist(),
        "manual": manual.tolist(),
        "decision_difference": float(np.max(np.abs(model.decision_function(svm.TINY_X) - manual))),
        "rbf_manual": manual_kernel.tolist(),
        "rbf_library": library_kernel.tolist(),
        "kernel_difference": float(np.max(np.abs(manual_kernel - library_kernel))),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
