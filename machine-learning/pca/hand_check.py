"""Hand check for UL06: four points, covariance eigen-decomposition and SVD."""

from __future__ import annotations

import json
from pathlib import Path

import pca

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    result = pca.hand_check()
    (RESULTS / "hand.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("covariance", result["covariance"])
    print("eigenvalues", result["eigenvalues"], "EVR", result["explained_variance_ratio"])
    print("singular values", result["singular_values"], "eigenvalues from SVD", result["eigenvalues_from_svd"])
    print("max eigenvalue diff", result["max_eigenvalue_diff"], "min component alignment", result["min_component_alignment"])
    print("MSE one component: PCA", result["mse_one_component"], "eig", result["mse_one_component_eig"], "svd", result["mse_one_component_svd"])
    print("PCA EVR", result["pca_evr"])


if __name__ == "__main__":
    main()
