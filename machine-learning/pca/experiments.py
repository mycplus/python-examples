"""UL06 measurements: digits covariance eigen-decomposition against SVD and PCA."""

from __future__ import annotations

import json
from pathlib import Path

import pca

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    data = pca.digits_analysis()
    payload = {"settings": {"dataset": "sklearn digits", "scaling": "raw pixel values 0 to 16", "svd_solver": "full", "covariance_divisor": "n"}, "digits": data}
    (RESULTS / "pca.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("rows, features", data["n"], data["p"], "total variance", data["total_variance"], "mean variance", data["mean_variance"])
    print("max eigenvalue diff", data["max_eigenvalue_diff"], "min leading alignment", data["min_alignment_first_ten"])
    print("max EVR diff covariance vs sklearn", data["max_evr_diff_cov_vs_sklearn"], "max reconstruction diff", data["max_reconstruction_diff_cov_vs_pca"])
    print("k for thresholds", data["k_for_threshold"])
    for row in data["k_stats"]:
        print("k", row["k"], "EVR", row["evr"], "MSE", row["mse"], "MSE from EVR", row["mse_from_evr"])
    print("first eight EVR", [row["evr"] for row in data["eigenimages"]])
    print("wrote pca.json")


if __name__ == "__main__":
    main()
