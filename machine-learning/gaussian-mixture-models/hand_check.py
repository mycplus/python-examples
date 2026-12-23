"""Hand check: one EM step for two one-dimensional Gaussians on four points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
POINTS = np.array([0.0, 1.0, 2.0, 5.0])
INITIAL = {"weights": [0.6, 0.4], "means": [0.5, 4.5], "variances": [1.0, 1.0]}


def normal_pdf(x, mean, variance):
    return np.exp(-((x - mean) ** 2) / (2 * variance)) / np.sqrt(2 * np.pi * variance)


def loglik(points, weights, means, variances):
    dens = np.column_stack([weights[k] * normal_pdf(points, means[k], variances[k]) for k in range(len(weights))])
    return float(np.log(dens.sum(axis=1)).sum())


def main() -> None:
    w = np.array(INITIAL["weights"])
    mu = np.array(INITIAL["means"])
    var = np.array(INITIAL["variances"])

    densities = np.column_stack([w[k] * normal_pdf(POINTS, mu[k], var[k]) for k in range(2)])
    responsibilities = densities / densities.sum(axis=1, keepdims=True)
    nk = responsibilities.sum(axis=0)
    new_w = nk / len(POINTS)
    new_mu = (responsibilities * POINTS[:, None]).sum(axis=0) / nk
    new_var = (responsibilities * (POINTS[:, None] - new_mu) ** 2).sum(axis=0) / nk
    ll_before = loglik(POINTS, w, mu, var)
    ll_after = loglik(POINTS, new_w, new_mu, new_var)

    payload = {
        "points": POINTS.tolist(),
        "initial": INITIAL,
        "weighted_densities": [[round(float(v), 6) for v in row] for row in densities],
        "responsibilities": [[round(float(v), 4) for v in row] for row in responsibilities],
        "nk": [round(float(v), 4) for v in nk],
        "updated": {"weights": [round(float(v), 4) for v in new_w], "means": [round(float(v), 4) for v in new_mu], "variances": [round(float(v), 4) for v in new_var]},
        "loglik_before": round(ll_before, 4),
        "loglik_after": round(ll_after, 4),
        "loglik_gain": round(ll_after - ll_before, 4),
        "formulas": {"E": "r_ik = pi_k N(x_i | mu_k, var_k) / sum_l pi_l N(x_i | mu_l, var_l)", "M": "pi_k = sum_i r_ik / n; mu_k = sum_i r_ik x_i / sum_i r_ik; var_k = sum_i r_ik (x_i - mu_k)^2 / sum_i r_ik"},
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
