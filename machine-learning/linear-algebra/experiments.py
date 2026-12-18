"""F07 measurements: cosine similarity, least squares, collinearity and the SVD."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

import linalg_lab

RESULTS = Path(__file__).resolve().parent / "results"


def cosine_between(left, right) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    x, y, x_standard = linalg_lab.cancer_data()
    cos_raw = linalg_lab.cosine_to(x, 0)
    cos_z = linalg_lab.cosine_to(x_standard, 0)
    raw_order = np.argsort(-cos_raw)
    z_order = np.argsort(-cos_z)
    raw_top10 = [int(index) for index in raw_order[1:11]]
    z_top10 = [int(index) for index in z_order[1:11]]
    cosine = {
        "sample": 0,
        "label": int(y[0]),
        "raw_neighbour": int(raw_order[1]),
        "raw_neighbour_sim": round(float(cos_raw[raw_order[1]]), 4),
        "z_neighbour": int(z_order[1]),
        "z_neighbour_sim": round(float(cos_z[z_order[1]]), 4),
        "raw_top10": raw_top10,
        "z_top10": z_top10,
        "top10_overlap": len(set(raw_top10) & set(z_top10)),
        "mean_raw": round(float(cos_raw.mean()), 4),
        "mean_z": round(float(cos_z.mean()), 4),
        "pair_368_raw": round(float(cos_raw[368]), 4),
        "pair_368_z": round(float(cos_z[368]), 4),
        "pair_77_raw": round(float(cos_raw[77]), 4),
        "pair_77_z": round(float(cos_z[77]), 4),
        "class_mean_raw": round(cosine_between(x[y == 0].mean(axis=0), x[y == 1].mean(axis=0)), 4),
        "class_mean_z": round(
            cosine_between(x_standard[y == 0].mean(axis=0), x_standard[y == 1].mean(axis=0)), 4
        ),
    }
    print("cosine", cosine)

    base, yd, design = linalg_lab.diabetes_standardized()
    weights = linalg_lab.normal_equation(design, yd)
    least_squares = LinearRegression().fit(base, yd)
    sklearn_weights = np.r_[least_squares.intercept_, least_squares.coef_]
    residuals = yd - design @ weights
    least_squares_report = {
        "n": int(design.shape[0]),
        "p": int(base.shape[1]),
        "cond": round(float(np.linalg.cond(design)), 2),
        "cond_ata": round(float(np.linalg.cond(design.T @ design)), 1),
        "coef_diff": float(np.max(np.abs(weights - sklearn_weights))),
        "orthogonality": float(np.max(np.abs(design.T @ residuals))),
        "sse": round(float(residuals @ residuals), 2),
        "rmse": round(float(np.sqrt(np.mean(residuals**2))), 4),
        "weights": [round(float(value), 6) for value in weights],
    }
    print("least_squares", least_squares_report)
    print("least squares fmt", f"coef_diff {least_squares_report['coef_diff']:.3e}", f"orthogonality {least_squares_report['orthogonality']:.3e}")

    def row(label: str, design_matrix: np.ndarray, coefficients: np.ndarray, coef_copy: float | None):
        matrix = design_matrix.T @ design_matrix
        prediction = design_matrix @ coefficients
        return {
            "label": label,
            "cond": round(float(np.linalg.cond(design_matrix)), 2),
            "cond_ata": float(np.linalg.cond(matrix)),
            "coef0": round(float(coefficients[1]), 4),
            "coef_copy": None if coef_copy is None else round(coef_copy, 4),
            "max_change": float(np.max(np.abs(prediction - design @ weights))),
            "rmse": round(float(np.sqrt(np.mean((yd - prediction) ** 2))), 4),
        }

    baseline = row("baseline", design, weights, None)
    exact_design = linalg_lab.with_duplicate(base, 0.0)
    exact_coef, *_ = np.linalg.lstsq(exact_design, yd, rcond=None)
    exact = row("exact duplicate", exact_design, exact_coef, float(exact_coef[-1]))
    duplicates = [baseline, exact]
    for noise in (1e-2, 1e-4, 1e-6, 1e-8):
        noisy_design = linalg_lab.with_duplicate(base, noise)
        coef = np.linalg.solve(noisy_design.T @ noisy_design, noisy_design.T @ yd)
        duplicates.append(row(f"copy plus noise {noise:g}", noisy_design, coef, float(coef[-1])))
    duplicate_report = {
        "rank": int(np.linalg.matrix_rank(exact_design)),
        "columns": int(exact_design.shape[1]),
        "rows": duplicates,
    }
    print("duplicate", json.dumps(duplicate_report))
    for item in duplicates:
        print(
            "duplicate fmt", item["label"],
            f"cond {item['cond']:.2f}", f"cond_ata {item['cond_ata']:.3e}",
            f"coef {item['coef0']:.4f}",
            f"copy {item['coef_copy']:.4f}" if item["coef_copy"] is not None else "copy none",
            f"change {item['max_change']:.3f}", f"rmse {item['rmse']:.4f}",
        )

    u, s, vt = np.linalg.svd(x_standard, full_matrices=False)
    ratios = s**2 / np.sum(s**2)
    cumulative = np.cumsum(ratios)
    reconstruction = {}
    for k in (1, 2, 3, 5, 10, 15, 20):
        reconstructed = (u[:, :k] * s[:k]) @ vt[:k]
        reconstruction[str(k)] = round(float(np.linalg.norm(x_standard - reconstructed) / np.linalg.norm(x_standard)), 4)
    pca5 = PCA(n_components=5).fit(x_standard)
    eigenvalues = np.linalg.eigvalsh(np.cov(x_standard, rowvar=False))[::-1]
    svd_report = {
        "singular_values": [round(float(value), 2) for value in s[:8]],
        "ratios": [round(float(value), 4) for value in ratios[:10]],
        "cumulative": [round(float(value), 4) for value in cumulative],
        "reconstruction": reconstruction,
        "pca5_explained": round(float(pca5.explained_variance_ratio_.sum()), 4),
        "eigenvalues": [round(float(value), 4) for value in eigenvalues[:5]],
        "svd_variance": [round(float(value), 4) for value in s[:5] ** 2 / (len(x_standard) - 1)],
        "matrix_bytes": int(x_standard.nbytes),
        "rank5_bytes": int(5 * (x_standard.shape[0] + x_standard.shape[1]) * 8),
    }
    print("svd", svd_report)

    payload = {
        "cosine": cosine,
        "least_squares": least_squares_report,
        "duplicate": duplicate_report,
        "svd": svd_report,
    }
    (RESULTS / "linear_algebra.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote linear_algebra.json")


if __name__ == "__main__":
    main()
