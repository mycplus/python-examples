"""F07 repeated measurements: feature scale over every row, and which solver survives a nearly duplicate column.

1. Cosine similarity for all 569 rows, raw and standardised: does the nearest neighbour share the label?
2. A noisy copy of one feature, 20 noise draws per level. Each fit is compared with the exact least-squares answer,
   computed in rational arithmetic from the same floating-point inputs.
3. 500 bootstrap resamples: how much do the coefficients and the predictions move, with and without ridge?
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

import linalg_lab

RESULTS = Path(__file__).resolve().parent / "results"
NOISES = (1e-2, 1e-4, 1e-6, 1e-8)
DRAWS = 20
RESAMPLES = 500


def neighbour_study() -> dict:
    x, y, x_standard = linalg_lab.cancer_data()
    names = {"raw": x, "standardised": x_standard}
    out, top = {}, {}
    for name, matrix in names.items():
        unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        cosine = unit @ unit.T
        pairs = cosine[np.triu_indices(len(x), 1)]
        np.fill_diagonal(cosine, -np.inf)
        order = np.argsort(-cosine, axis=1, kind="stable")[:, :10]
        top[name] = order
        out[name] = {
            "mean_pair_cosine": round(float(pairs.mean()), 4),
            "min_pair_cosine": round(float(pairs.min()), 4),
            "nearest_same_label": round(float(np.mean(y[order[:, 0]] == y)), 4),
            "nearest_same_label_count": int(np.sum(y[order[:, 0]] == y)),
        }
    share = (x**2).sum(axis=0) / (x**2).sum()
    largest = np.argsort(-share)[:2]
    out["mean_top10_overlap"] = round(float(np.mean([len(set(a) & set(b)) for a, b in zip(top["raw"], top["standardised"])])), 2)
    out["majority_rate"] = round(float(max(y.mean(), 1 - y.mean())), 4)
    out["squared_length_share_of_two_features"] = {"features": [int(i) for i in largest], "share": round(float(share[largest].sum()), 4)}
    centred = x - x.mean(axis=0)
    columns = centred / np.linalg.norm(centred, axis=0)
    out["centred_cosine_minus_correlation"] = float(np.max(np.abs(columns.T @ columns - np.corrcoef(x, rowvar=False))))
    return out


def exact_least_squares(design: np.ndarray, y: np.ndarray) -> list[Fraction]:
    """Solve the normal equations in rational arithmetic, so no digit is lost."""
    columns = [[Fraction(float(v)) for v in column] for column in design.T]
    target = [Fraction(float(v)) for v in y]
    size = len(columns)
    system = [[sum(a * b for a, b in zip(columns[i], columns[j])) for j in range(size)]
              + [sum(a * b for a, b in zip(columns[i], target))] for i in range(size)]
    for i in range(size):
        pivot = next(r for r in range(i, size) if system[r][i] != 0)
        system[i], system[pivot] = system[pivot], system[i]
        for r in range(i + 1, size):
            factor = system[r][i] / system[i][i]
            system[r] = [a - factor * b for a, b in zip(system[r], system[i])]
    solution = [Fraction(0)] * size
    for i in reversed(range(size)):
        solution[i] = (system[i][-1] - sum(system[i][j] * solution[j] for j in range(i + 1, size))) / system[i][i]
    return solution


def solver_study() -> dict:
    base, y, _ = linalg_lab.diabetes_standardized()
    out = {}
    for noise in NOISES:
        rows = {"exact": [], "normal": [], "lstsq": []}
        for seed in range(DRAWS):
            design = linalg_lab.with_duplicate(base, noise, seed)
            truth = float(exact_least_squares(design, y)[1])
            rows["exact"].append(truth)
            rows["normal"].append(float(np.linalg.solve(design.T @ design, design.T @ y)[1]))
            rows["lstsq"].append(float(np.linalg.lstsq(design, y, rcond=None)[0][1]))
        truth = np.array(rows["exact"])
        entry = {"condition": float(f"{np.linalg.cond(linalg_lab.with_duplicate(base, noise, 0)):.3g}"),
                 "exact_seed0": float(truth[0]), "median_size": float(np.median(np.abs(truth)))}
        for name in ("normal", "lstsq"):
            values = np.array(rows[name])
            error = np.abs(values - truth) / np.abs(truth)
            entry[name] = {"seed0": float(values[0]), "median_relative_error": float(np.median(error)),
                           "max_relative_error": float(error.max()), "wrong_sign": int(np.sum(np.sign(values) != np.sign(truth)))}
        out[f"{noise:g}"] = entry
    return out


def ridge(design: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    """Ridge by least squares on an extended matrix; the intercept is not penalised."""
    size = design.shape[1]
    extra = np.sqrt(penalty) * np.eye(size)
    extra[0, 0] = 0.0
    return np.linalg.lstsq(np.vstack([design, extra]), np.concatenate([y, np.zeros(size)]), rcond=None)[0]


def bootstrap_study() -> dict:
    base, y, plain = linalg_lab.diabetes_standardized()
    copied = linalg_lab.with_duplicate(base, 0.01, 0)
    fits = {
        "without the copy": (plain, lambda d, t: np.linalg.lstsq(d, t, rcond=None)[0]),
        "with the copy": (copied, lambda d, t: np.linalg.lstsq(d, t, rcond=None)[0]),
        "with the copy, ridge 1": (copied, lambda d, t: ridge(d, t, 1.0)),
    }
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(RESAMPLES)]
    out = {}
    for name, (design, fit) in fits.items():
        weights = np.array([fit(design[rows], y[rows]) for rows in samples])
        full = fit(design, y)
        entry = {
            "coefficient": round(float(full[1]), 2),
            "coefficient_sd": round(float(weights[:, 1].std()), 2),
            "median_prediction_sd": round(float(np.median((weights @ design.T).std(axis=0))), 2),
            "rmse": round(float(np.sqrt(np.mean((y - design @ full) ** 2))), 4),
        }
        if design is copied:
            entry["copy"] = round(float(full[-1]), 2)
            entry["sum"] = round(float(full[1] + full[-1]), 2)
            entry["sum_sd"] = round(float((weights[:, 1] + weights[:, -1]).std()), 2)
        out[name] = entry
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"neighbours": neighbour_study(), "solvers": solver_study(), "bootstrap": bootstrap_study()}
    for section, rows in payload.items():
        for name, row in rows.items():
            print(section, name, row)
    (RESULTS / "solvers.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote solvers.json")


if __name__ == "__main__":
    main()
