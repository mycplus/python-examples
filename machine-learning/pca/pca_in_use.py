"""PCA in use: scaling, component choice, accuracy, denoising, outliers and what the components mean.

Every score comes from rows that PCA was not fitted on, unless the name says otherwise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"
TILTED = np.array([[5.0, 4.0], [4.0, 5.0], [1.0, 2.0], [2.0, 1.0]])


def tilted_example() -> dict:
    """Four points whose main direction is the diagonal, so PCA has something to rotate."""
    centred = TILTED - TILTED.mean(axis=0)
    covariance = centred.T @ centred / len(TILTED)
    values, vectors = np.linalg.eigh(covariance)
    first = vectors[:, 1] * np.sign(vectors[0, 1])
    scores = centred @ first
    rebuilt = TILTED.mean(axis=0) + np.outer(scores, first)
    return {
        "mean": TILTED.mean(axis=0).tolist(),
        "covariance": covariance.round(4).tolist(),
        "eigenvalues": [round(float(v), 4) for v in values[::-1]],
        "share": [round(float(v / values.sum()), 4) for v in values[::-1]],
        "first_direction": [round(float(v), 4) for v in first],
        "scores": [round(float(v), 4) for v in scores],
        "rebuilt": rebuilt.round(4).tolist(),
        "mse": round(float(np.mean((TILTED - rebuilt) ** 2)), 4),
    }


def accuracies(X, y, make_model, splits) -> np.ndarray:
    return np.array([make_model().fit(X[a], y[a]).score(X[b], y[b]) for a, b in splits.split(X, y)])


def wine_scaling(repeats: int = 200) -> dict:
    wine = load_wine()
    X, y = wine.data, wine.target
    splits = StratifiedShuffleSplit(repeats, test_size=0.3, random_state=0)
    raw, scaled = PCA().fit(X), PCA().fit(StandardScaler().fit_transform(X))
    out = {
        "rows": len(X), "columns": X.shape[1],
        "sd_proline": round(float(X[:, 12].std()), 2), "sd_hue": round(float(X[:, 10].std()), 2),
        "raw_share": [round(float(v), 4) for v in raw.explained_variance_ratio_[:3]],
        "raw_proline_loading": round(float(abs(raw.components_[0, 12])), 4),
        "raw_top_two_share": round(float(raw.explained_variance_ratio_[:2].sum()), 4),
        "scaled_share": [round(float(v), 4) for v in scaled.explained_variance_ratio_[:3]],
        "scaled_top_two_share": round(float(scaled.explained_variance_ratio_[:2].sum()), 4),
        "scaled_loadings": {n: round(float(v), 3) for n, v in zip(wine.feature_names, scaled.components_[0])},
        "accuracy": {},
    }
    for k in (1, 2, 3, 5):
        out["accuracy"][str(k)] = {
            "raw": round(float(accuracies(X, y, lambda k=k: make_pipeline(PCA(k), StandardScaler(), LogisticRegression()), splits).mean()), 4),
            "scaled": round(float(accuracies(X, y, lambda k=k: make_pipeline(StandardScaler(), PCA(k), LogisticRegression()), splits).mean()), 4),
        }
    out["accuracy_all_columns"] = round(float(accuracies(X, y, lambda: make_pipeline(StandardScaler(), LogisticRegression()), splits).mean()), 4)
    return out


def digits_accuracy(repeats: int = 20, ks=(2, 5, 10, 13, 21, 29, 41)) -> dict:
    """Accuracy of two classifiers on k component scores, against the same classifier on all 64 pixels."""
    X, y = load_digits(return_X_y=True)
    splits = StratifiedShuffleSplit(repeats, test_size=0.3, random_state=0)
    models = {"5-nearest neighbours": lambda: KNeighborsClassifier(5), "logistic regression": lambda: LogisticRegression(max_iter=5000)}
    out = {}
    for name, model in models.items():
        base = accuracies(X, y, model, splits)
        rows = {"64 pixels": {"accuracy": round(float(base.mean()), 4)}}
        for k in ks:
            a = accuracies(X, y, lambda k=k, model=model: make_pipeline(PCA(k, svd_solver="full"), model()), splits)
            rows[str(k)] = {"accuracy": round(float(a.mean()), 4), "change": round(float((a - base).mean()), 4),
                            "splits_better": int((a > base).sum()), "splits_worse": int((a < base).sum())}
        out[name] = rows
    return out


def held_out_error(repeats: int = 20, ks=(2, 10, 20, 40)) -> dict:
    """Reconstruction error on the rows PCA was fitted on, on new rows, and on new rows that leaked into the fit."""
    X, _ = load_digits(return_X_y=True)
    out = {}
    for rows in (100, 1257):
        out[str(rows)] = {}
        for k in ks:
            errors = []
            for seed in range(repeats):
                a, b = train_test_split(X, train_size=rows, test_size=540, random_state=seed)
                clean, leaked = PCA(k, svd_solver="full").fit(a), PCA(k, svd_solver="full").fit(np.vstack([a, b]))
                errors.append([np.mean((q - p.inverse_transform(p.transform(q))) ** 2) for p, q in ((clean, a), (clean, b), (leaked, b))])
            same, new, leak = np.mean(errors, axis=0)
            out[str(rows)][str(k)] = {"fitted_rows": round(float(same), 4), "new_rows": round(float(new), 4),
                                      "new_rows_leaked": round(float(leak), 4), "ratio": round(float(new / same), 2)}
    return out


def denoising(repeats: int = 10, noise=(2, 4, 8)) -> dict:
    """Add noise to the pixels, fit PCA on noisy rows, rebuild new noisy rows and compare with the clean images."""
    X, _ = load_digits(return_X_y=True)
    out = {}
    for sd in noise:
        curve, k95 = np.zeros((repeats, 65)), []
        for seed in range(repeats):
            rng = np.random.default_rng(seed)
            a, b = train_test_split(X, test_size=540, random_state=seed)
            noisy_a, noisy_b = a + rng.normal(0, sd, a.shape), b + rng.normal(0, sd, b.shape)
            p = PCA(svd_solver="full").fit(noisy_a)
            scores = p.transform(noisy_b)
            rebuilt = np.tile(p.mean_, (len(b), 1))
            curve[seed, 0] = np.mean((b - rebuilt) ** 2)
            for k in range(1, 65):
                rebuilt = rebuilt + np.outer(scores[:, k - 1], p.components_[k - 1])
                curve[seed, k] = np.mean((b - rebuilt) ** 2)
            k95.append(int(np.argmax(np.cumsum(p.explained_variance_ratio_) >= 0.95) + 1))
        mean = curve.mean(axis=0)
        best, rule = int(mean.argmin()), int(np.median(k95))
        out[str(sd)] = {"curve": [round(float(v), 4) for v in mean], "best_k": best, "best_mse": round(float(mean[best]), 4),
                        "untouched_mse": round(float(mean[64]), 4), "k_for_95_percent": rule, "mse_at_95_percent": round(float(mean[rule]), 4)}
    return out


def noisy_accuracy(sd: float = 8, repeats: int = 20, ks=(5, 10, 15, 20, 30)) -> dict:
    """Does PCA help 5-nearest neighbours once the pixels are noisy?"""
    X, y = load_digits(return_X_y=True)
    noisy = X + np.random.default_rng(0).normal(0, sd, X.shape)
    splits = StratifiedShuffleSplit(repeats, test_size=0.3, random_state=0)
    out = {"64 pixels": round(float(accuracies(noisy, y, lambda: KNeighborsClassifier(5), splits).mean()), 4)}
    for k in ks:
        out[str(k)] = round(float(accuracies(noisy, y, lambda k=k: make_pipeline(PCA(k, svd_solver="full"), KNeighborsClassifier(5)), splits).mean()), 4)
    return out


def component_meaning() -> dict:
    """Is the first digits component 'stroke weight'? Compare its score with the total ink and with the digit."""
    X, y = load_digits(return_X_y=True)
    p = PCA(svd_solver="full").fit(X)
    z = p.transform(X)
    means = np.array([[z[y == d, i].mean() for d in range(10)] for i in range(2)])
    sign = [1.0 if m[4] > 0 else -1.0 for m in means]
    return {
        "correlation_with_ink": [round(abs(float(np.corrcoef(z[:, i], X.sum(axis=1))[0, 1])), 3) for i in range(3)],
        "pc1_mean_by_digit": {str(d): round(float(means[0, d] * sign[0]), 1) for d in range(10)},
        "pc2_mean_by_digit": {str(d): round(float(means[1, d] * sign[1]), 1) for d in range(10)},
        "default_solver": PCA().fit(X)._fit_svd_solver,
    }


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


def one_typing_error() -> dict:
    """Lose the decimal point in one ash value of one wine (2.43 becomes 243) and refit."""
    X = load_wine().data.copy()
    before = PCA().fit(StandardScaler().fit_transform(X))
    raw_before = PCA().fit(X)
    original = float(X[0, 2])
    X[0, 2] = original * 100
    after = PCA().fit(StandardScaler().fit_transform(X))
    raw_after = PCA().fit(X)
    digits = load_digits().data.copy()
    d0 = PCA(svd_solver="full").fit(digits)
    row, col = 0, 20
    pixel = float(digits[row, col])
    digits[row, col] = 1600.0
    d1 = PCA(svd_solver="full").fit(digits)
    return {
        "ash_before": original, "ash_after": round(original * 100, 2),
        "scaled_angle_pc1": round(angle(before.components_[0], after.components_[0]), 1),
        "raw_angle_pc1": round(angle(raw_before.components_[0], raw_after.components_[0]), 1),
        "digits_pixel_before": pixel, "digits_angle_pc1": round(angle(d0.components_[0], d1.components_[0]), 1),
        "digits_share_before": round(float(d0.explained_variance_ratio_[0]), 4), "digits_share_after": round(float(d1.explained_variance_ratio_[0]), 4),
        "digits_pixel_loading_after": round(float(abs(d1.components_[0, col])), 4),
    }


def shuffled_columns(repeats: int = 500) -> dict:
    """Shuffle each wine column on its own, which removes every relationship, and see what PCA still 'finds'."""
    X = StandardScaler().fit_transform(load_wine().data)
    real = PCA().fit(X).explained_variance_ratio_
    rng = np.random.default_rng(0)
    fake = np.array([PCA().fit(rng.permuted(X, axis=0)).explained_variance_ratio_ for _ in range(repeats)])
    limit = np.percentile(fake, 95, axis=0)
    return {"real": [round(float(v), 4) for v in real], "shuffled_mean": [round(float(v), 4) for v in fake.mean(axis=0)],
            "shuffled_95": [round(float(v), 4) for v in limit], "components_above": int(np.argmin(real > limit)),
            "k_for_95_percent": int(np.argmax(np.cumsum(real) >= 0.95) + 1)}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    out = {"tilted": tilted_example(), "wine": wine_scaling(), "digits_accuracy": digits_accuracy(), "held_out": held_out_error(),
           "denoising": denoising(), "noisy_accuracy": noisy_accuracy(), "meaning": component_meaning(),
           "typing_error": one_typing_error(), "shuffled": shuffled_columns()}
    (RESULTS / "pca_in_use.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            if isinstance(value, dict):
                value = {k: v for k, v in value.items() if k != "curve"}
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
