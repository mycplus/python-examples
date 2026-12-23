"""PCA helpers for UL06: covariance eigen-decomposition, SVD and scikit-learn."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

HAND_X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 0.0], [3.0, 1.0]])
KS = (1, 2, 5, 10, 20, 30, 40, 50, 64)


def hand_check() -> dict:
    X = HAND_X
    n, p = X.shape
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = Xc.T @ Xc / n
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    evr = eigvals / eigvals.sum()
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigenvalues_svd = s**2 / n
    alignment = [round(float(abs(eigvecs[:, i] @ Vt[i])), 6) for i in range(p)]
    pca = PCA(n_components=2, svd_solver="full").fit(X)
    pca_one = PCA(n_components=1, svd_solver="full").fit(X)
    z = pca_one.transform(X)
    Xhat = pca_one.inverse_transform(z)
    Xhat_eig = mean + (Xc @ eigvecs[:, :1]) @ eigvecs[:, :1].T
    Xhat_svd = mean + (U[:, :1] * s[:1]) @ Vt[:1]
    return {
        "points": X.tolist(),
        "n": n,
        "p": p,
        "mean": [round(float(v), 4) for v in mean],
        "centered": [[round(float(v), 4) for v in row] for row in Xc],
        "covariance": [[round(float(v), 4) for v in row] for row in cov],
        "eigenvalues": [round(float(v), 4) for v in eigvals],
        "eigenvectors": [[round(float(v), 4) for v in row] for row in eigvecs],
        "explained_variance_ratio": [round(float(v), 4) for v in evr],
        "total_variance": round(float(np.trace(cov)), 4),
        "singular_values": [round(float(v), 4) for v in s],
        "eigenvalues_from_svd": [round(float(v), 4) for v in eigenvalues_svd],
        "max_eigenvalue_diff": round(float(np.max(np.abs(eigvals - eigenvalues_svd))), 10),
        "min_component_alignment": min(alignment),
        "component_alignment": alignment,
        "mse_one_component": round(float(np.mean((X - Xhat) ** 2)), 4),
        "mse_one_component_eig": round(float(np.mean((X - Xhat_eig) ** 2)), 4),
        "mse_one_component_svd": round(float(np.mean((X - Xhat_svd) ** 2)), 4),
        "pca_evr": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_singular_values": [round(float(v), 4) for v in pca.singular_values_],
        "reconstruction": [[round(float(v), 4) for v in row] for row in Xhat],
    }


def digits_analysis() -> dict:
    digits = load_digits()
    X = digits.data.astype(float)
    y = digits.target
    n, p = X.shape
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = Xc.T @ Xc / n
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    evr = eigvals / eigvals.sum()
    cumulative = np.cumsum(evr)
    total_variance = float(np.trace(cov))
    mean_variance = total_variance / p
    _U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigenvalues_svd = s**2 / n
    alignment = [abs(float(eigvecs[:, i] @ Vt[i])) for i in range(p)]

    pca = PCA(n_components=p, svd_solver="full").fit(X)
    evr_pca = pca.explained_variance_ratio_
    diff_evr = float(np.max(np.abs(evr - evr_pca)))

    k_stats = []
    reconstruction_diffs = []
    for k in KS:
        z = pca.transform(X)[:, :k]
        Xhat = pca.inverse_transform(np.hstack([z, np.zeros((n, p - k))])) if k < p else pca.inverse_transform(pca.transform(X))
        mse = float(np.mean((X - Xhat) ** 2))
        eig_basis = eigvecs[:, :k]  # from the covariance route, not from scikit-learn
        Xhat_cov = mean + (Xc @ eig_basis) @ eig_basis.T
        reconstruction_diffs.append(float(np.max(np.abs(Xhat - Xhat_cov))))
        k_stats.append({
            "k": k,
            "evr": round(float(evr_pca[:k].sum()), 4),
            "mse": round(mse, 4),
            "mse_from_evr": round(mean_variance * (1.0 - float(evr_pca[:k].sum())), 4),
        })

    first_k = {}
    for level in (0.8, 0.9, 0.95, 0.99):
        first_k[str(level)] = int(np.argmax(cumulative >= level) + 1)

    full_transform = pca.transform(X)
    mse_by_k = []
    for k in range(1, 51):
        Xhat = mean + full_transform[:, :k] @ pca.components_[:k]
        mse_by_k.append(round(float(np.mean((X - Xhat) ** 2)), 4))

    eigenimages = []
    for i in range(8):
        image = pca.components_[i].reshape(8, 8)
        eigenimages.append({
            "component": i + 1,
            "evr": round(float(evr_pca[i]), 4),
            "values": [[round(float(v), 3) for v in row] for row in image],
        })

    return {
        "n": int(n),
        "p": int(p),
        "classes": len(np.unique(y)),
        "total_variance": round(total_variance, 4),
        "mean_variance": round(mean_variance, 4),
        "baseline_mse_zero_components": round(mean_variance, 4),
        "evr": [round(float(v), 4) for v in evr_pca],
        "cumulative": [round(float(v), 4) for v in cumulative],
        "singular_values": [round(float(v), 4) for v in pca.singular_values_],
        "eigenvalues": [round(float(v), 6) for v in eigvals],
        "eigenvalues_from_svd": [round(float(v), 6) for v in eigenvalues_svd],
        "max_eigenvalue_diff": round(float(np.max(np.abs(eigvals - eigenvalues_svd))), 10),
        "min_alignment_first_ten": round(min(alignment[:10]), 6),
        "components_near_zero": int(np.sum(eigvals < 1e-8)),
        "max_evr_diff_cov_vs_sklearn": round(diff_evr, 10),
        "max_reconstruction_diff_cov_vs_pca": round(max(reconstruction_diffs), 10),
        "k_stats": k_stats,
        "mse_by_k": mse_by_k,
        "k_for_threshold": first_k,
        "eigenimages": eigenimages,
    }
