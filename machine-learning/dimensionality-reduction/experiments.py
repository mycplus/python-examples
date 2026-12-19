"""SUP04 measurements: explained variance, reconstruction, trustworthiness and continuity on digits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap
from sklearn.manifold import trustworthiness as sklearn_trustworthiness

import embedding_metrics as em

RESULTS = Path(__file__).resolve().parent / "results"


def close(name: str, own: float, reference: float) -> None:
    if abs(own - reference) > 1e-4:
        raise AssertionError(f"{name}: {own} vs {reference}")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    X, y = load_digits(return_X_y=True)
    n, d = X.shape
    total_variance = float(np.sum(X.var(axis=0)))
    mean_variance = total_variance / d
    print("digits rows", n, "features", d, "classes", int(np.unique(y).size), "total variance", round(total_variance, 4), "mean per feature", round(mean_variance, 4))

    full = PCA(svd_solver="full").fit(X)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    for k in (2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 64):
        print("cumulative evr", k, round(float(cumulative[k - 1]), 4))

    D_X = em.pairwise_distances(X)

    pca_rows = []
    pca2_coords = None
    for k in (2, 5, 10, 20, 30, 40):
        pca = PCA(n_components=k, svd_solver="full", random_state=0).fit(X)
        Z = pca.transform(X)
        D_Z = em.pairwise_distances(Z)
        evr = float(pca.explained_variance_ratio_.sum())
        recon = pca.inverse_transform(Z)
        mse = float(np.mean((X - recon) ** 2))
        trust = em.trustworthiness_scores(D_X, D_Z, [10])[0]
        cont = em.continuity_scores(D_X, D_Z, [10])[0]
        close(f"pca{k} trust", trust, float(sklearn_trustworthiness(X, Z, n_neighbors=10)))
        close(f"pca{k} continuity", cont, float(sklearn_trustworthiness(Z, X, n_neighbors=10)))
        row = {"dims": k, "evr": round(evr, 4), "mse": round(mse, 4), "trust": round(trust, 4), "continuity": round(cont, 4)}
        pca_rows.append(row)
        print("pca", row)
        if k == 2:
            pca2_coords = Z

    tsne_rows = []
    tsne_coords = None
    for seed in (0, 1, 2):
        Z = TSNE(
            n_components=2,
            random_state=seed,
            init="pca",
            learning_rate="auto",
            perplexity=30,
            method="barnes_hut",
        ).fit_transform(X)
        D_Z = em.pairwise_distances(Z)
        trust = em.trustworthiness_scores(D_X, D_Z, [10])[0]
        cont = em.continuity_scores(D_X, D_Z, [10])[0]
        close(f"tsne seed {seed} trust", trust, float(sklearn_trustworthiness(X, Z, n_neighbors=10)))
        close(f"tsne seed {seed} continuity", cont, float(sklearn_trustworthiness(Z, X, n_neighbors=10)))
        row = {"seed": seed, "trust": round(trust, 4), "continuity": round(cont, 4)}
        tsne_rows.append(row)
        print("tsne", row)
        if seed == 0:
            tsne_coords = Z

    isomap = Isomap(n_neighbors=10, n_components=2).fit_transform(X)
    D_iso = em.pairwise_distances(isomap)
    iso_trust = em.trustworthiness_scores(D_X, D_iso, [10])[0]
    iso_cont = em.continuity_scores(D_X, D_iso, [10])[0]
    close("isomap trust", iso_trust, float(sklearn_trustworthiness(X, isomap, n_neighbors=10)))
    close("isomap continuity", iso_cont, float(sklearn_trustworthiness(isomap, X, n_neighbors=10)))
    isomap_row = {"method": "Isomap 2D", "trust": round(iso_trust, 4), "continuity": round(iso_cont, 4)}
    print("isomap", isomap_row)

    rng = np.random.default_rng(0)
    baseline_rows = []
    for name in ("Random projection 2D", "Random scatter 2D"):
        trusts, conts = [], []
        first_Z = None
        for seed in range(20):
            if name.startswith("Random projection"):
                Z = X @ rng.normal(size=(d, 2)) / np.sqrt(d)
            else:
                Z = rng.normal(size=(n, 2))
            D_Z = em.pairwise_distances(Z)
            trusts.append(em.trustworthiness_scores(D_X, D_Z, [10])[0])
            conts.append(em.continuity_scores(D_X, D_Z, [10])[0])
            if seed == 0:
                first_Z = Z
        close(f"{name} first seed trust", trusts[0], float(sklearn_trustworthiness(X, first_Z, n_neighbors=10)))
        close(f"{name} first seed continuity", conts[0], float(sklearn_trustworthiness(first_Z, X, n_neighbors=10)))
        row = {"method": name, "trust": round(float(np.mean(trusts)), 4), "continuity": round(float(np.mean(conts)), 4), "seeds": 20}
        baseline_rows.append(row)
        print("baseline", row)

    ks = [1, 2, 5, 10, 25, 50, 100]
    D_pca2 = em.pairwise_distances(pca2_coords)
    D_tsne = em.pairwise_distances(tsne_coords)
    pca_trust = em.trustworthiness_scores(D_X, D_pca2, ks)
    pca_cont = em.continuity_scores(D_X, D_pca2, ks)
    tsne_trust = em.trustworthiness_scores(D_X, D_tsne, ks)
    tsne_cont = em.continuity_scores(D_X, D_tsne, ks)
    for index, k in enumerate(ks):
        if k in (10, 50):
            close(f"pca k={k} trust curve", pca_trust[index], float(sklearn_trustworthiness(X, pca2_coords, n_neighbors=k)))
            close(f"tsne k={k} trust curve", tsne_trust[index], float(sklearn_trustworthiness(X, tsne_coords, n_neighbors=k)))
    k_rows = [
        {
            "k": k,
            "pca_trust": round(float(pca_trust[index]), 4),
            "pca_continuity": round(float(pca_cont[index]), 4),
            "tsne_trust": round(float(tsne_trust[index]), 4),
            "tsne_continuity": round(float(tsne_cont[index]), 4),
        }
        for index, k in enumerate(ks)
    ]
    for row in k_rows:
        print("k row", row)

    payload = {
        "digits": {
            "rows": int(n),
            "features": int(d),
            "classes": int(np.unique(y).size),
            "total_variance": round(total_variance, 4),
            "mean_variance": round(mean_variance, 4),
            "cumulative": [round(float(value), 4) for value in cumulative],
        },
        "pca_rows": pca_rows,
        "tsne_rows": tsne_rows,
        "isomap": isomap_row,
        "baselines": baseline_rows,
        "k_rows": k_rows,
        "pca2_coords": [[round(float(a), 3), round(float(b), 3)] for a, b in pca2_coords],
        "tsne_coords": [[round(float(a), 3), round(float(b), 3)] for a, b in tsne_coords],
        "labels": [int(value) for value in y],
    }
    (RESULTS / "dimensionality.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote dimensionality.json")


if __name__ == "__main__":
    main()
