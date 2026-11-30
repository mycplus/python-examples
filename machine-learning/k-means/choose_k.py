"""Choosing k on the wine data, and what forgetting to scale costs.

Features are standardised with the training rows' mean and standard deviation
only. For each k, the best of ten k-means++ starts is kept. Inertia and
silhouette are computed on the 133 training rows (in-sample); the held-out
silhouette scores the 45 test rows assigned to the trained centres.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score

from data import wine_split
from kmeans import KMeans

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    X_train, X_test, _, y_test, names = wine_split()
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    Z_train, Z_test = (X_train - mean) / std, (X_test - mean) / std

    rows = []
    print("wine, standardised, best of 10 k-means++ starts per k")
    print(f"{'k':>3}{'inertia':>10}{'drop':>8}{'silhouette':>12}{'held-out':>10}")
    previous = None
    for k in range(2, 9):
        model = KMeans(k, n_init=10, random_state=0).fit(Z_train)
        sil = silhouette_score(Z_train, model.labels_)
        held = silhouette_score(Z_test, model.predict(Z_test))
        drop = "" if previous is None else f"{1 - model.inertia_ / previous:.0%}"
        print(f"{k:>3}{model.inertia_:>10.1f}{drop:>8}{sil:>12.3f}{held:>10.3f}")
        rows.append(
            {"k": k, "inertia": model.inertia_, "silhouette": sil, "held_out": held}
        )
        previous = model.inertia_

    print()
    print("k=3 against the cultivar labels (ARI on the 45 held-out wines)")
    scaled = KMeans(3, n_init=10, random_state=0).fit(Z_train)
    raw = KMeans(3, n_init=10, random_state=0).fit(X_train)
    ari_scaled = adjusted_rand_score(y_test, scaled.predict(Z_test))
    ari_raw = adjusted_rand_score(y_test, raw.predict(X_test))
    top = int(np.argmax(X_train.var(axis=0)))
    share = X_train.var(axis=0)[top] / X_train.var(axis=0).sum()
    print(f"  standardised features: ARI {ari_scaled:.3f}")
    print(f"  raw features:          ARI {ari_raw:.3f}")
    print(f"  in the raw data, {names[top]} carries {share:.1%} of the total variance")

    RESULTS.mkdir(exist_ok=True)
    out = {
        "by_k": rows,
        "ari_scaled": ari_scaled,
        "ari_raw": ari_raw,
        "dominant_feature": names[top],
        "dominant_share": share,
    }
    (RESULTS / "choose_k.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
