"""Gaussian mixtures on the iris table: compare settings with BIC, then read the probabilities."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.mixture import GaussianMixture

iris = load_iris()
X = iris.data

fits = []
for kind in ("spherical", "diag", "tied", "full"):
    for k in range(1, 7):
        model = GaussianMixture(k, covariance_type=kind, n_init=10, random_state=0).fit(X)
        fits.append((model.bic(X), kind, k))
for bic, kind, k in sorted(fits)[:4]:
    print(f"BIC {bic:.0f}  {kind}, {k} groups")

model = GaussianMixture(3, covariance_type="full", n_init=10, random_state=0).fit(X)
labels = model.predict(X)
for g in range(3):
    print("group", g, "species", np.bincount(iris.target[labels == g], minlength=3))

chance = model.predict_proba(X)
unsure = np.flatnonzero(chance.max(axis=1) < 0.9)
print(len(unsure), "flowers below 0.9")
print("flower", unsure[0], chance[unsure[0]].round(2))
