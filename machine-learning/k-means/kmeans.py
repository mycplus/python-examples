"""K-means clustering from scratch with NumPy: Lloyd's algorithm, random
initialisation and k-means++ seeding (Arthur and Vassilvitskii, 2007)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def squared_distances(X: FloatArray, centers: FloatArray) -> FloatArray:
    """Squared Euclidean distance from every row of X to every centre: (n, k)."""
    diff = X[:, None, :] - centers[None, :, :]
    out: FloatArray = np.einsum("ijk,ijk->ij", diff, diff)
    return out


def random_init(X: FloatArray, k: int, rng: np.random.Generator) -> FloatArray:
    """Forgy initialisation: k distinct rows chosen uniformly at random."""
    return X[rng.choice(len(X), size=k, replace=False)].copy()


def kmeans_plusplus(X: FloatArray, k: int, rng: np.random.Generator) -> FloatArray:
    """k-means++: each new centre is a row drawn with probability D(x)^2 / sum D^2."""
    n = len(X)
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    d2 = squared_distances(X, centers[:1])[:, 0]
    for j in range(1, k):
        total = d2.sum()
        # every row already sits on a centre: any choice costs nothing
        idx = rng.integers(n) if total == 0 else rng.choice(n, p=d2 / total)
        centers[j] = X[idx]
        d2 = np.minimum(d2, squared_distances(X, centers[j : j + 1])[:, 0])
    return centers


def update_centers(
    X: FloatArray, labels: IntArray, centers: FloatArray, d2_min: FloatArray
) -> FloatArray:
    """Mean of each cluster. An empty cluster takes the row farthest from its
    centre, and that row leaves the cluster it was assigned to. A row is only
    taken from a cluster that keeps at least one other member, so a donation
    never empties a cluster and every cluster ends with at least one row."""
    k = len(centers)
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros_like(centers)
    np.add.at(sums, labels, X)
    owner = labels.copy()
    far = np.argsort(-d2_min, kind="stable")
    position = 0
    for j in np.flatnonzero(counts == 0):
        while counts[owner[far[position]]] <= 1:
            position += 1  # taking this row would empty its cluster
        row = far[position]
        position += 1
        donor = owner[row]
        sums[donor] -= X[row]
        counts[donor] -= 1
        sums[j], counts[j] = X[row], 1
        owner[row] = j
    return sums / np.maximum(counts, 1)[:, None]


@dataclass
class LloydResult:
    centers: FloatArray
    labels: IntArray
    inertia: float
    n_iter: int
    history: list[float] = field(default_factory=list)


def lloyd(
    X: FloatArray, centers: FloatArray, max_iter: int = 300, tol: float = 1e-4
) -> LloydResult:
    """Alternate the assignment and update steps until the centres stop moving:
    the total squared shift falls to tol times the mean feature variance, the
    stopping rule scikit-learn uses. Unchanged labels give a shift of zero."""
    tol_abs = tol * float(np.mean(np.var(X, axis=0)))
    C = centers.astype(np.float64, copy=True)
    history: list[float] = []
    for it in range(1, max_iter + 1):
        d2 = squared_distances(X, C)
        labels = d2.argmin(axis=1)
        d2_min = d2[np.arange(len(X)), labels]
        history.append(float(d2_min.sum()))
        new = update_centers(X, labels, C, d2_min)
        shift = float(((new - C) ** 2).sum())
        C = new
        if shift <= tol_abs:
            break
    # the centres moved after the last assignment, so assign once more
    d2 = squared_distances(X, C)
    labels = d2.argmin(axis=1).astype(np.int64)
    inertia = float(d2[np.arange(len(X)), labels].sum())
    return LloydResult(C, labels, inertia, it, history)


class KMeans:
    """K-means with a choice of initialisation, run n_init times; the run with
    the lowest inertia wins."""

    def __init__(
        self,
        n_clusters: int,
        init: str | ArrayLike = "k-means++",
        n_init: int = 1,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _check(self, X: ArrayLike) -> FloatArray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("X must be a non-empty 2-D array")
        if not np.isfinite(arr).all():
            raise ValueError("X contains NaN or infinity")
        return arr

    def fit(self, X: ArrayLike) -> KMeans:
        arr = self._check(X)
        k = self.n_clusters
        if not 1 <= k <= len(arr):
            raise ValueError(f"n_clusters must be between 1 and {len(arr)}, got {k}")
        if self.n_init < 1 or self.max_iter < 1:
            raise ValueError("n_init and max_iter must be at least 1")
        rng = np.random.default_rng(self.random_state)
        best: LloydResult | None = None
        for _ in range(self.n_init):
            if isinstance(self.init, str):
                if self.init == "k-means++":
                    start = kmeans_plusplus(arr, k, rng)
                elif self.init == "random":
                    start = random_init(arr, k, rng)
                else:
                    raise ValueError(f"unknown init {self.init!r}")
            else:
                start = np.asarray(self.init, dtype=np.float64)
                if start.shape != (k, arr.shape[1]):
                    raise ValueError(
                        "init array must have shape (n_clusters, n_features)"
                    )
            run = lloyd(arr, start, self.max_iter, self.tol)
            if best is None or run.inertia < best.inertia:
                best = run
        assert best is not None
        self.cluster_centers_ = best.centers
        self.labels_ = best.labels
        self.inertia_ = best.inertia
        self.n_iter_ = best.n_iter
        self.history_ = best.history
        return self

    def predict(self, X: ArrayLike) -> IntArray:
        arr = self._check(X)
        if arr.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("X has a different number of features from the fit")
        return (
            squared_distances(arr, self.cluster_centers_)
            .argmin(axis=1)
            .astype(np.int64)
        )
