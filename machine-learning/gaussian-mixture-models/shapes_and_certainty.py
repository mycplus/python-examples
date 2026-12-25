"""How Gaussian mixtures behave in use: shape of the groups, number of groups, starts, certainty and real tables."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_moons
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"
TYPES = ("spherical", "diag", "tied", "full")
DRAWS = 20


def r3(value) -> float:
    return round(float(value), 3) + 0.0


def groups(seed: int, centres, spreads, sizes, turn=None, skew: bool = False):
    """Normal groups in two columns; skew=True squeezes each group to one side with an exponential draw."""
    rng = np.random.default_rng(seed)
    parts = [(rng.exponential(size=(n, 2)) if skew else rng.normal(size=(n, 2))) * s + c for c, s, n in zip(centres, spreads, sizes)]
    X = np.vstack(parts)
    return X if turn is None else X @ np.array(turn), np.repeat(np.arange(len(sizes)), sizes)


ROW = [(-3, 0), (0, 0), (3, 0)]
TURN = [[0.8, 0.6], [-0.6, 0.8]]
DATA = {
    "round, equal width": lambda s: groups(s, ROW, [0.8] * 3, [100] * 3),
    "round, different width": lambda s: groups(s, ROW, [0.5, 1.2, 0.5], [100] * 3),
    "long and tilted": lambda s: groups(s, [(0, -2.4), (0, 0), (0, 2.4)], [(3, 0.5)] * 3, [100] * 3, TURN),
    "one large, two small": lambda s: groups(s, ROW, [0.8] * 3, [20, 260, 20]),
    "skewed": lambda s: groups(s, [(-4, 0), (0, 0), (4, 0)], [1.0] * 3, [100] * 3, skew=True),
    "half circles": lambda s: make_moons(300, noise=0.05, random_state=s),
}


def mixture(X, k: int, kind: str = "full", n_init: int = 5, **more) -> GaussianMixture:
    return GaussianMixture(k, covariance_type=kind, n_init=n_init, random_state=0, max_iter=500, **more).fit(X)


def k_means(X, k: int):
    return KMeans(k, n_init=10, random_state=0).fit_predict(X)


def best_k(X, kind: str = "full", ks=range(1, 8)) -> int:
    return min(ks, key=lambda k: mixture(X, k, kind).bic(X))


def shapes() -> dict:
    """Agreement with the true groups when the number of groups is given."""
    out = {}
    for name, make in DATA.items():
        rows = []
        for seed in range(DRAWS):
            X, y = make(seed)
            k = len(set(y))
            rows.append([adjusted_rand_score(y, k_means(X, k))] + [adjusted_rand_score(y, mixture(X, k, t).predict(X)) for t in TYPES])
        out[name] = dict(zip(("k-means", *TYPES), map(r3, np.mean(rows, axis=0))))
    return out


def number_of_groups() -> dict:
    """The number of groups with the lowest BIC, 1 to 7, full covariance."""
    out = {name: {str(k): n for k, n in sorted(Counter(best_k(make(s)[0]) for s in range(DRAWS)).items())} for name, make in DATA.items()}
    out["no groups"] = {str(k): n for k, n in sorted(Counter(best_k(np.random.default_rng(s).normal(size=(300, 2))) for s in range(DRAWS)).items())}
    return out


def matched(y, labels):
    """Rename the groups so that they agree with the true labels as often as possible."""
    table = confusion_matrix(y, labels)
    rows, cols = linear_sum_assignment(-table)
    names = dict(zip(cols.tolist(), rows.tolist()))
    return np.array([names[v] for v in labels.tolist()])


def certainty_table(pairs) -> dict:
    """Is a row with a probability of 0.8 in the right group eight times out of ten?"""
    top, right = (np.concatenate(v) for v in zip(*pairs))
    out = {"mean probability": r3(top.mean()), "share right": r3(right.mean())}
    for lo, hi in ((0.0, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 1.01)):
        inside = (top >= lo) & (top < hi)
        if not inside.any():
            continue
        out[f"{lo} to {min(hi, 1.0)}"] = {"rows": int(inside.sum()), "mean probability": r3(top[inside].mean()), "share right": r3(right[inside].mean())}
    return out


def judged(X, y, kind: str):
    model = mixture(X, len(set(y)), kind)
    p = model.predict_proba(X)
    return p.max(axis=1), matched(y, p.argmax(axis=1)) == y


def certainty() -> dict:
    out = {name: certainty_table([judged(*DATA[name](s), "full") for s in range(DRAWS)]) for name in ("round, different width", "skewed")}
    cancer = load_breast_cancer()
    X = StandardScaler().fit_transform(cancer.data)
    for kind in ("diag", "full"):
        out[f"breast cancer, {kind}"] = certainty_table([judged(X, cancer.target, kind)])
    return out


def real_tables() -> dict:
    out = {}
    for name, load in (("iris", load_iris), ("wine", load_wine), ("breast cancer", load_breast_cancer)):
        data = load()
        k = len(data.target_names)
        for scale in ("raw", "standardised"):
            X = StandardScaler().fit_transform(data.data) if scale == "standardised" else data.data
            row: dict = {"rows": len(X), "columns": X.shape[1], "k-means": r3(adjusted_rand_score(data.target, k_means(X, k)))}
            for t in TYPES:
                model = mixture(X, k, t)
                row[t] = {"ari": r3(adjusted_rand_score(data.target, model.predict(X))), "bic": round(float(model.bic(X))), "parameters": int(model._n_parameters()), "best k": best_k(X, t)}
            out[f"{name}, {scale}"] = row
    return out


def starts() -> dict:
    """Full covariance on the long, tilted groups: where the fit begins and how many times it is repeated."""
    out = {}
    for init in ("kmeans", "k-means++", "random_from_data"):
        for n_init in (1, 5, 30):
            scores = []
            for seed in range(DRAWS):
                X, y = DATA["long and tilted"](seed)
                scores.append(adjusted_rand_score(y, mixture(X, 3, n_init=n_init, init_params=init).predict(X)))
            out[f"{init}, {n_init}"] = {"ari": r3(np.mean(scores)), "above 0.8": int(sum(s > 0.8 for s in scores)), "draws": DRAWS}
    ks = Counter(min(range(1, 7), key=lambda k: mixture(X, k, n_init=30, init_params="random_from_data").bic(X)) for X, _ in (DATA["long and tilted"](s) for s in range(DRAWS)))
    out["number of groups by BIC with random_from_data, 30"] = {str(k): n for k, n in sorted(ks.items())}
    return out


def repeated_rows(copies: int = 20) -> dict:
    """Three groups plus copies of one single row: a component can shrink onto the copies."""
    X, _ = DATA["round, equal width"](0)
    X = np.vstack([X, np.tile([1.5, 3.0], (copies, 1))])
    out = {}
    for k in (3, 4):
        model = mixture(X, k, n_init=20)
        spread = [float(np.sqrt(np.trace(c) / 2)) for c in model.covariances_]
        narrow = int(np.argmin(spread))
        out[f"{k} components"] = {"bic": round(float(model.bic(X))), "narrowest standard deviation": float(f"{spread[narrow]:.2g}"), "rows in it": int(np.sum(model.predict(X) == narrow))}
    return out


def timing() -> dict:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100_000, 10)) + rng.integers(0, 10, size=(100_000, 1)) * 1.5
    out = {}
    for name, model in (("k-means", KMeans(10, n_init=1, random_state=0)), ("mixture, full", GaussianMixture(10, random_state=0)), ("mixture, diag", GaussianMixture(10, covariance_type="diag", random_state=0))):
        t = time.perf_counter()
        model.fit(X)
        out[name] = {"seconds": round(time.perf_counter() - t, 1), "steps": int(model.n_iter_)}
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    results = {f.__name__: f() for f in (shapes, number_of_groups, certainty, real_tables, starts, repeated_rows)}
    (RESULTS / "shapes_and_certainty.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, part in results.items():
        print("==", name)
        for key, value in part.items():
            print(f"  {key}: {value}")
    print("== timing (varies from run to run)")
    for key, value in timing().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
