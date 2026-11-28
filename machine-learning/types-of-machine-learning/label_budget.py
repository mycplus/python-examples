"""How far each paradigm gets as the label budget falls.

For every split seed the 150 iris rows are divided once into 112 training and
38 held-out rows. Inside the training rows only, a labelled subset is drawn and
three things are fitted:

- supervised: logistic regression on the labelled subset alone;
- semi-supervised: LabelSpreading on all 112 training rows with those same
  labels and the rest marked -1;
- unsupervised: k-means on all 112 rows with no labels at all, scored with
  Adjusted Rand Index after the fact.

The 38 held-out rows are touched only by `predict` and `score`. Classification
accuracy and ARI are recorded separately on purpose: they are different scales
and the article never compares them as if they were the same metric.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading

SEEDS = 30
BUDGETS = [5, 10, 15, 25, 40, 60, 84, 112]
FEATURE_COUNT = 4
RESULTS = Path(__file__).resolve().parent / "results"


def split_data(seed: int):
    iris = load_iris()
    index = np.arange(len(iris.data))
    train, test = train_test_split(
        index, test_size=0.25, random_state=seed, stratify=iris.target
    )
    return iris.data, iris.target, train, test


def choose_labels(y_train: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Pick `count` labelled rows, spread across the classes present."""
    classes, counts = np.unique(y_train, return_counts=True)
    if count >= len(y_train):
        return np.arange(len(y_train))
    shares = np.maximum(np.round(counts / counts.sum() * count).astype(int), 1)
    while shares.sum() > count:
        shares[int(np.argmax(shares))] -= 1
    while shares.sum() < count:
        shares[int(np.argmax(counts - shares))] += 1
    picked: list[int] = []
    for cls, share in zip(classes, shares):
        pool = np.flatnonzero(y_train == cls)
        picked.extend(rng.choice(pool, size=int(share), replace=False).tolist())
    return np.array(sorted(picked))


def supervised_accuracy(X_train, y_train, X_test, y_test, labelled) -> float:
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ).fit(X_train[labelled], y_train[labelled])
    return float(accuracy_score(y_test, model.predict(X_test)))


def baseline_accuracy(X_train, y_train, X_test, y_test, labelled) -> float:
    model = DummyClassifier(strategy="most_frequent").fit(
        X_train[labelled], y_train[labelled]
    )
    return float(accuracy_score(y_test, model.predict(X_test)))


def semi_supervised_accuracy(X_train, y_train, X_test, y_test, labelled) -> float:
    target = np.full(len(X_train), -1)
    target[labelled] = y_train[labelled]
    scaler = StandardScaler().fit(X_train)
    # RBF rather than kNN: at five labels the kNN graph leaves points with no
    # labelled neighbour, which divides by a zero normaliser (a runtime warning
    # with undefined output). The RBF graph is dense, so the same fit is defined.
    model = LabelSpreading(kernel="rbf", alpha=0.2, max_iter=200)
    model.fit(scaler.transform(X_train), target)
    return float(accuracy_score(y_test, model.predict(scaler.transform(X_test))))


def main() -> None:
    iris = load_iris()
    rows: dict[int, dict[str, list[float]]] = {
        budget: {"supervised": [], "semi": [], "baseline": []} for budget in BUDGETS
    }
    kmeans_heldout: list[float] = []
    kmeans_insample: list[float] = []
    paired_15: list[float] = []

    for seed in range(SEEDS):
        X, y, train, test = split_data(seed)
        X_train, y_train = X[train], y[train]
        X_test, y_test = X[test], y[test]
        rng = np.random.default_rng(seed)

        for budget in BUDGETS:
            labelled = choose_labels(y_train, budget, rng)
            rows[budget]["supervised"].append(
                supervised_accuracy(X_train, y_train, X_test, y_test, labelled)
            )
            rows[budget]["semi"].append(
                semi_supervised_accuracy(X_train, y_train, X_test, y_test, labelled)
            )
            rows[budget]["baseline"].append(
                baseline_accuracy(X_train, y_train, X_test, y_test, labelled)
            )
            if budget == 15:
                paired_15.append(
                    rows[budget]["supervised"][-1] - rows[budget]["semi"][-1]
                )

        scaled = StandardScaler().fit_transform(X_train)
        model = KMeans(n_clusters=3, n_init=10, random_state=seed).fit(scaled)
        scaler = StandardScaler().fit(X_train)
        test_clusters = model.predict(scaler.transform(X_test))
        kmeans_heldout.append(float(adjusted_rand_score(y_test, test_clusters)))
        kmeans_insample.append(float(adjusted_rand_score(y_train, model.labels_)))

    print("label budget: how far each paradigm gets as labels are removed")
    print(f"dataset          iris, {len(iris.data)} rows, {FEATURE_COUNT} features, "
          f"{len(iris.target_names)} classes")
    print(f"protocol         {SEEDS} split seeds, 112 training / 38 held-out rows per seed")
    print("labelled rows    drawn only from the 112 training rows, shared by the "
          "supervised and semi-supervised runs")
    print()
    print("labelled   supervised accuracy     semi-supervised accuracy   baseline")
    print("rows       mean      sd            mean      sd               mean")
    for budget in BUDGETS:
        entry = rows[budget]
        sup = np.asarray(entry["supervised"])
        semi = np.asarray(entry["semi"])
        base = np.asarray(entry["baseline"])
        print(f"{budget:>8}   {sup.mean():.4f}   {sup.std(ddof=1):.4f}        "
              f"{semi.mean():.4f}   {semi.std(ddof=1):.4f}          {base.mean():.4f}")

    paired = np.asarray(paired_15)
    print()
    print(f"15-labelled paired comparison, supervised minus semi-supervised: "
          f"mean {paired.mean():+.4f}, sd {paired.std(ddof=1):.4f}, "
          f"supervised ahead on {int((paired > 0).sum())} of {SEEDS} seeds")

    held = np.asarray(kmeans_heldout)
    inside = np.asarray(kmeans_insample)
    print()
    print("k-means, no labels at any point")
    print(f"held-out ARI       mean {held.mean():.4f}   sd {held.std(ddof=1):.4f}   "
          f"min {held.min():.4f}   max {held.max():.4f}")
    print(f"in-sample ARI      mean {inside.mean():.4f}   sd {inside.std(ddof=1):.4f}")
    print("note               ARI and accuracy are different scales; the table above "
          "does not compare them")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "iris",
        "seeds": SEEDS,
        "budgets": BUDGETS,
        "heldout_rows": 38,
        "training_rows": 112,
        "results": {
            str(budget): {
                "supervised_mean": float(np.mean(rows[budget]["supervised"])),
                "supervised_sd": float(np.std(rows[budget]["supervised"], ddof=1)),
                "semi_mean": float(np.mean(rows[budget]["semi"])),
                "semi_sd": float(np.std(rows[budget]["semi"], ddof=1)),
                "baseline_mean": float(np.mean(rows[budget]["baseline"])),
                "supervised": rows[budget]["supervised"],
                "semi": rows[budget]["semi"],
            }
            for budget in BUDGETS
        },
        "paired_15": {
            "mean": float(paired.mean()),
            "sd": float(paired.std(ddof=1)),
            "supervised_wins": int((paired > 0).sum()),
        },
        "kmeans": {
            "heldout_mean": float(held.mean()),
            "heldout_sd": float(held.std(ddof=1)),
            "heldout_min": float(held.min()),
            "heldout_max": float(held.max()),
            "insample_mean": float(inside.mean()),
            "heldout": kmeans_heldout,
        },
    }
    out = RESULTS / "label_budget.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print()
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
