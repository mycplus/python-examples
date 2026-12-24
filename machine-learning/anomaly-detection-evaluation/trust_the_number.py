"""When can an anomaly detection score be trusted? Prevalence, ranking, sample size, thresholds, labels and time series.

The scores are drawn from known distributions, so the true answer is known and the metrics can be judged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

import anomaly_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def r4(value) -> float:
    return round(float(value), 4) + 0.0


def precision_at(prevalence: float, recall: float, false_alarm_rate: float) -> float:
    """Expected precision when `prevalence` of all rows are anomalies."""
    hits, false_alarms = prevalence * recall, (1 - prevalence) * false_alarm_rate
    return hits / (hits + false_alarms)


def prevalence(recall: float = 0.8, rates=(0.001, 0.01, 0.02), shares=(0.5, 0.1, 0.01, 0.001)) -> dict:
    """The same detector on data with fewer and fewer anomalies, by formula and by counting a simulated million rows."""
    out = {str(rate): {str(s): r4(precision_at(s, recall, rate)) for s in shares} for rate in rates}
    rng = np.random.default_rng(0)
    truth = rng.random(1_000_000) < 0.01
    flagged = np.where(truth, rng.random(truth.size) < recall, rng.random(truth.size) < 0.02)
    out["simulated, rate 0.02, share 0.01"] = r4(truth[flagged].mean())
    return out


def two_detectors(rng: np.random.Generator, normal: int = 9900, anomalies: int = 100):
    """Steady: every anomaly scores somewhat higher. Sharp: 60 percent score far higher, the rest look normal."""
    y = np.r_[np.zeros(normal), np.ones(anomalies)].astype(int)
    steady = np.r_[rng.normal(size=normal), rng.normal(2, 1, anomalies)]
    seen = rng.random(anomalies) < 0.6
    sharp = np.r_[rng.normal(size=normal), np.where(seen, rng.normal(5, 1, anomalies), rng.normal(size=anomalies))]
    return y, {"steady": steady, "sharp": sharp}


def found_at(y: np.ndarray, score: np.ndarray, budgets) -> list:
    hits = np.cumsum(y[np.argsort(-score)])
    return [int(hits[b - 1]) for b in budgets]


def ranking(draws: int = 200, budgets=(50, 100, 200, 500, 1000, 2000, 3000, 5000)) -> dict:
    """ROC-AUC, average precision and anomalies found within an alert budget."""
    rows: dict = {"steady": [], "sharp": []}
    roc_prefers_steady = 0
    for seed in range(draws):
        y, scores = two_detectors(np.random.default_rng(seed))
        for name, s in scores.items():
            rows[name].append([roc_auc_score(y, s), average_precision_score(y, s), *found_at(y, s, budgets)])
        roc_prefers_steady += rows["steady"][-1][0] > rows["sharp"][-1][0]
    out = {n: {"roc_auc": r4(m[0]), "average_precision": r4(m[1]), "found": {str(b): round(float(v), 1) for b, v in zip(budgets, m[2:])}} for n, m in ((n, np.mean(v, axis=0)) for n, v in rows.items())}
    out["draws_where_roc_auc_prefers_steady"] = f"{roc_prefers_steady} of {draws}"
    return out


def sample_size(counts=(10, 30, 100, 300, 1000), draws: int = 2000, true_recall: float = 0.6) -> dict:
    """Range of measured recall, and how often a detector with recall 0.6 fails to beat one with 0.5 on the same anomalies."""
    rng = np.random.default_rng(0)
    out = {}
    for n in counts:
        better, worse = rng.binomial(n, true_recall, draws) / n, rng.binomial(n, true_recall - 0.1, draws) / n
        low, high = np.percentile(better, [2.5, 97.5])
        out[str(n)] = {"low": r4(low), "high": r4(high), "better_one_not_ahead": r4(np.mean(better <= worse))}
    return out


def normal_rows(rng: np.random.Generator, n: int) -> np.ndarray:
    X, y, _ = lab.make_data(rng, n, 10)
    return X[y == 0]


def threshold(sizes=(500, 5000), draws: int = 20) -> dict:
    """Aim for 1 percent false alarms: cut at the 99th percentile of the training rows, or of fresh normal rows."""
    out = {}
    for n in sizes:
        rows: dict = {}
        for seed in range(draws):
            rng = np.random.default_rng(seed)
            train, fresh, future = (normal_rows(rng, m) for m in (n, n, 20000))
            new, old = lab.detector_scores(train, np.vstack([fresh, future]))
            for name in new:
                test = new[name][n:]
                rows.setdefault(name, []).append([np.mean(test > np.quantile(s, 0.99)) for s in (old[name], new[name][:n])])
            without_itself = NearestNeighbors(n_neighbors=20).fit(train).kneighbors()[0].mean(axis=1)
            rows.setdefault("kNN distance, row not its own neighbour", []).append([np.mean(new["kNN distance"][n:] > np.quantile(without_itself, 0.99))] * 2)
        out[str(n)] = {name: {"cut_from_training": r4(m[0]), "cut_from_fresh_rows": r4(m[1])} for name, m in ((k, np.mean(v, axis=0)) for k, v in rows.items())}
    return out


def partial_labels(draws: int = 200, budget: int = 100) -> dict:
    """50 obvious and 50 subtle anomalies among 10,000 rows, but an old rule has labelled only the obvious ones."""
    rows = []
    for seed in range(draws):
        rng = np.random.default_rng(seed)
        score = np.r_[rng.normal(size=9900), rng.normal(5, 1, 50), rng.normal(1.5, 1, 50)]
        kind = np.r_[np.zeros(9900), np.ones(50), np.full(50, 2)].astype(int)
        top = kind[np.argsort(-score)[:budget]]
        obvious, subtle = np.sum(top == 1), np.sum(top == 2)
        rows.append((obvious / 50, (obvious + subtle) / 100, obvious / budget, (obvious + subtle) / budget, subtle / 50))
    return dict(zip(("recall_measured", "recall_true", "precision_measured", "precision_true", "recall_of_subtle"), map(r4, np.mean(rows, axis=0))))


def f1(y: np.ndarray, flagged: np.ndarray) -> float:
    return 2 * np.sum(y & flagged) / (y.sum() + flagged.sum())


def point_adjustment(rates=(0.005, 0.01, 0.02, 0.05), draws: int = 200) -> dict:
    """Random alarms on 10,000 time steps with five incidents of 100 steps. Adjusted: one hit counts as the whole incident."""
    out = {}
    for rate in rates:
        rows = []
        for seed in range(draws):
            rng = np.random.default_rng(seed)
            starts = [i * 2000 + int(rng.integers(0, 1900)) for i in range(5)]
            y = np.zeros(10000, bool)
            for a in starts:
                y[a:a + 100] = True
            flagged = rng.random(y.size) < rate
            adjusted = flagged.copy()
            for a in starts:
                adjusted[a:a + 100] |= flagged[a:a + 100].any()
            rows.append((f1(y, flagged), f1(y, adjusted)))
        out[str(rate)] = dict(zip(("f1", "f1_adjusted"), map(r4, np.mean(rows, axis=0))))
    return out


def ranking_of_five(draws: int = 20) -> dict:
    """The five detectors of experiments.py on new draws, with and without the ten points between the normal groups."""
    names, rows = [], []
    for seed in range(draws):
        rng = np.random.default_rng(seed)
        X, y, _ = lab.make_data(rng, 5000, 10)
        T, truth, types = lab.make_data(rng, 3000, 10)
        scores, _ = lab.detector_scores(X[y == 0], T)
        names, keep = list(scores), types != "gap"
        rows.append([[average_precision_score(truth, s), average_precision_score(truth[keep], s[keep])] for s in scores.values()])
    mean = np.mean(rows, axis=0)

    def density(P):
        return sum(np.exp(-((P[:, 0] - c) ** 2 + P[:, 1] ** 2) / (2 * 0.8**2)) for c in (-2, 2))

    X, y, _ = lab.make_data(np.random.default_rng(0), 100_000, 10)
    out = {n: {"ap_all_types": r4(a), "ap_without_gap": r4(b)} for n, (a, b) in zip(names, mean)}
    out["normal_rows_in_thinner_places_than_the_gap_centre"] = r4(np.mean(density(X[y == 0]) < density(np.zeros((1, 2)))))
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    out = {"prevalence": prevalence(), "ranking": ranking(), "sample_size": sample_size(), "threshold": threshold(), "partial_labels": partial_labels(),
           "point_adjustment": point_adjustment(), "ranking_of_five": ranking_of_five()}
    (RESULTS / "trust_the_number.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for part, section in out.items():
        print(f"== {part}")
        for key, value in section.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
