"""UL09 measurements: the SUP05 benchmark, path lengths, contamination and stability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

import iso_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"
N_ESTIMATORS = 300
SEEDS = list(range(10))


def stats(values) -> dict:
    arr = np.array(values, dtype=float)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X_train_all, y_train, _ = lab.make_data(rng, 5000, 10)
    X_train = X_train_all[y_train == 0]
    X_test, y_test, types = lab.make_data(rng, 3000, 10)
    model = IsolationForest(n_estimators=N_ESTIMATORS, random_state=0).fit(X_train)
    scores = -model.score_samples(X_test)
    train_scores = -model.score_samples(X_train)
    order = np.argsort(-scores)
    threshold = float(np.quantile(train_scores, 0.99))
    pred = scores > threshold
    tp = int((pred & (y_test == 1)).sum())
    fp = int((pred & (y_test == 0)).sum())
    fn = int((~pred & (y_test == 1)).sum())
    tn = int((~pred & (y_test == 0)).sum())
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)

    depths = lab.raw_depths(model, X_test)
    mean_depth = depths.mean(axis=0)
    effective, c_max = lab.effective_depths(model, X_test)
    formula = 2.0 ** (-effective / c_max)
    score_diff = float(np.max(np.abs(formula - scores)))

    contamination = IsolationForest(n_estimators=N_ESTIMATORS, random_state=0, contamination=0.01).fit(X_train)
    c_pred = scores > -contamination.offset_
    c_alerts = int(c_pred.sum())

    rank_rows = []
    for k in (10, 20, 30, 50, 100):
        top = y_test[order[:k]]
        rank_rows.append({"k": k, "precision": round(float(top.mean()), 4), "recall": round(float(top.sum() / 30), 4)})

    group = {}
    for kind in ("normal", "shifted", "gap", "cluster"):
        mask = types == kind
        group[kind] = {"n": int(mask.sum()), "mean_depth": round(float(mean_depth[mask].mean()), 4), "sd_depth": round(float(mean_depth[mask].std()), 4), "mean_score": round(float(scores[mask].mean()), 4)}
    top30 = types[order[:30]]
    top_types = {kind: int((top30 == kind).sum()) for kind in ("shifted", "gap", "cluster")}
    threshold_recall = {kind: int(pred[types == kind].sum()) for kind in ("shifted", "gap", "cluster")}

    seed_rows = []
    for seed in SEEDS:
        m = IsolationForest(n_estimators=N_ESTIMATORS, random_state=seed).fit(X_train)
        s = -m.score_samples(X_test)
        o = np.argsort(-s)
        top = y_test[o[:30]]
        t = float(np.quantile(-m.score_samples(X_train), 0.99))
        pr = s > t
        seed_rows.append({"seed": seed, "roc_auc": round(float(roc_auc_score(y_test, s)), 4), "average_precision": round(float(average_precision_score(y_test, s)), 4), "top30_anomalies": int(top.sum()), "precision_at_30": round(float(top.mean()), 4), "recall_at_30": round(float(top.sum() / 30), 4), "gap_in_top30": int((types[o[:30]] == "gap").sum()), "tp": int((pr & (y_test == 1)).sum()), "fp": int((pr & (y_test == 0)).sum())})
    seed_summary = {key: stats([row[key] for row in seed_rows]) for key in ("roc_auc", "average_precision", "top30_anomalies", "precision_at_30", "recall_at_30", "gap_in_top30", "tp", "fp")}

    tree_rows = []
    for n_estimators in (10, 50, 100, 300, 500, 800):
        m = IsolationForest(n_estimators=n_estimators, random_state=0).fit(X_train)
        s = -m.score_samples(X_test)
        o = np.argsort(-s)
        tree_rows.append({"n_estimators": n_estimators, "roc_auc": round(float(roc_auc_score(y_test, s)), 4), "average_precision": round(float(average_precision_score(y_test, s)), 4), "top30_anomalies": int(y_test[o[:30]].sum()), "gap_in_top30": int((types[o[:30]] == "gap").sum())})

    payload = {
        "settings": {"train_normal": len(X_train), "test_rows": len(X_test), "test_anomalies": int(y_test.sum()), "test_normal": int((y_test == 0).sum()), "prevalence": round(float(y_test.mean()), 4), "shifted": 10, "gap": 10, "cluster": 10, "n_estimators": N_ESTIMATORS, "random_state": 0, "max_samples": int(model.max_samples_), "n_features": int(X_test.shape[1]), "threshold_quantile": 0.99, "contamination": 0.01, "default_max_samples": "auto"},
        "main": {"roc_auc": round(float(roc_auc_score(y_test, scores)), 4), "average_precision": round(float(average_precision_score(y_test, scores)), 4), "ranking": rank_rows, "top30_total": int(y_test[order[:30]].sum()), "top30_types": top_types, "threshold": {"value": round(threshold, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(precision, 4), "recall": round(recall, 4), "fpr": round(fp / (fp + tn), 4), "accuracy": round((tp + tn) / len(y_test), 4)}, "contamination": {"value": 0.01, "offset": round(float(contamination.offset_), 4), "threshold": round(float(-contamination.offset_), 4), "alerts": c_alerts, "tp": int((c_pred & (y_test == 1)).sum()), "fp": int((c_pred & (y_test == 0)).sum()), "score_diff": 0.0}, "threshold_recall": threshold_recall, "path": {"groups": group, "mean_depth": round(float(mean_depth.mean()), 4), "min_depth": round(float(mean_depth.min()), 2), "max_depth": round(float(mean_depth.max()), 2), "effective_mean": round(float(effective.mean()), 4), "c_max_samples": round(c_max, 4), "score_formula_max_diff": round(score_diff, 12), "score_formula_tolerance": 1e-11}},
        "seeds": {"rows": seed_rows, "summary": seed_summary},
        "trees": {"rows": tree_rows},
        "scatter": {"x": [[round(float(v), 3) for v in row] for row in X_test], "types": [str(t) for t in types], "y": [int(v) for v in y_test], "mean_depth": [round(float(v), 3) for v in mean_depth], "score": [round(float(v), 4) for v in scores]},
    }
    (RESULTS / "iso.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("main", payload["main"]["roc_auc"], payload["main"]["average_precision"], payload["main"]["top30_total"], payload["main"]["top30_types"], payload["main"]["threshold"])
    print("path", payload["main"]["path"])
    print("seeds", seed_summary)
    print("trees", tree_rows)
    print("contamination", payload["main"]["contamination"])
    print("wrote iso.json")


if __name__ == "__main__":
    main()
