"""The snippet from the article: a short report for any anomaly score, with a range and the precision to expect in real use."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


def report(y, score, cut, real_share, draws=1000):
    flagged = score > cut
    recall, false_alarms = flagged[y == 1].mean(), flagged[y == 0].mean()
    rng = np.random.default_rng(0)
    again = [rng.choice(flagged[y == 1], np.sum(y == 1)).mean() for _ in range(draws)]
    low, high = np.percentile(again, [2.5, 97.5])
    expected = real_share * recall / (real_share * recall + (1 - real_share) * false_alarms)
    print(f"anomalies in the test set   {y.mean():.0%}")
    print(f"ROC-AUC                     {roc_auc_score(y, score):.2f}")
    print(f"average precision           {average_precision_score(y, score):.2f}  (random: {y.mean():.2f})")
    print(f"recall                      {recall:.0%}  (range {low:.0%} to {high:.0%})")
    print(f"false alarm rate            {false_alarms:.1%}")
    print(f"precision in the test set   {y[flagged].mean():.0%}")
    print(f"precision at {real_share:.0%} anomalies  {expected:.0%}")


def main() -> None:
    data = load_breast_cancer()
    order = np.random.default_rng(0).permutation(np.flatnonzero(data.target == 1))   # benign = normal
    train, fresh, normal = np.split(order, [150, 250])
    malignant = np.flatnonzero(data.target == 0)

    model = IsolationForest(n_estimators=300, random_state=0).fit(data.data[train])
    cut = np.quantile(-model.score_samples(data.data[fresh]), 0.95)      # normal rows that were not used for training
    test = np.concatenate([normal, malignant])
    report((data.target[test] == 0).astype(int), -model.score_samples(data.data[test]), cut, real_share=0.01)


if __name__ == "__main__":
    main()
