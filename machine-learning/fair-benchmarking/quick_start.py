"""Compare two models on the same 20 splits and check whether the difference can be trusted."""

from __future__ import annotations

import numpy as np
from scipy.stats import t
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def corrected_p_value(differences: np.ndarray, train_rows: int, test_rows: int) -> float:
    d = np.asarray(differences)
    error = np.sqrt((1 / len(d) + test_rows / train_rows) * d.var(ddof=1))
    return float(2 * t.sf(abs(d.mean()) / error, len(d) - 1))


X, y = load_breast_cancer(return_X_y=True)
splits = list(StratifiedShuffleSplit(20, test_size=0.2, random_state=0).split(X, y))

logistic = make_pipeline(StandardScaler(), LogisticRegression())
forest = RandomForestClassifier(random_state=0)
a = cross_val_score(logistic, X, y, cv=splits)
b = cross_val_score(forest, X, y, cv=splits)

train, test = splits[0]
print(f"{a.mean():.3f} against {b.mean():.3f}")
print(f"wins {(a > b).sum()}, losses {(a < b).sum()}, ties {(a == b).sum()}")
print(f"p value {corrected_p_value(a - b, len(train), len(test)):.3f}")
