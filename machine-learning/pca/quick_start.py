"""The two snippets from the article: PCA in five lines of NumPy, and PCA inside a scikit-learn pipeline."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def pca(X, k):
    mean = X.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(X - mean, rowvar=False))
    order = values.argsort()[::-1]          # eigh returns the smallest first
    values, vectors = values[order], vectors[:, order]
    return (X - mean) @ vectors[:, :k], vectors[:, :k], values / values.sum()


def main() -> None:
    X, y = load_wine(return_X_y=True)

    scaled = StandardScaler().fit_transform(X)
    scores, _directions, share = pca(scaled, k=2)
    print(share[:2].round(4))                             # [0.362  0.1921]

    library = PCA(n_components=2).fit_transform(scaled)
    print(np.allclose(np.abs(scores), np.abs(library)))   # True: equal up to sign

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    model = make_pipeline(StandardScaler(), PCA(), LogisticRegression())
    search = GridSearchCV(model, {"pca__n_components": range(1, 14)}, cv=5)
    search.fit(X_train, y_train)
    print(search.best_params_, round(search.score(X_test, y_test), 4))


if __name__ == "__main__":
    main()
