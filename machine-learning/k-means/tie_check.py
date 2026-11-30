"""How often this code and scikit-learn disagree from the same start on the
digits training rows, whose integer pixels make exact distance ties common."""

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans

from data import digits_split
from kmeans import kmeans_plusplus, lloyd, squared_distances


def main() -> None:
    X = digits_split()[0]
    labels_differ, iters_differ, ties = [], [], []
    for seed in range(20):
        start = kmeans_plusplus(X, 10, np.random.default_rng(seed))
        d = np.sort(squared_distances(X, start), axis=1)
        ties.append(int((d[:, 0] == d[:, 1]).sum()))
        ours = lloyd(X, start)
        ref = SklearnKMeans(10, init=start, n_init=1, algorithm="lloyd").fit(X)
        if not np.array_equal(ours.labels, ref.labels_):
            labels_differ.append(seed)
        elif ours.n_iter != ref.n_iter_:
            iters_differ.append(seed)
    print("digits training rows, 20 k-means++ starts shared by both implementations")
    print(f"starts with an exact first-step tie: {sum(t > 0 for t in ties)} of 20")
    print(f"final labels differ: {len(labels_differ)} of 20 (seeds {labels_differ})")
    print(
        f"same labels, different iteration count: {len(iters_differ)} (seeds {iters_differ})"
    )


if __name__ == "__main__":
    main()
