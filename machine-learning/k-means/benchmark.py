"""Time Lloyd's algorithm on the digits training rows from the shared starting
centres: plain Python lists, this NumPy code, and scikit-learn, all on one
thread. The C++ companion's kmeans_bench does the same work.

scikit-learn may take a different number of iterations from the same start
(it centres the data first, which breaks exact distance ties differently), so
the fair comparison is the time per iteration."""

import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from threadpoolctl import threadpool_limits

from kmeans import lloyd

DATA = Path(__file__).resolve().parent / "data"


def plain_python_lloyd(rows: list[list[float]], centers: list[list[float]]) -> int:
    """Assignment and mean update with lists only; stops when labels repeat."""
    old: list[int] = []
    for it in range(1, 301):
        labels = []
        for x in rows:
            dists = [
                sum((a - b) ** 2 for a, b in zip(x, c, strict=True)) for c in centers
            ]
            labels.append(dists.index(min(dists)))
        sums = [[0.0] * len(rows[0]) for _ in centers]
        counts = [0] * len(centers)
        for x, lab in zip(rows, labels, strict=True):
            counts[lab] += 1
            sums[lab] = [s + v for s, v in zip(sums[lab], x, strict=True)]
        centers = [[s / n for s in row] for row, n in zip(sums, counts, strict=True)]
        if labels == old:
            return it
        old = labels
    return 300


def timed(fn: Callable[[], int], repeats: int) -> tuple[float, int]:
    times, iters = [], 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        iters = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), iters


def main() -> None:
    X = np.loadtxt(DATA / "digits_train.csv", delimiter=",")
    start = np.loadtxt(DATA / "digits_start.csv", delimiter=",")
    with threadpool_limits(1):
        cases = {
            "plain Python": (lambda: plain_python_lloyd(X.tolist(), start.tolist()), 3),
            "NumPy (kmeans.py)": (lambda: lloyd(X, start).n_iter, 20),
            "scikit-learn": (
                lambda: int(
                    SklearnKMeans(10, init=start, n_init=1, algorithm="lloyd")
                    .fit(X)
                    .n_iter_
                ),
                20,
            ),
        }
        print(f"Lloyd on {len(X)} rows x {X.shape[1]} features, k=10, one thread")
        for name, (fn, reps) in cases.items():
            ms, iters = timed(fn, reps)
            print(
                f"{name:<18} {iters:>3} iterations  median {ms:9.2f} ms  {ms / iters:8.3f} ms/iter"
            )


if __name__ == "__main__":
    main()
