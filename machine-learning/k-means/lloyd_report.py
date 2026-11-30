"""Lloyd's algorithm on the digits training rows from ten fixed starting
centres. The C++ program kmeans_digits prints the same report from the same
two files, and both are checked against tests/expected/lloyd_report.txt."""

from pathlib import Path

import numpy as np

from kmeans import lloyd

DATA = Path(__file__).resolve().parent / "data"


def main() -> None:
    X = np.loadtxt(DATA / "digits_train.csv", delimiter=",")
    start = np.loadtxt(DATA / "digits_start.csv", delimiter=",")
    r = lloyd(X, start)
    print(f"rows {len(X)}, features {X.shape[1]}, k {len(start)}")
    print(f"iterations {r.n_iter}")
    print(f"inertia {r.inertia:.4f}")
    sizes = np.bincount(r.labels, minlength=len(start))
    print("cluster sizes " + " ".join(str(s) for s in sizes))
    print("first 40 labels " + "".join(str(v) for v in r.labels[:40]))
    print("centre 0, first 8 pixels " + " ".join(f"{v:.4f}" for v in r.centers[0, :8]))


if __name__ == "__main__":
    main()
