"""Six points, k=2: Lloyd's algorithm by hand, and the k-means++ odds for a
second centre."""

import numpy as np

from kmeans import lloyd, squared_distances

POINTS = np.array([[1, 1], [2, 1], [1, 2], [4, 3], [5, 4], [4, 4]], dtype=np.float64)
NAMES = "ABCDEF"


def fmt(c: np.ndarray) -> str:
    return "(" + ", ".join(f"{v:g}" for v in np.round(c, 3)) + ")"


def main() -> None:
    start = POINTS[[0, 1]].copy()  # a poor start: A and B, two neighbours
    print("start: c1 = A " + fmt(start[0]) + ", c2 = B " + fmt(start[1]))
    centers = start
    for step in range(1, 4):
        d2 = squared_distances(POINTS, centers)
        labels = d2.argmin(axis=1)
        inertia = d2[np.arange(6), labels].sum()
        groups = [
            "".join(NAMES[i] for i in range(6) if labels[i] == j) for j in range(2)
        ]
        centers = np.array([POINTS[labels == j].mean(axis=0) for j in range(2)])
        print(
            f"step {step}: c1 gets {groups[0]}, c2 gets {groups[1]}, "
            f"inertia {inertia:g}; new c1 {fmt(centers[0])}, c2 {fmt(centers[1])}"
        )
    fit = lloyd(POINTS, start)
    print(f"lloyd(): {fit.n_iter} iterations, final inertia {fit.inertia:.4g}")
    print()
    d2 = squared_distances(POINTS, POINTS[[0]])[:, 0]
    print("k-means++ after choosing A first: D(x)^2 and the chance of becoming c2")
    for name, d, p in zip(NAMES, d2, d2 / d2.sum(), strict=True):
        print(f"  {name}: {d:>4g}  {p:.3f}")
    far = d2[3:].sum() / d2.sum()
    print(f"  chance that c2 lands in the D, E, F group: {far:.3f}")


if __name__ == "__main__":
    main()
