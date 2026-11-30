"""The two datasets every program shares, split the same way each time, and
the files the C++ companion reads."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
HERE = Path(__file__).resolve().parent


def digits_split() -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
    """1,797 handwritten digits (8x8 pixels, values 0 to 16): 1,347 train, 450 test."""
    d = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        d.data.astype(np.float64),
        d.target.astype(np.int64),
        test_size=0.25,
        random_state=42,
        stratify=d.target,
    )
    return X_train, X_test, y_train, y_test


def wine_split() -> tuple[FloatArray, FloatArray, IntArray, IntArray, list[str]]:
    """178 wines from three cultivars, 13 chemical features: 133 train, 45 test."""
    d = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        d.data.astype(np.float64),
        d.target.astype(np.int64),
        test_size=0.25,
        random_state=42,
        stratify=d.target,
    )
    return X_train, X_test, y_train, y_test, list(d.feature_names)


def write_cpp_inputs(directory: Path = HERE / "data") -> None:
    """Digits training rows and ten k-means++ starting centres (seed 7) as CSV."""
    from kmeans import kmeans_plusplus

    X_train, _, _, _ = digits_split()
    start = kmeans_plusplus(X_train, 10, np.random.default_rng(7))
    directory.mkdir(exist_ok=True)
    rows = "\n".join(",".join(str(int(v)) for v in r) for r in X_train)
    (directory / "digits_train.csv").write_text(rows + "\n", newline="\n")
    cents = "\n".join(",".join(repr(float(v)) for v in r) for r in start)
    (directory / "digits_start.csv").write_text(cents + "\n", newline="\n")


if __name__ == "__main__":
    write_cpp_inputs()
    print("wrote data/digits_train.csv and data/digits_start.csv")
