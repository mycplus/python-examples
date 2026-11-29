"""A broadcasting mistake that runs, returns an array, and is wrong.

The intended operation is to centre each feature by subtracting the column
mean. The buggy version subtracts each row's mean with keepdims, which
broadcasts without error and returns an array of the same shape. The output
shows that nothing crashes, that the row means become zero instead of the
column means, and that nearest-neighbour answers change.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris

REFERENCE_ROWS = 120


def centre_by_column(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = reference.mean(axis=0, keepdims=True)
    return reference - mean, other - mean


def centre_by_row_mistake(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (
        reference - reference.mean(axis=1, keepdims=True),
        other - other.mean(axis=1, keepdims=True),
    )


def nearest(reference: np.ndarray, queries: np.ndarray) -> np.ndarray:
    distances = ((queries[:, None, :] - reference[None, :, :]) ** 2).sum(axis=-1)
    return np.argsort(distances, axis=1)[:, 0]


def main() -> None:
    features, _ = load_iris(return_X_y=True)
    reference, queries = features[:REFERENCE_ROWS], features[REFERENCE_ROWS:]

    correct_reference, correct_queries = centre_by_column(reference, queries)
    buggy_reference, buggy_queries = centre_by_row_mistake(reference, queries)

    print(f"input          reference {reference.shape}, queries {queries.shape}, "
          f"dtype {features.dtype}")
    print(f"correct        column means {np.abs(correct_reference.mean(axis=0)).max():.2e} max, "
          f"row means {np.abs(correct_reference.mean(axis=1)).max():.2e} max")
    print(f"buggy          column means {np.abs(buggy_reference.mean(axis=0)).max():.2e} max, "
          f"row means {np.abs(buggy_reference.mean(axis=1)).max():.2e} max")
    print(f"same shape     {correct_reference.shape == buggy_reference.shape}")
    print(f"same values    {np.allclose(correct_reference, buggy_reference)}")

    correct_neighbours = nearest(correct_reference, correct_queries)
    buggy_neighbours = nearest(buggy_reference, buggy_queries)
    disagreements = int((correct_neighbours != buggy_neighbours).sum())
    print()
    print(f"nearest neighbour of {len(queries)} unseen points")
    print(f"matches        {len(queries) - disagreements} of {len(queries)}")
    print(f"differ         {disagreements} of {len(queries)}")


if __name__ == "__main__":
    main()
