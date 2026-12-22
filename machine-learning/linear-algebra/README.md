# Linear algebra for machine learning

Companion code for [Linear Algebra for Machine Learning](https://www.mycplus.com/computer-science/ai/linear-algebra/) on MYCPLUS. Cosine similarity on raw and standardised features, least squares by the normal equations, collinearity, which solver survives poor conditioning, and the SVD spectrum with low-rank reconstruction.

| File | What it is |
| --- | --- |
| `linalg_lab.py` | Data loaders, cosine helper, normal-equation solver and duplicate-column helper |
| `hand_check.py` | One projection, one 2-by-2 matrix product and one three-point least-squares fit |
| `experiments.py` | Cosine rankings, normal equations against scikit-learn, the duplicate and near-duplicate tables, and the SVD/PCA measurements |
| `solvers.py` | Nearest neighbours over every row, normal equations and `lstsq` against an exact rational solution over 20 noise draws per level, and 500 bootstrap refits with and without ridge |
| `tests/` | 17 tests for the hand arithmetic, cosine, least squares, conditioning, the exact solver, ridge, the SVD and storage |
| `results/` | Ubuntu 24.04.5 run of the current scripts (`*-ubuntu.*`), an earlier Windows 11 run made before `solvers.py` (`experiments.txt`, `hand.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Data

scikit-learn's breast-cancer set (569 rows, 30 features) standardised per feature, and the diabetes regression set (442 rows, 10 features) with an intercept.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python solvers.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 17 tests pass.
- The JSON is checked against bounds: the cosine shifts, normal-equation agreement and condition numbers, the duplicate rank and split, the near-duplicate coefficient instability (magnitude and opposite signs, not an exact platform-dependent value), the SVD variance and reconstruction errors, the storage figures, the neighbour agreement, the error of each solver and the bootstrap spread.
