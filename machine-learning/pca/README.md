# Principal component analysis: covariance, SVD and digits

Companion code for [Principal Component Analysis (PCA): Eigenvectors, Variance, and Python](https://www.mycplus.com/computer-science/ai/principal-component-analysis-pca-eigenvectors-variance-and-python/) on MYCPLUS. A hand check that matches the covariance eigen-decomposition against the SVD, then a PCA fit on 1,797 digits with explained variance, reconstruction error, component selection and eigenfaces.

| File | What it is |
| --- | --- |
| `pca.py` | Hand covariance/eigen/SVD check; digits covariance eigen-decomposition, SVD, scikit-learn PCA, EVR, MSE, threshold counts and eigenimages |
| `hand_check.py` | Four-point hand check: covariance, eigenvalues, SVD, EVR and one-component MSE |
| `experiments.py` | Digits measurements: total variance, EVR, MSE curve, covariance/SVD agreement and eigenimages |
| `pca_in_use.py` | Scaling on the wine data, accuracy against the number of components, error on new rows, denoising, one typing error, shuffled columns, and what the first component means (about 35 seconds) |
| `quick_start.py` | The two snippets from the article: PCA in NumPy, and PCA in a scikit-learn pipeline |
| `tests/` | 19 tests: 11 for the hand values, covariance/SVD equality, EVR, MSE identity, thresholds and eigenimages, and 8 for the studies in `pca_in_use.py` |
| `run_all.ps1` | Windows check: environment, tests, lint and both scripts; writes `results-windows.md` |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5, plus `python-windows.txt`, `python-ubuntu.txt` and `ci-runner.txt`. `pca_in_use` and `quick_start` were captured on Ubuntu only |

## Data and conventions

scikit-learn digits: 1,797 rows, 64 raw pixel features, 10 class labels unused here. Covariance uses the 1/n normalisation, so total variance is 1201.4787 and mean per-feature variance is 18.7731, matching the companion evaluation article. EVR and reconstruction MSE do not depend on the n/(n-1) choice.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python pca_in_use.py
python quick_start.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs the environment report, tests, lint and both scripts and writes `results-windows.md`. Set `$env:PYTHON` to a virtual environment interpreter if the global `python` lacks the packages.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 19 tests pass.
- The JSON is checked against bounds: hand covariance, eigenvalues, SVD relation, EVR and MSE; digits total variance, EVR, MSE, thresholds, covariance-versus-SVD agreement, leading alignment, near-zero component count and eigenimages.
