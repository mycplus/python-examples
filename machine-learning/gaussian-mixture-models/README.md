# Gaussian mixtures: EM, soft clustering and BIC

Companion code for [Gaussian Mixture Models (GMM): Probabilistic Clustering with EM](https://www.mycplus.com/computer-science/ai/gaussian-mixture-models-gmm-probabilistic-clustering-with-em/) on MYCPLUS. One EM step by hand, BIC over k = 1 to 6, soft and hard assignment against k-means, covariance shapes and 10-seed stability.

| File | What it is |
| --- | --- |
| `gmm_lab.py` | Blob sets, full-covariance Gaussian mixtures, BIC tables, parameter count and assignment statistics |
| `hand_check.py` | One EM step for two one-dimensional Gaussians on points 0, 1, 2 and 5 |
| `experiments.py` | BIC tables, soft/hard/k-means comparison, component parameters, 10-seed BIC and k-means summaries, scatter data |
| `quick_start.py` | The iris example from the article: BIC for four covariance types, then groups and probabilities |
| `shapes_and_certainty.py` | Six kinds of data with 20 draws each, starting points, whether the probabilities can be trusted, three real tables, repeated rows and timing. About 90 seconds |
| `tests/` | 18 tests: the EM step, BIC, assignments, covariances, seeds, starting points and live fits |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, `python-windows.txt`, `python-ubuntu.txt` |

## Data and protocol

Two 300-point, 2D sets with 100 points per class. SUP03 blobs: `make_blobs(n_samples=300, centers=[[-6, 0], [0, 0], [6, 0]], cluster_std=0.8, random_state=0)`. Variable-variance blobs: `make_blobs(n_samples=300, centers=[[-3, 0], [0, 0], [3, 0]], cluster_std=[0.5, 1.2, 0.5], random_state=0)`. `GaussianMixture(n_components=k, covariance_type="full", random_state=seed, n_init=5)` for k = 1 to 6. K-means uses k = 3, n_init = 10. Labels are used only for ARI and colour. Soft uncertainty is maximum responsibility below 0.9.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python quick_start.py
python shapes_and_certainty.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check and experiments and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` lacks the packages.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5, scikit-learn 1.9.1 and SciPy.
- `ruff check` is clean.
- The 18 tests pass.
- The JSON is checked against bounds: hand EM, BIC tables, soft/hard/k-means statistics, covariance parameters, 10-seed BIC choices and the BIC identity.
