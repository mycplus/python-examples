# Isolation forest: path lengths, anomaly scores and the missed gap

Companion code for [Isolation Forest: Detecting Anomalies with Randomized Trees](https://www.mycplus.com/computer-science/ai/isolation-forest-detecting-anomalies-with-randomized-trees/) on MYCPLUS. A hand path-length tree, the shared SUP05 synthetic benchmark, 300-tree scores, per-type recall, contamination, tree-count and seed stability.

| File | What it is |
| --- | --- |
| `iso_lab.py` | The exact SUP05 data generator, c(n), raw path depths, scikit-learn's leaf-adjusted depth and the score identity |
| `hand_check.py` | Six points, one hand-built isolation tree, path lengths and scores with c(6) = 2.9 |
| `experiments.py` | Seed-0 ranking, threshold and contamination, path lengths by type, ten-seed and tree-count tables, scatter data |
| `forest_in_use.py` | Exact expected depths, the default threshold, empty corners, far points, a hidden clump, tumour and digit data, agreement between seeds, scaling, timing (about 90 seconds) |
| `quick_start.py` | The snippet from the article: rank a table and review the top rows |
| `tests/` | 18 tests for the hand check, protocol, SUP05 agreement, contamination, path lengths, per-type recall, seeds, trees and score identity |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, `python-windows.txt`, `python-ubuntu.txt` |

## Data and protocol

The same generator as SUP05: 5,000 normal training rows from two clusters at (-2, 0) and (2, 0) with SD 0.8; 3,030 test rows with 3,000 normal and 30 anomalies (10 shifted at (0, 6), 10 gap at (0, 0), 10 cluster at (0, -4)); prevalence 0.0099. The forest is `IsolationForest(n_estimators=300, random_state=0)` fitted on the normals; `max_samples_` is 256. Labels are used only for ROC, average precision and per-type recall.

Path length is the raw edge count from `tree_.decision_path(X)` (nodes minus one). scikit-learn 1.9.1's score applies a leaf-size adjustment; the code measures the effective depth and checks `2 ** (-effective / c(256))` against `-score_samples`. The hand check uses the exact harmonic c(6) = 2.9 and the original score formula.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python forest_in_use.py
python quick_start.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check and experiments and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` lacks the packages.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 18 tests pass.
- The JSON is checked against bounds: hand depths and scores, protocol, SUP05 agreement, contamination, path lengths by type, per-type recall, ten-seed and tree-count rows and the score identity.
