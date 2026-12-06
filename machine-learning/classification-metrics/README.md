# Classification Metrics

Companion code for [Classification Metrics Explained](https://www.mycplus.com/computer-science/ai/classification-metrics/) on MYCPLUS. Every metric is computed from the four confusion-matrix counts by hand, then checked against scikit-learn, on breast cancer, a synthetic rare event and iris.

| File | What it is |
| --- | --- |
| `metrics.py` | Confusion counts, accuracy, precision, recall, specificity, F1, balanced accuracy, MCC, ROC points and AUC, precision-recall points and average precision, macro, micro and weighted averaging |
| `experiment.py` | Three datasets: 143 held-out breast cancer rows, 6,000 rare-event rows at 1.90 percent prevalence, 38 iris rows; writes `results/metrics.json` and the threshold table |
| `tests/` | 18 tests for the hand arithmetic, zero-division conventions, tie handling, the prevalence baseline, the multiclass averages and input validation |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Breast cancer and iris ship with scikit-learn. The rare-event data is synthetic and generated in `experiment.py` with a fixed seed: 20,000 rows, two overlapping Gaussian features, 2 percent positives. It exists to make prevalence controllable and is not a real fraud or medical dataset.

## Run

```sh
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the pinned versions.
- `ruff check` is clean.
- The 18 tests pass.
- `experiment.py` prints the committed summary exactly, so the article's numbers cannot drift.
- The JSON contains the counts, thresholds and sensitivity results the figures read.
