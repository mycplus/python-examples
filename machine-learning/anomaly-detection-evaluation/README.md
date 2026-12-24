# Anomaly detection evaluation with imbalanced data

Companion code for [Evaluating Anomaly Detection Models with Imbalanced Data](https://www.mycplus.com/computer-science/ai/evaluating-anomaly-detection-models-with-imbalanced-data/) on MYCPLUS. Five unsupervised anomaly scores on a controlled 2D benchmark with 30 anomalies in 3,030 test rows, scored by ROC-AUC, average precision, precision@k, recall@k, a top-k alert budget, a 99th-percentile threshold, per-type recall and prevalence sensitivity.

| File | What it is |
| --- | --- |
| `anomaly_lab.py` | Data generator with shifted, gap and cluster anomalies; five detectors; confusion, F1 and precision/recall at k |
| `hand_check.py` | Majority, top-30 budget and 99th-percentile threshold arithmetic on 30 anomalies and 3,000 normal rows |
| `experiments.py` | Rankings and top-k metrics, per-type recall, threshold table, prevalence table, ROC/PR curves and scatter points |
| `trust_the_number.py` | Precision at other anomaly shares, two detectors that ROC-AUC and average precision rank differently, sample size, thresholds from training rows, partial labels, point adjustment in time series (about 40 seconds) |
| `quick_start.py` | The report function from the article, on tumour data |
| `tests/` | 17 tests for the hand arithmetic, helpers, rankings, types, top-100 gap recall, thresholds and prevalence |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

The benchmark is synthetic and generated in NumPy: two normal Gaussian clusters at (-2, 0) and (2, 0), SD 0.8; 5,000 normal training rows; 3,030 test rows with 30 anomalies (0.0099 prevalence): 10 shifted at (0, 6), 10 gap at (0, 0), 10 cluster at (0, -4). No external data is downloaded.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python trust_the_number.py
python quick_start.py
python -m unittest discover -s tests -v
```

The test suite runs in a few seconds.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 17 tests pass.
- The JSON is checked against bounds: hand counts, benchmark shape, ranking rows, per-type top-30 counts, zero gap recall at the top 100, the threshold table and the prevalence table.
