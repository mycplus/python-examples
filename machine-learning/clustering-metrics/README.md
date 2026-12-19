# Clustering metrics: silhouette, Davies-Bouldin, ARI and NMI

Companion code for [Clustering Metrics: Silhouette Score, Davies-Bouldin Index, ARI and NMI Explained](https://www.mycplus.com/computer-science/ai/clustering-metrics-silhouette-score-davies-bouldin-index-ari-and-nmi/) on MYCPLUS. All four metrics are implemented from scratch in NumPy and cross-checked against scikit-learn, then measured on a hand table, three blobs, two moons, two circles, the digits data and random labels.

| File | What it is |
| --- | --- |
| `cluster_metrics.py` | Silhouette, Davies-Bouldin, adjusted Rand index and arithmetic-normalised NMI, plus the contingency table and pairwise distances |
| `hand_check.py` | Four points, three partitions and all four metrics, with a scikit-learn cross-check |
| `experiments.py` | The three-blob k sweep, moons and circles with KMeans, spectral and single-linkage clustering, the digits k sweep and the random-label chance table |
| `tests/` | 11 tests for the hand table, identities, permutation invariance, singleton handling, blobs, moons, circles, a digits row and chance |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Synthetic three-blob, two-moon and two-circle data, the scikit-learn digits set (1797 rows, 64 features, 10 classes), and 100-row two-blob data for the random-label chance experiment. Seeds and KMeans/spectral settings are fixed.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 11 tests pass.
- The JSON is checked against bounds: the hand table, the blobs k = 2 to 6 rows, the moons and circles rows, the digits best k per metric, the random-label means and the moon scatter data.
