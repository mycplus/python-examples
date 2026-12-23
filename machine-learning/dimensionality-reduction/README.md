# Dimensionality reduction evaluation: explained variance, reconstruction, trustworthiness

Companion code for [Evaluating Dimensionality Reduction: Explained Variance, Reconstruction and Trustworthiness](https://www.mycplus.com/computer-science/ai/evaluating-dimensionality-reduction-explained-variance-and-trustworthiness/) on MYCPLUS. Explained variance and reconstruction error for PCA, and trustworthiness and continuity for PCA, t-SNE, Isomap and random baselines, measured on 8x8 digits.

| File | What it is |
| --- | --- |
| `embedding_metrics.py` | Trustworthiness and continuity from distance matrices, with a stable sort and excess-rank penalty |
| `hand_check.py` | Four-point explained-variance and reconstruction example, and the six-point trustworthiness example |
| `experiments.py` | Digits PCA variance and reconstruction, PCA and t-SNE and Isomap embeddings, 20-seed random baselines and the k = 1 to 100 curves |
| `judge_a_map.py` | Neighbours kept, agreement of distances, label accuracy, moved islands, seeds, perplexity, pure noise, k and number of rows (about two minutes) |
| `quick_start.py` | The snippet from the article: a short report on any map |
| `tests/` | 21 tests: 9 for `judge_a_map.py`, and 12 for the hand examples, trustworthiness identities and cross-checks, PCA rows, Isomap, t-SNE, baselines and the k curve |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 (`judge_a_map` and `quick_start` on Ubuntu only), and `ci-runner.txt` |

## Data

The scikit-learn digits set: 1,797 rows, 64 pixel features, 10 classes. No external data is downloaded.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python judge_a_map.py
python quick_start.py
python -m unittest discover -s tests -v
```

The test suite takes about 45 seconds because it recomputes trustworthiness on the full digits set several times and runs t-SNE once.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 21 tests pass.
- The JSON is checked against bounds: the hand values, the digits variance, the PCA rows, the t-SNE seeds, Isomap, the two random baselines, the k rows and the scatter arrays.
