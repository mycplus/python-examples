# Hierarchical clustering: linkage choice and dendrogram cuts

Companion code for [Hierarchical Clustering: Agglomerative and Divisive Methods](https://www.mycplus.com/computer-science/ai/hierarchical-clustering-agglomerative-and-divisive-methods/) on MYCPLUS. Hand merges on five points, four linkage rules on the SUP03 moons and circles, a 300-leaf dendrogram cut, cophenetic correlation and 10-seed stability.

| File | What it is |
| --- | --- |
| `hier_lab.py` | SUP03 shape data, linkage, k = 2 cut, cut heights, silhouette, cophenetic correlation and the scikit-learn cross-check |
| `hand_check.py` | Five points at 0, 1, 2, 4 and 7: merge heights, k = 2 clusters and cut heights for single, complete, average and Ward |
| `experiments.py` | Seed-0 linkage table, cut table, 10-seed ARI and cophenetic summaries, k-means baselines and scatter data |
| `tree_in_use.py` | Linkages on six kinds of data, row order and ties, where to cut, digits, wine, repeated columns, 50,000 rows in two steps, timing (about 40 seconds) |
| `quick_start.py` | The snippet from the article: a tree of 178 wines, a picture and a cut |
| `tests/` | 19 tests for hand merges, protocol and SUP03 match, linkage rows, cuts, seed summaries, scikit-learn agreement and a live fit |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, `python-windows.txt`, `python-ubuntu.txt` |

## Data and protocol

`make_moons(n_samples=300, noise=0.05, random_state=seed)` and `make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=seed)` for seeds 0 to 9. Euclidean distance, k = 2, SciPy `linkage` (`single`, `complete`, `average`, `ward`) and `fcluster`. Cut heights use the midpoint between the second-last and root merges. Labels are used only for ARI, silhouette and the scatter; they never enter the fit. The single-linkage rows match SUP03 exactly.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python tree_in_use.py
python quick_start.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check and experiments and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` lacks the packages.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5, scikit-learn 1.9.1 and SciPy.
- `ruff check` is clean.
- The 19 tests pass.
- The JSON is checked against bounds: hand merges and cuts, protocol, SUP03 agreement, all eight shape and linkage rows, cut heights, 10-seed summaries and scikit-learn agreement.
