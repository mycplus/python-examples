# t-SNE: perplexity, trustworthiness and what the map hides

Companion code for [t-SNE: Visualizing High-Dimensional Data](https://www.mycplus.com/computer-science/ai/t-sne-visualizing-high-dimensional-data/) on MYCPLUS. Hand perplexity, the shared SUP04 digits benchmark, perplexity 5 to 50 across seeds, label checks, distance distortion and cluster-size distortion.

| File | What it is |
| --- | --- |
| `tsne_lab.py` | SUP04 t-SNE fit, trustworthiness and continuity, 1-NN and 5-NN accuracy, silhouette, class geometry and distance helpers |
| `hand_check.py` | Three neighbours at distances 1, 1 and 3: Gaussian weights, entropy and perplexity for sigma 0.5, 1.0 and 2.0 |
| `experiments.py` | Seed-0 and PCA2 metrics, perplexity grid over three seeds, 10 PCA-init seeds, random init, distance ranks, class areas and the synthetic 10D control |
| `read_a_map.py` | What a map shows and hides: group width, group size, gaps, islands in a cloud without groups, random starts, early stopping, scaling, k-means on the map (about 5 minutes) |
| `quick_start.py` | The snippet from the article: digits at three perplexities, saved as a picture |
| `tests/` | 17 tests for the hand rows, protocol, SUP04 agreement, label metrics, perplexity rows, seeds, geometry, distances, synthetic sizes and a live fit |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5, `python-windows.txt`, `python-ubuntu.txt` |

## Data and protocol

`load_digits`: 1,797 rows, 64 pixel features, 10 classes (counts 174 to 183). The fit is `TSNE(n_components=2, random_state=0, init="pca", learning_rate="auto", perplexity=30, method="barnes_hut")`, the SUP04 configuration. Labels are never used to fit; they are used for the map colours, nearest-neighbour accuracy and silhouette. Trustworthiness and continuity are `sklearn.manifold.trustworthiness` at k = 10. The synthetic control is three 10D Gaussians with 300, 120 and 50 points and spreads 3.06, 3.08 and 6.14; it uses the same t-SNE settings.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python read_a_map.py
python quick_start.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check and experiments and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` lacks the packages.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5, scikit-learn 1.9.1 and SciPy.
- `ruff check` is clean.
- The 17 tests pass.
- The JSON is checked against bounds: hand rows, protocol, SUP04 trust and continuity, label metrics, all seven perplexity rows, seed stability, random init, geometry, distance ranks and the synthetic areas.
