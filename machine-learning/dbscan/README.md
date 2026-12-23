# DBSCAN: density clustering and noise on two shapes

Companion code for [DBSCAN: Density-Based Clustering and Noise Detection](https://www.mycplus.com/computer-science/ai/dbscan-density-based-clustering-and-noise-detection/) on MYCPLUS. DBSCAN from scratch and scikit-learn, a core/border/noise hand check, a k-distance eps choice, and 10-seed comparisons of DBSCAN, k-means and HDBSCAN on 300-point moons and circles.

| File | What it is |
| --- | --- |
| `dbscan_lab.py` | DBSCAN from scratch, k-distance knee, dataset helpers and ARI summary |
| `hand_check.py` | Eight points on a line, eps 0.2 and min_samples 3: core, border and noise labels |
| `experiments.py` | k-distance curves, seed-0 and 10-seed DBSCAN/k-means/HDBSCAN results, min_samples and eps sensitivity, scatter data |
| `dbscan_in_use.py` | How often the knee works over 100 draws, uneven density with HDBSCAN and OPTICS, stray points, data without groups, extra columns, wine and digits, row order and new points (about a minute); `--timing` measures run times |
| `quick_start.py` | The two snippets from the article: choosing eps without labels, and labelling new points |
| `tests/` | 21 tests: 11 for `dbscan_in_use.py` and `quick_start.py`, and 10 for hand labels, scikit-learn agreement, knee eps, seed-0 and 10-seed results, sensitivity, eps collapse, HDBSCAN and baselines |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check and experiments; writes `results-windows.md` |
| `results/` | Captures from Windows 11 and Ubuntu 24.04.5 (`dbscan_in_use`, `quick_start` and `timing` on Ubuntu only), `ci-runner.txt`, `python-windows.txt`, `python-ubuntu.txt` and `results-windows.md` in the repo root |

## Data and protocol

`make_moons(n_samples=300, noise=0.05, random_state=seed)` and `make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=seed)` for seeds 0 to 9. The main run fixes `min_samples = 8` and `k = 8`; `k` counts the point itself, as DBSCAN does, so k = 8 is the distance to the seventh other point; eps is read from the k-distance knee on seed 0 (0.1401 moons, 0.1952 circles). Labels are used only to compute ARI, not to choose eps or min_samples. HDBSCAN uses `min_cluster_size = 20`, `min_samples = 8`, `copy = True`.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python dbscan_in_use.py
python quick_start.py
python -m unittest discover -s tests -v
```

On Windows, `.\run_all.ps1` runs the environment report, tests, lint and both scripts and writes `results-windows.md`. Set `$env:PYTHON` if the global `python` lacks the packages.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 21 tests pass.
- The JSON is checked against bounds: hand labels and roles, knee eps and ranks, seed-0 and 10-seed metrics, k=5 disclosure, sensitivity rows and HDBSCAN.
