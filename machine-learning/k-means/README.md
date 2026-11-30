# K-Means Clustering and K-Means++ in Python From Scratch

[![k-means](https://github.com/mycplus/python-examples/actions/workflows/k-means.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/k-means.yml)

Companion code for [K-Means Clustering and K-Means++: Algorithm, Python and C++](https://www.mycplus.com/computer-science/ai/k-means-clustering/) on MYCPLUS. The C++ version in [cpp-examples/machine-learning/k-means](https://github.com/mycplus/cpp-examples/tree/main/machine-learning/k-means) reads the same starting centres and must print the same report.

| File | What it is |
| --- | --- |
| `kmeans.py` | `KMeans`: Lloyd's algorithm, random and k-means++ seeding, `n_init` restarts, NumPy only |
| `data.py` | The digits and wine splits every program shares, and the two CSV files the C++ program reads |
| `worked_example.py` | Six points and two clusters by hand, and the k-means++ odds for a second centre |
| `sklearn_example.py` | The same clustering with a scikit-learn pipeline |
| `lloyd_report.py` | Lloyd's algorithm on the digits training rows from fixed starting centres; the C++ program prints the same report |
| `init_experiment.py` | Random against k-means++ seeding, 100 seeds each, on the digits data and on ten separated blobs (about 2 minutes) |
| `choose_k.py` | Inertia and silhouette for k = 2 to 8 on the wine data, and the cost of not scaling |
| `tie_check.py` | How often this code and scikit-learn disagree from the same start on integer data |
| `benchmark.py` | Time for one Lloyd run: plain Python, this NumPy code and scikit-learn, one thread |
| `mutations.py` | Re-applies 13 plausible bugs to a copy of the code and checks the tests catch each (about 1 minute) |
| `tests/` | `unittest` tests and the expected output of three programs |
| `results/` | Outputs captured for the article, plus the data behind its figures |

## Data

Both datasets ship with scikit-learn; nothing is downloaded.

- Digits: `load_digits`, 1,797 images of 8 by 8 pixels with values 0 to 16, the test portion of the UCI [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) data. Alpaydin and Kaynak (1998), [doi:10.24432/C50P49](https://doi.org/10.24432/C50P49), CC BY 4.0.
- Wine: `load_wine`, 178 wines from three cultivars, 13 chemical measurements. Aeberhard and Forina (1991), UCI [Wine](https://archive.ics.uci.edu/dataset/109/wine), [doi:10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J), CC BY 4.0.

Both are split 75/25, stratified, with `random_state=42`.

## Run and test

Python 3.13 or later.

```sh
python -m pip install -r requirements-dev.txt
python worked_example.py
python -m unittest discover -s tests -v
sh run_all.sh          # every check, and regenerates results/
```

On Windows, `.\run_all.ps1` runs the same checks and writes `results-windows.md`.

## What the build checks

- Runs on Python 3.13, 3.14 and 3.15, on Linux and Windows, with the pinned versions in `requirements.txt`.
- `ruff check`, `ruff format --check` and `mypy --strict` report nothing.
- 22 tests: the worked example, identical labels, centres, inertia and iteration count to scikit-learn from the same start, inertia that never rises, the converged fixed point, the stopping rule under a change of units, the empty-cluster rule (including a donor that must not be emptied), k-means++ sampling odds, restarts, determinism and input validation.
- `worked_example.py`, `lloyd_report.py` and `sklearn_example.py` print exactly the output shown in the article.
- `mutations.py` (Linux, Python 3.15): all 13 deliberate bugs make a test fail.

Not checked in CI: `benchmark.py`, whose timings depend on the machine, and the two experiments, which take a few minutes.
