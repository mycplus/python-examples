# Data Leakage

Companion code for [Features, Labels and Data Leakage in Machine Learning](https://www.mycplus.com/computer-science/ai/features-labels-data-leakage/) on MYCPLUS. Four leaks, each measured against the honest version of the same split, over 20 paired seeds.

| File | What it is |
| --- | --- |
| `leakage.py` | Target leakage (a post-outcome field), group leakage (repeated subjects), temporal leakage (a random split of a drifting series) and selection leakage (correlation screening on the full table) |
| `experiment.py` | Runs each experiment over 20 seeds, prints the paired summary and writes `results/leakage.json` |
| `tests/` | 12 tests for the direction of each gap, zero subject overlap in the group split, near-chance honest selection, bounded scores and reproducibility |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Breast cancer ships with scikit-learn; the leaky `follow_up` column is constructed. The group, temporal and selection datasets are synthetic with fixed seeds, because a controlled leak needs a known truth.

## Run

```sh
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the pinned versions.
- `ruff check` is clean.
- The 12 tests pass.
- `experiment.py` prints the committed summary exactly, so the article's five numbers cannot drift.
