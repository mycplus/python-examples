# Types of Machine Learning

[![types-of-machine-learning](https://github.com/mycplus/python-examples/actions/workflows/types-of-machine-learning.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/types-of-machine-learning.yml)

Companion code for [Types of Machine Learning: Supervised, Unsupervised and Reinforcement Learning](https://www.mycplus.com/computer-science/ai/types-of-machine-learning/) on MYCPLUS. One dataset, one held-out set, and a label budget that falls from 112 rows to 5, so the three paradigms are compared under the same conditions instead of being described.

| File | What it is |
| --- | --- |
| `label_budget.py` | 30 split seeds, eight label budgets from 5 to 112, a shared labelled subset for the supervised and semi-supervised runs, `LabelSpreading` on the unlabelled remainder, and k-means scored with ARI on the held-out rows |
| `reinforcement.py` | Tabular Q-learning on a 4×4 gridworld with two holes, 10 seeds, reporting steps to the goal |
| `tests/` | 18 `unittest` tests and the expected output of both programs |
| `results/` | The JSON and text captures behind the article's table, figure and hero, for Windows and Ubuntu |

## Data

Iris ships with scikit-learn as `load_iris` (150 rows, 4 features, 3 balanced classes); distributed inside scikit-learn under its BSD-3-Clause licence. Nothing is downloaded. The gridworld is defined in `reinforcement.py`: 4×4, goal at (3, 3), holes at (1, 1) and (2, 2), reward 1.0 for the goal, −1.0 for a hole and −0.01 per step.

## Method, in one paragraph

Each of 30 seeds makes one stratified 112/38 split. For each label budget, a stratified subset is drawn **only from the 112 training rows** and shared by the supervised and semi-supervised models; the 38 held-out rows are used only by `predict` and `score`. Supervised learning fits logistic regression on the subset. Semi-supervised learning fits `LabelSpreading(kernel="rbf")` on all 112 rows with the subset labelled and the rest marked −1. Unsupervised learning fits k-means on the 112 rows with no labels anywhere in the call, assigns the held-out rows to the nearest centre and scores them with the adjusted Rand index afterwards. Accuracy and ARI are reported separately and are never treated as the same scale.

## Run and test

Python 3.13 or later.

```sh
python -m pip install -r requirements-dev.txt
python label_budget.py
python reinforcement.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.13, 3.14 and 3.15, on Linux and Windows, with the pinned versions in `requirements.txt`.
- `ruff check` is clean.
- The 18 tests pass, including the two guarantees the article relies on: the labelled subset is drawn only from training rows and shared by both supervised methods, and k-means never receives a label (the test permutes them and the clusters are unchanged).
- Both programs print exactly the output committed in `tests/expected/`.
