# XGBoost

Companion code for [XGBoost](https://www.mycplus.com/computer-science/ai/xgboost/) on MYCPLUS. The additive prediction checked by hand, a diabetes regression comparison with scikit-learn boosting and a forest, depth and tree-count sweeps, early stopping on a small split, and a breast-cancer comparison.

| File | What it is |
| --- | --- |
| `data.py` | The tiny additive dataset and the diabetes and breast-cancer splits |
| `hand_check.py` | Base score, leaf values from the tree dump, the manual sum, contributions and margins |
| `experiments.py` | Baselines, tree-count and depth sweeps, early stopping and the breast-cancer comparison |
| `tests/` | 10 tests for the additive identity, dataset shapes, tree-count and depth behaviour and the breast-cancer ranking |
| `results/` | Ubuntu 24.04.5 run of the current scripts (`*-ubuntu.*`, `python-ubuntu.txt`), an earlier Windows 11 run made before the lambda, baseline and early-stopping additions (`experiments.txt`, `hand.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Data

scikit-learn's diabetes regression set (309/133 split), breast-cancer classification set (stratified 398/171 split), and an eight-point tiny regression.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5, scikit-learn 1.9.1, XGBoost 3.4.1 and pandas 3.1.2.
- `ruff check` is clean.
- The 10 tests pass.
- The JSON is checked against bounds: the manual leaf sum and the contributions match the margin within 1e-5, 50 trees beat 400 and the single tree, depth 1 beats depth 3 at 200 trees, XGBoost ties the forest and beats scikit-learn boosting on breast cancer while AdaBoost beats it.
