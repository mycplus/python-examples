# Gradient Boosting

Companion code for [Gradient Boosting](https://www.mycplus.com/computer-science/ai/gradient-boosting/) on MYCPLUS. Residual fitting worked by hand, a diabetes regression experiment with tree-count and learning-rate curves, and a breast-cancer classification comparison where boosting loses.

| File | What it is |
| --- | --- |
| `boosting.py` | The tiny residual dataset and the diabetes and breast-cancer splits |
| `hand_check.py` | The init, residuals, first leaf means and additive reconstruction against `staged_predict` |
| `experiments.py` | Diabetes baselines, tree-count and learning-rate sweeps, and breast-cancer classification with AdaBoost and forest baselines |
| `tests/` | 9 tests for the init, residuals, leaf means, reconstruction, splits and boosting beating a single tree |
| `results/` | Ubuntu 24.04.5 run of the current script (`*-ubuntu.*`, `python-ubuntu.txt`), an earlier Windows 11 run without the mean baseline (`experiments.txt`, `hand.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Data

scikit-learn's diabetes regression set (442 patients, 10 features, 309/133 split) and breast-cancer classification set (569 samples, 30 features, stratified 398/171 split), plus an eight-point tiny regression.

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
- The 9 tests pass.
- The JSON is checked against bounds: the tiny init is 6.75, the reconstruction matches to 1e-12, boosting at 50 trees beats the single tree and the forest, 400 trees are worse than 50, the best rate falls as the budget grows, and on breast cancer AdaBoost and the forest both beat the best gradient-boosting score.
