# Regression metrics: MAE, MSE, RMSE and R-squared

Companion code for [Regression Metrics: MAE, MSE, RMSE and R-Squared Explained](https://www.mycplus.com/computer-science/ai/regression-metrics-mae-mse-rmse-and-r-squared/) on MYCPLUS. A hand calculation on four targets, mean and median baselines, one outlier moved through all four metrics, the same errors against targets of different variance, and adjusted R-squared with noise features on a train/test split.

| File | What it is |
| --- | --- |
| `regression_lab.py` | The four metrics, OLS, the delivery dataset, the target-scale pairs and the 80/40 noise-feature dataset |
| `hand_check.py` | The four-target hand table: good predictions, mean baseline and bad predictions |
| `experiments.py` | The delivery baselines, the 0/20/40/60 outlier rows, the target-scale table and the adjusted-R-squared table |
| `metric_studies.py` | Adjusted R-squared over 2,000 datasets, one model on three ranges, mean against median models, best constants under MSE, MAE and MAPE, spread of a score by test size, scikit-learn traps |
| `tests/` | 18 tests for the hand arithmetic, baselines, outlier progression, R-squared scaling, adjusted R-squared, ranking identities and the studies |
| `results/` | Captured output and JSON, with the CI run in `ci-runner.txt` |

## Data

Three synthetic, fixed-seed sets: 200 delivery rows (150 train, 50 test), a 100-row target-scale pair, and 120 rows (80 train, 40 test) with two real and up to twenty noise features. No external dataset is used. The noise-feature seed in `regression_lab.py` was picked because every curve moves one way; `metric_studies.py` shows what happens on 2,000 seeds.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python metric_studies.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 18 tests pass.
- The JSON is checked against bounds: the hand table, the delivery fit and four constants, the clean metrics, the four outlier rows and deltas, the outlier constants, the target-scale R² values, the adjusted-R² table and the RMSE/R² ranking.
