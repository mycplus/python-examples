# Evaluation metrics

Companion code for [Machine Learning Evaluation Metrics](https://www.mycplus.com/computer-science/ai/evaluation-metrics/) on MYCPLUS. Nine classification metrics on an imbalanced test set, a threshold sweep with a cost ratio, probability metrics, MAE against RMSE on an outlier regression, and a repeated-split study of which model and threshold each metric selects.

| File | What it is |
| --- | --- |
| `metrics_lab.py` | The imbalanced classification data, the outlier regression, diabetes, and the models |
| `hand_check.py` | One confusion matrix and one four-point regression worked by hand |
| `experiments.py` | The classification table, threshold grid, best F1 and cost, probability metrics and the two regression tables |
| `selection.py` | Over 50 seeded 60/20/20 splits: the model each metric picks on validation, thresholds picked on validation and from the cost ratio, and probability baselines; then the MAE/RMSE flip over 100 redraws |
| `tests/` | 14 tests for the hand arithmetic, the classification metrics, the threshold and cost choices, the selection helpers and the MAE/RMSE flip |
| `results/` | Ubuntu 24.04.5 run of the current scripts (`*-ubuntu.*`), an earlier Windows 11 run made before `selection.py` and the prevalence baseline (`experiments.txt`, `hand.txt`, `*-windows.json`), and the CI runs (`ci-runner.txt`) |

## Data

A synthetic imbalanced classification set (`make_classification`, 4,000 rows, 10 features, 219 positives or 5.5 percent, split 2,800/1,200) with 66 test positives; a controlled regression with 600 rows and 30 shifted rows; and scikit-learn's diabetes set.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python selection.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 14 tests pass.
- The JSON is checked against bounds: the majority baseline and logistic metrics, the best F1 and cost thresholds, the cost at 0.5, the outlier MAE/RMSE flip, the OLS diabetes values and ranking, the model each metric selects, the validation and formula thresholds against 0.5, and the share of redraws where MAE and RMSE disagree.
