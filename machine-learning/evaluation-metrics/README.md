# Evaluation metrics

Companion code for [Machine Learning Evaluation Metrics](https://www.mycplus.com/computer-science/ai/evaluation-metrics/) on MYCPLUS. Nine classification metrics on an imbalanced test set, a threshold sweep with a cost ratio, probability metrics, and MAE against RMSE on an outlier regression.

| File | What it is |
| --- | --- |
| `metrics_lab.py` | The imbalanced classification data, the outlier regression, diabetes, and the models |
| `hand_check.py` | One confusion matrix and one four-point regression worked by hand |
| `experiments.py` | The classification table, threshold grid, best F1 and cost, probability metrics and the two regression tables |
| `tests/` | 10 tests for the hand arithmetic, the classification metrics, the threshold and cost choices and the MAE/RMSE flip |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

A synthetic imbalanced classification set (`make_classification`, 4,000 rows, 10 features, 5 percent positives, split 2,800/1,200) with 66 test positives; a controlled regression with 600 rows and 30 shifted rows; and scikit-learn's diabetes set.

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
- The 10 tests pass.
- The JSON is checked against bounds: the majority baseline and logistic metrics, the best F1 and cost thresholds, the cost at 0.5, the outlier MAE/RMSE flip, and the OLS diabetes values and ranking.
