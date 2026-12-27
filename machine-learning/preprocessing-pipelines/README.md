# Data preprocessing pipelines: scaling, encoding and missing values

Companion code for [Data Preprocessing Pipelines: Scaling, Encoding, and Missing Values](https://www.mycplus.com/computer-science/ai/data-preprocessing-pipelines-scaling-encoding-and-missing-values/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `preprocess_lab.py` | Mixed breast-cancer table, 10% deterministic missing cells, six pipeline variants, KNN, 50-fold repeated CV, holdout and unseen-category probe |
| `tests/test_preprocessing.py` | 10 tests for table shape, split, feature counts, unknown encoding, hand values, holdout and CV shape |
| `quick_start.py` | The pipeline from the article: gaps, scaling, one-hot, training, saving and one new customer |
| `what_matters.py` | A generated customer table: scaling, missing income and city encoding for five models, two leaks, a scaler fitted again on new data, and flags that get scaled. About three minutes |
| `tests/test_what_matters.py` | 7 tests for the study and the quick start |
| `hand_check.py` | Tiny median/mean imputation, scaling and one-hot values |
| `summarize_results.py` | Compares Windows and Ubuntu captures and writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment and summary |
| `results/` | Preprocessing, hand, tests, summary and Python versions for Windows and Ubuntu |

## Reproduce

```sh
python quick_start.py
python what_matters.py
python preprocess_lab.py --out results/preprocessing.json
python hand_check.py
python -m pytest -q
```

`preprocess_lab.py` takes about 10 seconds. It uses scikit-learn 1.9.0, pandas 3.0.0, NumPy 2.4.2 and pytest 9.0.2. The data is `load_breast_cancer`, 569 rows and 30 numeric features, with two fixed-cutoff bands and 456 injected missing cells. The split is the same 341/114/114 as F05. On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check, experiment and summary; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

Full pipeline: 30 numeric + 6 missing indicators + 6 one-hot = 42 features; KNN with 7 neighbours; 50 repeated-CV folds. Mean AUC 0.9897 (SD 0.0111), accuracy 0.9542 (SD 0.0248). No scaling: AUC 0.9521, accuracy 0.9349; full wins AUC in 49 of 50 folds. Mean imputation 0.9898 AUC; ordinal 0.9899 AUC and 38 features; no indicators 0.9888 AUC, 0.9610 accuracy; no categorical 0.9893 AUC, 0.9472 accuracy. Holdout test: accuracy 0.9561, AUC 0.9887, majority 0.6228. Unseen category: ValueError by default, zeros and a prediction with `handle_unknown="ignore"`. Windows and Ubuntu captures are identical in every section.

## Which step matters for which model

ROC AUC on 5,000 new customers, average of 20 training sets of 1,000 rows (`results/what-matters-ubuntu.json`).

| Model | Scaled | Not scaled | Median only | City numbered | City with target encoding |
| --- | --- | --- | --- | --- | --- |
| K-nearest neighbours | 0.751 | 0.643 | 0.744 | 0.736 | 0.767 |
| Support vector machine | 0.766 | 0.561 | 0.745 | 0.723 | 0.759 |
| Logistic regression | 0.794 | 0.794 | 0.774 | 0.757 | 0.791 |
| Random forest | 0.776 | 0.776 | 0.774 | 0.748 | 0.766 |
| Gradient boosting | 0.743 | 0.743 | 0.742 | 0.733 | 0.731 |

The first column is the full pipeline: median with a flag, scaling and one-hot encoding.

In `preprocess_lab.py` the missing value flags pass through the scaler and become -0.31 and 3.22. Left at 0 and 1, the accuracy of the k-nearest neighbours model is 0.962 instead of 0.954.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 17 tests pass.
- Bounds check table shape, missing counts, split, feature counts, CV values, holdout, hand values and the unseen-category probe.
