# How to benchmark machine learning algorithms fairly

Companion code for [How to Benchmark Machine Learning Algorithms Fairly](https://www.mycplus.com/computer-science/ai/how-to-benchmark-machine-learning-algorithms-fairly/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `benchmark_lab.py` | Wine dataset, 20 paired 60/20/20 splits, 12-candidate grids for logistic regression, KNN and a decision tree, validation selection, test scoring and timeit timing |
| `tests/test_benchmark.py` | 10 tests for data, splits, equal grids, selection ties, split 0, paired rows, summary, budget counts and timing shape |
| `hand_check.py` | Split 0: majority 15/36, class-1 F1 30/51, logistic 34/36, KNN 32/36, tree 23/36 |
| `summarize_results.py` | Compares Windows and Ubuntu results, computes timing ratios and writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, benchmark and summary |
| `results/` | Benchmark, hand, tests, summary and Python versions for Windows and Ubuntu |

## Reproduce

```sh
python benchmark_lab.py --out results/benchmark.json
python hand_check.py
python -m pytest -q
```

The full benchmark takes a few seconds per model on both systems. It uses scikit-learn 1.9.0, NumPy 2.4.2 and pytest 9.0.2. On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check, benchmark and summary; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

178 wine rows, 13 features, 3 classes; 20 paired splits of 106/36/36; 12 candidates per model; 240 candidate fits plus 20 refits per model. Mean test accuracy: logistic 0.9667 (SD 0.0356), KNN 0.9389 (SD 0.0344), tree 0.8917 (SD 0.0854); majority 0.4014 (SD 0.0142). Paired accuracy differences: logistic - KNN +0.0278 (14/2/4 wins/losses/ties), logistic - tree +0.075 (15/0/5), KNN - tree +0.0472 (12/6/2). Mean macro-F1: 0.9682, 0.9407, 0.8903; baseline 0.1909. Timing ratio to fastest: logistic 2.57 to 2.72 times, KNN 1.13 to 1.15 times, tree 1.0. Results are identical on Windows and Ubuntu; timing is reported as ranges.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 10 tests pass.
- Bounds check the dataset, 20 splits of 106/36/36, 12 candidates and 780 total fits, accuracy and macro-F1 spreads, paired win/loss/tie counts, split 0 hand values and the timing ordering.
