# Probability and statistics for machine learning

Companion code for [Probability and Statistics for Machine Learning](https://www.mycplus.com/computer-science/ai/probability-and-statistics/) on MYCPLUS. A screening-test Bayes simulation, the sampling distribution of a mean, confidence-interval coverage, false-positive rate and power of an A/B test, and Pearson against Spearman correlation with an outlier.

| File | What it is |
| --- | --- |
| `stats_lab.py` | Screening simulation, two-proportion z-test, A/B trial runner, diabetes correlations and the outlier dataset |
| `hand_check.py` | The 10,000-person screening table, a 100-vs-110 z-test and Bernoulli moments |
| `experiments.py` | Screening at three prevalences, sampling at four sizes, interval coverage, seven A/B scenarios, correlation tables |
| `inference.py` | 20,000-trial studies: z and t coverage on normal and skewed data, power and exaggerated lifts, sample size, peeking, many metrics, accuracy intervals, outliers over 1,000 datasets, repeated positive tests |
| `tests/` | 19 tests for the hand arithmetic, screening, sampling, coverage, A/B rates, correlation and the larger simulations |
| `results/` | Captured output and JSON, with the CI run in `ci-runner.txt` |

## Data

Simulated Bernoulli screening and A/B data with fixed seeds, an exponential population with mean 1 for the sampling study, the diabetes table for real correlations, and 100 standard-normal points for the outlier experiment.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python inference.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 19 tests pass.
- The JSON is checked against bounds: the hand table, the screening PPVs, the sampling SDs, the coverage rates, the A/B false-positive and power rates, the BMI correlations and the outlier shift.
- `tests/test_inference.py` checks the larger simulations: t coverage on normal and exponential data, power at the planned size, peeking, Bonferroni and the Wilson interval.
