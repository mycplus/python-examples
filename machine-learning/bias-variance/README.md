# Bias and Variance

Companion code for [Bias, Variance, Overfitting and Underfitting Explained](https://www.mycplus.com/computer-science/ai/bias-variance-overfitting/) on MYCPLUS. The squared-error decomposition is measured over 200 samples from a known curve, then the same trade is shown on a decision tree, ridge and learning curves.

| File | What it is |
| --- | --- |
| `decomposition.py` | The curve, the fixed design, polynomial fitting and the bias-squared and variance calculation over repeated samples |
| `experiment.py` | Six degrees, seven ridge values, fifteen tree depths and four learning-curve sizes, with JSON output |
| `tests/` | 13 tests for the decomposition identity, simulated against theoretical error, the direction of bias and variance, the ridge trade, the fixed design and noise scale |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

The data is synthetic by construction, because the decomposition needs the true curve and many independent samples. The curve is `2 sin(2 pi x)` with Gaussian noise of standard deviation 0.3. The classification example uses scikit-learn's two-moons generator.

## Run

```sh
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the pinned versions.
- `ruff check` is clean.
- The 13 tests pass.
- `experiment.py` prints the committed summary exactly, so the decomposition table cannot drift.
- The JSON contains all four experiments.
