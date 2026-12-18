# Training, validation and test sets

Companion code for [Training, Validation and Test Sets Explained](https://www.mycplus.com/computer-science/ai/training-validation-test-sets/) on MYCPLUS. Holdout variance over 100 random splits, validation-based model selection over 50 splits, a random-label leakage trial and a 5-fold cross-validation comparison.

| File | What it is |
| --- | --- |
| `protocol.py` | The stratified 60/20/20 split, the logistic and KNN pipelines, balanced random labels and the noise matrix |
| `hand_check.py` | The twelve-row split where two thresholds tie on training and differ on validation and test |
| `experiments.py` | Holdout variance, 30-candidate selection, leakage with 500 noise features, and the seed-0 CV |
| `tests/` | 9 tests for splits, models, the noise data and the hand case |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

scikit-learn's breast-cancer set: 569 samples, 30 features, binary label. The leakage trial adds 500 standard-normal noise columns and uses balanced random labels (284 zeros, 285 ones). The hand case is twelve rows with one feature.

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
- The JSON is checked against bounds: the 341/114/114 split, the holdout range and gap, the selection means and optimism, the random-label leakage against proper selection, the real-label control, and the 5-fold CV mean.
