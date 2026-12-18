# Naive Bayes

Companion code for [Naive Bayes](https://www.mycplus.com/computer-science/ai/naive-bayes/) on MYCPLUS. A from-scratch Multinomial Naive Bayes, a hand-worked corpus, a smoothing sweep, and a four-model comparison on 20 Newsgroups with a reliability check.

| File | What it is |
| --- | --- |
| `naive_bayes.py` | The newsgroup data, the from-scratch MultinomialNB and the count/TF-IDF vectorizers |
| `hand_check.py` | The six-word corpus worked by hand and checked against scikit-learn |
| `experiments.py` | The scratch-vs-library check, the four models, the alpha sweep, the reliability bins and the Brier score |
| `tests/` | 9 tests for the hand values, smoothing, scikit-learn agreement, vectorizer shapes and the metric helpers |
| `results/` | Captured output and JSON from Windows 11 (`experiments.txt`, `hand.txt`, `*-windows.json`) and Ubuntu 24.04.5 (`*-ubuntu.*`), and the six CI runs on Ubuntu and Windows (`ci-runner.txt`) |

## Data

Four categories of 20 Newsgroups (alt.atheism, comp.graphics, rec.sport.baseball, sci.space), headers, footers and quotes removed: 2,254 training and 1,499 test documents. The data downloads on first use through scikit-learn.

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
- The JSON is checked against bounds: the from-scratch model agrees with scikit-learn on every prediction, MultinomialNB and ComplementNB beat logistic regression on accuracy, BernoulliNB trails MultinomialNB, MultinomialNB's log loss exceeds logistic regression's, the top confidence bin is overconfident, and stronger smoothing lowers log loss while accuracy falls at alpha 5.
