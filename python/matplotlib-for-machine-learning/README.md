# Matplotlib for Machine Learning

Companion code for [Matplotlib for Machine Learning](https://www.mycplus.com/programming/python/matplotlib-for-machine-learning/) on MYCPLUS. Five diagnostic plots for one classifier and one regressor, drawn with a single house style, with the numbers each plot produced.

| File | What it is |
| --- | --- |
| `style.py` | Palette and `rcParams` for every figure: light grey canvas, white panel, blue and green series, no top or right spine |
| `diagnostics.py` | Learning curve, residual plot, confusion matrix, ROC and precision-recall, calibration curve, saved as SVG and PNG, with a printed summary and `results/diagnostics.json` |
| `tests/` | 9 tests for the style, the split, the matrix totals, the ranking scores, the calibration bounds, the learning-curve sizes and figure saving |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Both datasets ship with scikit-learn: the breast cancer table for the classifier (426 training, 143 test rows) and the diabetes table for the regression. Nothing is downloaded.

## Run

```sh
python -m pip install -r requirements.txt
python diagnostics.py
python -m unittest discover -s tests -v
```

The script writes five `.svg` and five `.png` files into `code/figures/` and prints the metrics quoted in the article.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the pinned versions.
- `ruff check` is clean.
- The 9 tests pass.
- `diagnostics.py` prints the committed summary exactly, so the numbers behind the figures cannot drift.
- All five figures are produced, non-empty, and contain an SVG root.
