# Windows results, data preprocessing pipelines

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
numpy 2.4.2 pandas 3.0.0 scikit-learn 1.9.0 pytest 9.0.2
```
exit code: 0

## Unit tests
```text
..........                                                               [100%]
10 passed in 1.68s
```
exit code: 0

## ruff check
```text
F401 [*] `sys` imported but unused
   --> preprocess_lab.py:227:12
    |
225 |     }
226 |     import json
227 |     import sys
    |            ^^^
228 |
229 |     path = Path(args.out)
    |
help: Remove unused import: `sys`
    |
226 |     import json
    -     import sys
227 |
    |

Found 1 error.
[*] 1 fixable with `--fix`.
```
exit code: 1

## hand_check.py
```text
{
  "impute": {
    "train": [
      1.0,
      null,
      3.0,
      100.0
    ],
    "median": 3.0,
    "mean": 34.6667,
    "median_transform": [
      [
        1.0,
        0.0
      ],
      [
        3.0,
        1.0
      ],
      [
        3.0,
        0.0
      ],
      [
        100.0,
        0.0
      ]
    ],
    "indicator_column": "second column is 1 only for the missing row"
  },
  "scale": {
    "train": [
      1.0,
      2.0,
      3.0
    ],
    "mean": 2.0,
    "scale": 0.8165,
    "transform_input": [
      1.0,
      2.0,
      4.0
    ],
    "transformed": [
      -1.2247,
      0.0,
      2.4495
    ]
  },
  "onehot": {
    "categories": [
      "large",
      "medium",
      "small"
    ],
    "large": [
      1,
      0,
      0
    ],
    "unseen": [
      0,
      0,
      0
    ]
  }
}
```
exit code: 0

## preprocess_lab.py
```text
missing {'train': {'rows': 341, 'missing': 276, 'rows_with_missing': 202}, 'validation': {'rows': 114, 'missing': 95, 'rows_with_missing': 68}, 'test': {'rows': 114, 'missing': 85, 'rows_with_missing': 58}}
cv [('full', 0.9897, 0.0111, 0.9542, 42, 0.0, 0, 0), ('no_scale', 0.9521, 0.0281, 0.9349, 42, -0.0376, 1, 49), ('mean', 0.9898, 0.0111, 0.9545, 42, 0.0002, 9, 8), ('no_indicators', 0.9888, 0.0119, 0.961, 36, -0.0008, 27, 19), ('ordinal', 0.9899, 0.0112, 0.9539, 38, 0.0002, 23, 16), ('no_cat', 0.9893, 0.0117, 0.9472, 36, -0.0004, 20, 25)]
holdout {'validation': {'rows': 114, 'accuracy': 0.9386, 'auc': 0.9623, 'majority': 0.6316, 'confusion': [[37, 5], [2, 70]], 'malignant_correct': 37, 'malignant_as_benign': 5, 'benign_as_malignant': 2, 'benign_correct': 70, 'malignant_total': 42, 'benign_total': 72}, 'test': {'rows': 114, 'accuracy': 0.9561, 'auc': 0.9887, 'majority': 0.6228, 'confusion': [[39, 4], [1, 70]], 'malignant_correct': 39, 'malignant_as_benign': 4, 'benign_as_malignant': 1, 'benign_correct': 70, 'malignant_total': 43, 'benign_total': 71}}
probe {'rows': 1, 'unseen_value': 'unseen', 'ignore_shape': [1, 42], 'radius_dummies': [0, 1, 0], 'texture_dummies': [0, 0, 0], 'ignore_prediction': 1, 'ignore_benign_probability': 0.8571, 'error_type': 'ValueError', 'error_message': "Found unknown categories ['unseen'] in column 1"}
```
exit code: 0

## summarize_results.py
```text
identical: True differences: []
full           auc 0.9897 sd 0.0111 acc 0.9542 sd 0.0248 dAUC +0.0000 wins/losses 0/0 features 42
no_scale       auc 0.9521 sd 0.0281 acc 0.9349 sd 0.0245 dAUC -0.0376 wins/losses 1/49 features 42
mean           auc 0.9898 sd 0.0111 acc 0.9545 sd 0.0244 dAUC +0.0002 wins/losses 9/8 features 42
no_indicators  auc 0.9888 sd 0.0119 acc 0.9610 sd 0.0223 dAUC -0.0008 wins/losses 27/19 features 36
ordinal        auc 0.9899 sd 0.0112 acc 0.9539 sd 0.0265 dAUC +0.0002 wins/losses 23/16 features 38
no_cat         auc 0.9893 sd 0.0117 acc 0.9472 sd 0.0291 dAUC -0.0004 wins/losses 20/25 features 36
```
exit code: 0

