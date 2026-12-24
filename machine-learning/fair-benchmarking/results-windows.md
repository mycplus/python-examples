# Windows results, fair benchmarking

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
numpy 2.4.2 scikit-learn 1.9.0 pytest 9.0.2
```
exit code: 0

## Unit tests
```text
..........                                                               [100%]
10 passed in 2.67s
```
exit code: 0

## ruff check
```text
All checks passed!
```
exit code: 0

## hand_check.py
```text
{
  "seed": 0,
  "test_rows": 36,
  "majority_class": 1,
  "majority_correct": 15,
  "majority_accuracy": 0.4167,
  "majority_class_f1_numerator": 30,
  "majority_class_f1_denominator": 51,
  "majority_class_f1": 0.5882,
  "majority_macro_f1": 0.1961,
  "logistic_correct": 34,
  "knn_correct": 32,
  "tree_correct": 23,
  "logistic_accuracy": 0.9444,
  "knn_accuracy": 0.8889,
  "tree_accuracy": 0.6389,
  "logistic_validation": 1.0,
  "knn_validation": 1.0,
  "tree_validation": 0.9722,
  "classes": [
    "class_0",
    "class_1",
    "class_2"
  ]
}
```
exit code: 0

## benchmark_lab.py
```text
dataset {'name': 'wine', 'rows': 178, 'features': 13, 'classes': ['class_0', 'class_1', 'class_2'], 'counts': [59, 71, 48], 'majority_overall': 0.3989}
budget {'splits': 20, 'candidates_per_model': 12, 'candidate_fit_per_model': 240, 'refits_per_model': 20, 'fits_per_model': 260, 'total_fits': 780, 'test_rows_per_split': 36, 'train_rows_per_split': 106, 'validation_rows_per_split': 36, 'selection': 'accuracy on validation', 'tie_break': 'first candidate in grid order', 'candidate_grid_sizes': {'logistic': 12, 'knn': 12, 'tree': 12}}
logistic {'accuracy': {'mean': 0.9667, 'sd': 0.0356, 'min': 0.8611, 'max': 1.0}, 'macro_f1': {'mean': 0.9682, 'sd': 0.0346, 'min': 0.864, 'max': 1.0}}
knn {'accuracy': {'mean': 0.9389, 'sd': 0.0344, 'min': 0.8611, 'max': 1.0}, 'macro_f1': {'mean': 0.9407, 'sd': 0.0333, 'min': 0.863, 'max': 1.0}}
tree {'accuracy': {'mean': 0.8917, 'sd': 0.0854, 'min': 0.6389, 'max': 1.0}, 'macro_f1': {'mean': 0.8903, 'sd': 0.0916, 'min': 0.6095, 'max': 1.0}}
pairs
{'left': 'logistic', 'right': 'knn', 'mean_accuracy_diff': 0.0278, 'sd_accuracy_diff': 0.036, 'left_wins': 14, 'right_wins': 2, 'ties': 4, 'mean_macro_f1_diff': 0.0274}
{'left': 'logistic', 'right': 'tree', 'mean_accuracy_diff': 0.075, 'sd_accuracy_diff': 0.0806, 'left_wins': 15, 'right_wins': 0, 'ties': 5, 'mean_macro_f1_diff': 0.0779}
{'left': 'knn', 'right': 'tree', 'mean_accuracy_diff': 0.0472, 'sd_accuracy_diff': 0.0781, 'left_wins': 12, 'right_wins': 6, 'ties': 2, 'mean_macro_f1_diff': 0.0504}
majority {'accuracy': {'mean': 0.4014, 'sd': 0.0142, 'min': 0.3889, 'max': 0.4167}, 'macro_f1': {'mean': 0.1909, 'sd': 0.0048, 'min': 0.1867, 'max': 0.1961}}
timing {'logistic': 1.972431, 'knn': 0.841367, 'tree': 0.757321}
first split {'seed': 0, 'majority_class': 1, 'majority_correct': 15, 'majority_accuracy': 0.4167, 'majority_macro_f1': 0.1961, 'models': {'logistic': {'candidate': 4, 'params': {'C': 0.01, 'class_weight': 'balanced'}, 'validation_accuracy': 1.0, 'test_correct': 34, 'test_rows': 36, 'test_accuracy': 0.9444, 'test_macro_f1': 0.9505}, 'knn': {'candidate': 1, 'params': {'n_neighbors': 1, 'weights': 'uniform'}, 'validation_accuracy': 1.0, 'test_correct': 32, 'test_rows': 36, 'test_accuracy': 0.8889, 'test_macro_f1': 0.9011}, 'tree': {'candidate': 4, 'params': {'max_depth': 3, 'min_samples_leaf': 5}, 'validation_accuracy': 0.9722, 'test_correct': 23, 'test_rows': 36, 'test_accuracy': 0.6389, 'test_macro_f1': 0.6095}}}
```
exit code: 0

## summarize_results.py
```text
results identical: True differences: []
timing ratios: {'logistic': {'windows': 2.57, 'ubuntu': 2.72, 'min': 2.57, 'max': 2.72}, 'knn': {'windows': 1.13, 'ubuntu': 1.15, 'min': 1.13, 'max': 1.15}, 'tree': {'windows': 1.0, 'ubuntu': 1.0, 'min': 1.0, 'max': 1.0}}
timing seconds: {'windows': {'logistic': 1.894027, 'knn': 0.830063, 'tree': 0.736539}, 'ubuntu': {'logistic': 1.856752, 'knn': 0.786121, 'tree': 0.683461}}
{'left': 'logistic', 'right': 'knn', 'mean_accuracy_diff': 0.0278, 'sd_accuracy_diff': 0.036, 'left_wins': 14, 'right_wins': 2, 'ties': 4, 'mean_macro_f1_diff': 0.0274}
{'left': 'logistic', 'right': 'tree', 'mean_accuracy_diff': 0.075, 'sd_accuracy_diff': 0.0806, 'left_wins': 15, 'right_wins': 0, 'ties': 5, 'mean_macro_f1_diff': 0.0779}
{'left': 'knn', 'right': 'tree', 'mean_accuracy_diff': 0.0472, 'sd_accuracy_diff': 0.0781, 'left_wins': 12, 'right_wins': 6, 'ties': 2, 'mean_macro_f1_diff': 0.0504}
```
exit code: 0

