# Windows results, isolation forest

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
numpy 2.5.5 scikit-learn 1.9.1
Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
```
exit code: 0

## Unit tests
```text
test_contamination_threshold (test_isolation_forest.TestBenchmark.test_contamination_threshold) ... ok
test_path_lengths_by_type (test_isolation_forest.TestBenchmark.test_path_lengths_by_type) ... ok
test_per_type_recall (test_isolation_forest.TestBenchmark.test_per_type_recall) ... ok
test_protocol (test_isolation_forest.TestBenchmark.test_protocol) ... ok
test_seeds (test_isolation_forest.TestBenchmark.test_seeds) ... ok
test_sup05_agreement (test_isolation_forest.TestBenchmark.test_sup05_agreement) ... ok
test_trees (test_isolation_forest.TestBenchmark.test_trees) ... ok
test_generator_and_depths (test_isolation_forest.TestComputation.test_generator_and_depths) ... ok
test_hand_c_formula (test_isolation_forest.TestComputation.test_hand_c_formula) ... ok
test_depths_and_scores (test_isolation_forest.TestHand.test_depths_and_scores) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.521s

OK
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
  "points": [
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    100.0
  ],
  "n": 6,
  "c_n": 2.9,
  "tree": "root split 50; left split 2.5; {0,1,2} split 1.5; {0,1} split 0.5; {3,4} split 3.5",
  "rows": [
    {
      "point": 0.0,
      "path_length": 4,
      "score": 0.3844
    },
    {
      "point": 1.0,
      "path_length": 4,
      "score": 0.3844
    },
    {
      "point": 2.0,
      "path_length": 3,
      "score": 0.4882
    },
    {
      "point": 3.0,
      "path_length": 3,
      "score": 0.4882
    },
    {
      "point": 4.0,
      "path_length": 3,
      "score": 0.4882
    },
    {
      "point": 100.0,
      "path_length": 1,
      "score": 0.7874
    }
  ],
  "normal_mean_depth": 3.4,
  "normal_mean_score": 0.4467,
  "anomaly_depth": 1,
  "anomaly_score": 0.7874
}
```
exit code: 0

## experiments.py
```text
main 0.895 0.4639 19 {'shifted': 9, 'gap': 0, 'cluster': 10} {'value': 0.6418, 'tp': 20, 'fp': 46, 'fn': 10, 'tn': 2954, 'precision': 0.303, 'recall': 0.6667, 'fpr': 0.0153, 'accuracy': 0.9815}
path {'groups': {'normal': {'n': 3000, 'mean_depth': 7.6933, 'sd_depth': 0.4324, 'mean_score': 0.4784}, 'shifted': {'n': 10, 'mean_depth': 5.2857, 'sd_depth': 0.0932, 'mean_score': 0.6828}, 'gap': {'n': 10, 'mean_depth': 7.606, 'sd_depth': 0.0165, 'mean_score': 0.488}, 'cluster': {'n': 10, 'mean_depth': 5.2963, 'sd_depth': 0.0146, 'mean_score': 0.6895}}, 'mean_depth': 7.6772, 'min_depth': 4.39, 'max_depth': 7.98, 'effective_mean': 10.9435, 'c_max_samples': 10.2448, 'score_formula_max_diff': 0.0, 'score_formula_tolerance': 1e-11}
seeds {'roc_auc': {'mean': 0.8915, 'std': 0.0074, 'min': 0.8748, 'max': 0.9063}, 'average_precision': {'mean': 0.4265, 'std': 0.0426, 'min': 0.3221, 'max': 0.466}, 'top30_anomalies': {'mean': 18.2, 'std': 1.5362, 'min': 15.0, 'max': 20.0}, 'precision_at_30': {'mean': 0.6066, 'std': 0.0512, 'min': 0.5, 'max': 0.6667}, 'recall_at_30': {'mean': 0.6066, 'std': 0.0512, 'min': 0.5, 'max': 0.6667}, 'gap_in_top30': {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}, 'tp': {'mean': 20.0, 'std': 0.0, 'min': 20.0, 'max': 20.0}, 'fp': {'mean': 45.4, 'std': 3.0397, 'min': 41.0, 'max': 52.0}}
trees [{'n_estimators': 10, 'roc_auc': 0.8742, 'average_precision': 0.3973, 'top30_anomalies': 13, 'gap_in_top30': 0}, {'n_estimators': 50, 'roc_auc': 0.8587, 'average_precision': 0.4465, 'top30_anomalies': 16, 'gap_in_top30': 0}, {'n_estimators': 100, 'roc_auc': 0.8915, 'average_precision': 0.4723, 'top30_anomalies': 20, 'gap_in_top30': 0}, {'n_estimators': 300, 'roc_auc': 0.895, 'average_precision': 0.4639, 'top30_anomalies': 19, 'gap_in_top30': 0}, {'n_estimators': 500, 'roc_auc': 0.8991, 'average_precision': 0.4661, 'top30_anomalies': 19, 'gap_in_top30': 0}, {'n_estimators': 800, 'roc_auc': 0.895, 'average_precision': 0.461, 'top30_anomalies': 19, 'gap_in_top30': 0}]
contamination {'value': 0.01, 'offset': -0.6418, 'threshold': 0.6418, 'alerts': 66, 'tp': 20, 'fp': 46, 'score_diff': 0.0}
wrote iso.json
```
exit code: 0

