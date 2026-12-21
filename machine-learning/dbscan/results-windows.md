# Windows results, DBSCAN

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
test_baseline_ordering (test_dbscan.TestDatasets.test_baseline_ordering) ... ok
test_eps_collapse (test_dbscan.TestDatasets.test_eps_collapse) ... ok
test_hdbscan_and_sklearn_agreement (test_dbscan.TestDatasets.test_hdbscan_and_sklearn_agreement) ... ok
test_knee (test_dbscan.TestDatasets.test_knee) ... ok
test_min_samples_rows (test_dbscan.TestDatasets.test_min_samples_rows) ... ok
test_seed0_circles (test_dbscan.TestDatasets.test_seed0_circles) ... ok
test_seed0_moons (test_dbscan.TestDatasets.test_seed0_moons) ... ok
test_ten_seed_summary (test_dbscan.TestDatasets.test_ten_seed_summary) ... ok
test_labels_and_counts (test_dbscan.TestHand.test_labels_and_counts) ... ok
test_matches_sklearn (test_dbscan.TestHand.test_matches_sklearn) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.858s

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
    0.1,
    0.2,
    0.35,
    1.0,
    1.1,
    1.2,
    2.0
  ],
  "eps": 0.2,
  "min_samples": 3,
  "labels": [
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    -1
  ],
  "sklearn_labels": [
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    -1
  ],
  "core_points": [
    0.0,
    0.1,
    0.2,
    1.0,
    1.1,
    1.2
  ],
  "border_points": [
    0.35
  ],
  "noise_points": [
    2.0
  ],
  "clusters": 2,
  "core_count": 6,
  "border_count": 1,
  "noise_count": 1,
  "labels_equal": true
}
```
exit code: 0

## experiments.py
```text
moons eps 0.1401 seed0 {'eps': 0.1401, 'dbscan': {'ari': 0.9867, 'clusters': 2, 'noise': 2}, 'kmeans': {'ari': 0.2408, 'clusters': 2, 'noise': 0}, 'hdbscan': {'ari': 1.0, 'clusters': 2, 'noise': 0}, 'core': 280, 'border': 18, 'noise': 2, 'labels_equal_sklearn': True, 'sklearn_ari': 0.9867}
  ten {'dbscan_ari': {'mean': 0.9692, 'std': 0.0709, 'min': 0.7578, 'max': 1.0}, 'kmeans_ari': {'mean': 0.2416, 'std': 0.0123, 'min': 0.2214, 'max': 0.261}, 'hdbscan_ari': {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}, 'dbscan_noise': {'mean': 1.1, 'std': 1.2207, 'min': 0.0, 'max': 4.0}, 'dbscan_clusters': {'mean': 2.1, 'std': 0.3, 'min': 2.0, 'max': 3.0}, 'hdbscan_noise': {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}, 'hdbscan_clusters': {'mean': 2.0, 'std': 0.0, 'min': 2.0, 'max': 2.0}, 'sklearn_agreement': {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}}
  min_samples [(4, 0.9867, 2, 2), (5, 0.9867, 2, 2), (6, 0.9867, 2, 2), (8, 0.9867, 2, 2), (10, 0.8101, 10, 3), (12, 0.2209, 17, 9)]
  eps [(0.1, 0.1548, 38, 17), (0.14, 0.9867, 2, 2), (0.15, 0.9934, 1, 2), (0.18, 0.9934, 1, 2), (0.2, 0.9934, 1, 2), (0.22, 1.0, 0, 2), (0.25, 1.0, 0, 2), (0.3, 1.0, 0, 2)]
circles eps 0.1952 seed0 {'eps': 0.1952, 'dbscan': {'ari': 1.0, 'clusters': 2, 'noise': 0}, 'kmeans': {'ari': -0.003, 'clusters': 2, 'noise': 0}, 'hdbscan': {'ari': 1.0, 'clusters': 2, 'noise': 0}, 'core': 276, 'border': 24, 'noise': 0, 'labels_equal_sklearn': True, 'sklearn_ari': 1.0}
  ten {'dbscan_ari': {'mean': 0.9202, 'std': 0.1247, 'min': 0.6661, 'max': 1.0}, 'kmeans_ari': {'mean': -0.0031, 'std': 0.0002, 'min': -0.0034, 'max': -0.0026}, 'hdbscan_ari': {'mean': 0.9993, 'std': 0.002, 'min': 0.9934, 'max': 1.0}, 'dbscan_noise': {'mean': 0.2, 'std': 0.4, 'min': 0.0, 'max': 1.0}, 'dbscan_clusters': {'mean': 2.5, 'std': 0.8062, 'min': 2.0, 'max': 4.0}, 'hdbscan_noise': {'mean': 0.1, 'std': 0.3, 'min': 0.0, 'max': 1.0}, 'hdbscan_clusters': {'mean': 2.0, 'std': 0.0, 'min': 2.0, 'max': 2.0}, 'sklearn_agreement': {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}}
  min_samples [(4, 1.0, 0, 2), (5, 1.0, 0, 2), (6, 1.0, 0, 2), (8, 1.0, 0, 2), (10, 0.5648, 34, 9), (12, 0.7976, 114, 4)]
  eps [(0.1, 0.4766, 162, 9), (0.14, 0.6764, 86, 8), (0.15, 0.6144, 65, 9), (0.18, 0.6225, 7, 6), (0.2, 1.0, 0, 2), (0.22, 1.0, 0, 2), (0.25, 1.0, 0, 2), (0.3, 0.0, 0, 1)]
wrote dbscan.json
```
exit code: 0

